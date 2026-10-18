#!/usr/bin/env python3
"""Build data/sky.json for Pokémon Constellations.

What it computes, from data/pokemon.csv:
  1. Where each star sits: Pokémon with similar stats are placed close together (t-SNE).
  2. Constellations: groups of nearby stars found by clustering, each named after the
     archetype it matches best, described from its real average stats, drawn by joining
     its brightest stars, and with a plain-language reason for every member.
  3. Look-alikes: each Pokémon's five closest matches by stats.
  4. Power creep: base stat totals by generation, raw and after accounting for
     Legendaries and evolution stage (least squares with a bootstrap range).

The layout is only recomputed when the Pokémon data changes, so the sky stays put
between monthly updates. Run:  python scripts/build_sky.py  [--force]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent.parent
STATS = ["hp", "attack", "defense", "spAtk", "spDef", "speed"]
LABELS = {"hp": "HP", "attack": "Attack", "defense": "Defense", "spAtk": "Sp. Atk", "spDef": "Sp. Def", "speed": "Speed", "bst": "overall power"}
N_CONSTELLATIONS = 12
SEED = 7

# Archetypes a constellation can be named after: an average stat profile
# (z-scores for HP, Attack, Defense, Sp. Atk, Sp. Def, Speed, base stat total).
ARCHETYPES = [
    ("The Comet", "fast special attackers", [0, -0.3, -0.2, 1.4, 0.4, 1.0, 0.8]),
    ("The Meteor", "fast physical attackers", [0, 1.3, 0, -0.4, 0, 1.0, 0.6]),
    ("The Storm", "fast attackers that hit both ways", [0, 0.9, 0, 0.9, 0, 1.0, 0.7]),
    ("The Fortress", "slow physical walls", [0, 0, 1.3, -0.8, -0.3, -1.0, 0]),
    ("The Bastion", "walls against every kind of hit", [-0.3, -0.3, 1.2, -0.3, 1.3, -0.8, 0]),
    ("The Aegis", "sturdy special tanks", [0.8, -0.2, 0.2, 0.5, 1.2, 0, 0.6]),
    ("The Colossus", "bulky physical powerhouses", [0.9, 1.1, 0.9, 0, 0, 0, 0.7]),
    ("The Leviathan", "enormous HP pools", [1.8, 0, -0.4, 0, -0.3, -0.4, 0]),
    ("The Oracle", "slow special attackers", [0, -0.6, 0, 1.2, 0.6, -0.6, 0.2]),
    ("The Hatchlings", "young Pokémon that are slow and still growing", [-0.8, -1.2, -0.6, -0.9, -0.8, -0.9, -1.4]),
    ("The Fledglings", "young physical fighters", [-0.6, 0, -1.0, -0.9, -1.0, 0, -1.0]),
    ("The Sparks", "small, frail and quick", [-1.0, -0.6, -1.1, 0, -1.1, 0.2, -1.2]),
    ("The Apprentices", "young special attackers still learning", [-0.8, -1.2, -0.8, 0.2, 0, 0, -0.8]),
    ("The Titans", "the strongest of all, mostly Legendaries", [1, 1, 1, 1, 1, 0.8, 2.0]),
    ("The Wanderers", "balanced all-rounders", [0, 0, 0, 0, 0, 0, 0]),
]
PALETTE = ["#7DD3FC", "#FCA5A5", "#FCD34D", "#86EFAC", "#C4B5FD", "#F9A8D4", "#FDBA74", "#67E8F9", "#BEF264", "#A5B4FC", "#F0ABFC", "#5EEAD4", "#FDE68A", "#93C5FD", "#D8B4FE"]


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {k: r[k] for k in ("name", "type1", "type2")}
            for k in ("dex", "generation", "stage", "legendary", *STATS):
                row[k] = int(r[k])
            row["evolvesFrom"] = int(r["evolvesFrom"]) if r["evolvesFrom"] else 0
            row["familyRoot"] = int(r["familyRoot"])
            rows.append(row)
    rows.sort(key=lambda r: r["dex"])
    parents = {r["evolvesFrom"] for r in rows if r["evolvesFrom"]}
    for r in rows:
        r["bst"] = sum(r[s] for s in STATS)
        r["final"] = r["dex"] not in parents
        if r["final"]:
            r["position"] = "fully evolved" if r["stage"] >= 2 else "no evolutions"
        else:
            r["position"] = "first stage" if r["stage"] == 1 else "middle stage"
    return rows


def zscore(a: np.ndarray) -> np.ndarray:
    return (a - a.mean(0)) / a.std(0)


def feature_matrix(rows: list[dict]) -> np.ndarray:
    """Stat shape (how the total is shared out) plus overall power, all standardised."""
    s = np.array([[r[k] for k in STATS] for r in rows], dtype=float)
    bst = s.sum(1)
    shape = s / bst[:, None]
    return np.hstack([zscore(shape), 1.6 * zscore(np.log(bst))[:, None]])


def layout(x: np.ndarray) -> np.ndarray:
    y = TSNE(2, perplexity=35, init="pca", random_state=SEED, learning_rate="auto").fit_transform(x)
    y -= y.min(0)
    return y / y.max()          # keep the aspect ratio, fit inside 0..1


def name_constellations(profiles: np.ndarray) -> list[int]:
    """Give each cluster the archetype it matches best, each name used once."""
    templates = np.array([a[2] for a in ARCHETYPES], dtype=float)
    cost = cdist(profiles, templates)
    rows, cols = linear_sum_assignment(cost)
    order = np.empty(len(profiles), dtype=int)
    order[rows] = cols
    return order.tolist()


def describe(profile: np.ndarray) -> str:
    keys = STATS + ["bst"]
    parts = []
    for i in np.argsort(-np.abs(profile)):
        v = profile[i]
        if abs(v) < 0.5 or len(parts) == 3:
            break
        level = ("very high" if v >= 1 else "high") if v > 0 else ("very low" if v <= -1 else "low")
        parts.append(f"{level} {LABELS[keys[i]]}")
    if not parts:
        return "Close to average in every stat"
    text = ", ".join(parts)
    return text[0].upper() + text[1:]


def percentile_phrase(values: np.ndarray, v: float) -> str:
    pct = (values < v).mean() * 100 + (values == v).mean() * 50
    if pct >= 50:
        return f"top {max(1, round(100 - pct))}%"
    return f"bottom {max(1, round(pct))}%"


def reason(row: dict, z_row: np.ndarray, profile: np.ndarray, all_stats: np.ndarray, constellation: str) -> str:
    """Why this Pokémon belongs: its own values for the stats that define its constellation."""
    picks = []
    for i in np.argsort(-np.abs(profile[:6])):
        if np.sign(z_row[i]) == np.sign(profile[i]) and abs(z_row[i]) >= 0.3:
            picks.append(i)
        if len(picks) == 2:
            break
    if not picks:   # an unusual member: describe its two most distinctive stats instead
        picks = list(np.argsort(-np.abs(z_row[:6]))[:2])
    bits = [f"{LABELS[STATS[i]]} {row[STATS[i]]} ({percentile_phrase(all_stats[:, i], row[STATS[i]])})" for i in picks]
    return f"In {constellation} for its " + " and ".join(bits)


def figure_edges(members: list[int], coords: np.ndarray, bst: np.ndarray) -> list[list[int]]:
    """Join the brightest stars of a constellation with the shortest set of lines."""
    n = int(np.clip(round(math.sqrt(len(members)) * 1.15), 5, 12))
    bright = sorted(members, key=lambda i: -bst[i])[:n]
    d = cdist(coords[bright], coords[bright])
    tree = minimum_spanning_tree(d).tocoo()
    return [[bright[a], bright[b]] for a, b in zip(tree.row, tree.col)]


def power_creep(rows: list[dict], labels: np.ndarray, names: list[str], seed: int = SEED) -> dict:
    gens = sorted({r["generation"] for r in rows})
    bst = np.array([r["bst"] for r in rows], dtype=float)
    gen = np.array([r["generation"] for r in rows])
    legendary = np.array([1.0 if r["legendary"] else 0.0 for r in rows])
    positions = ["no evolutions", "first stage", "middle stage", "fully evolved"]
    pos = np.array([positions.index(r["position"]) for r in rows])

    def design(gen_numeric: bool, g, leg, p):
        cols = [np.ones(len(g))]
        if gen_numeric:
            cols.append(g - 1.0)
        else:
            cols += [(g == k).astype(float) for k in gens[1:]]
        cols.append(leg)
        cols += [(p == k).astype(float) for k in range(1, len(positions))]
        return np.column_stack(cols)

    def fit(x, y):
        return np.linalg.lstsq(x, y, rcond=None)[0]

    raw_slope = fit(np.column_stack([np.ones(len(gen)), gen - 1.0]), bst)[1]
    adj_slope = fit(design(True, gen, legendary, pos), bst)[1]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(bst), len(bst))
        boots.append(fit(design(True, gen[i], legendary[i], pos[i]), bst[i])[1])
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # adjusted average per generation: a fully evolved, non-Legendary Pokémon from each generation
    b = fit(design(False, gen, legendary, pos), bst)
    ref_pos = positions.index("fully evolved")
    per_gen = []
    for k in gens:
        m = gen == k
        x = np.zeros(len(b))
        x[0] = 1
        if k != gens[0]:
            x[gens.index(k)] = 1
        x[len(gens) + ref_pos] = 1   # columns: intercept, gens[1:], legendary, positions[1:]
        new = [rows[i] for i in np.where(m)[0]]
        regular = [r for r in new if not r["legendary"]]
        top_regular = max(regular, key=lambda r: r["bst"]) if regular else None
        joined = np.bincount(labels[m], minlength=len(names))
        per_gen.append({
            "gen": int(k), "count": int(m.sum()), "legendaries": int(legendary[m].sum()),
            "rawMean": round(float(bst[m].mean()), 1), "adjustedMean": round(float(x @ b), 1),
            "brightestNewcomer": top_regular["dex"] if top_regular else None,
            "mostJoined": names[int(joined.argmax())], "mostJoinedCount": int(joined.max()),
        })
    jumps = [(per_gen[i]["adjustedMean"] - per_gen[i - 1]["adjustedMean"], per_gen[i - 1]["gen"], per_gen[i]["gen"]) for i in range(1, len(per_gen))]
    big = max(jumps)
    if lo > 0:
        verdict = f"Yes, but it’s small: about {adj_slope:+.1f} points per generation once Legendaries and evolution stage are accounted for (likely between {lo:+.1f} and {hi:+.1f})."
    elif hi < 0:
        verdict = f"No. Once Legendaries and evolution stage are accounted for, totals actually fall by about {abs(adj_slope):.1f} points per generation."
    else:
        verdict = f"Not clearly. Once Legendaries and evolution stage are accounted for, the trend is {adj_slope:+.1f} points per generation, and the likely range ({lo:+.1f} to {hi:+.1f}) includes zero."
    return {
        "rawSlope": round(float(raw_slope), 2), "adjustedSlope": round(float(adj_slope), 2),
        "range95": [round(float(lo), 2), round(float(hi), 2)], "verdict": verdict,
        "biggestJump": {"from": big[1], "to": big[2], "points": round(float(big[0]), 1)},
        "perGeneration": per_gen,
    }


def build(rows: list[dict]) -> dict:
    x = feature_matrix(rows)
    coords = layout(x)
    labels = AgglomerativeClustering(N_CONSTELLATIONS, linkage="ward").fit_predict(coords)

    stats = np.array([[r[s] for s in STATS] for r in rows], dtype=float)
    bst = stats.sum(1)
    z_all = zscore(np.hstack([stats, bst[:, None]]))
    profiles = np.array([z_all[labels == c].mean(0) for c in range(N_CONSTELLATIONS)])
    archetype_of = name_constellations(profiles)

    # number constellations left to right, top to bottom, so ids stay readable
    centres = np.array([coords[labels == c].mean(0) for c in range(N_CONSTELLATIONS)])
    order = np.lexsort((centres[:, 0], np.round(centres[:, 1] * 3)))
    remap = {int(old): new for new, old in enumerate(order)}
    labels = np.array([remap[int(c)] for c in labels])
    profiles = profiles[order]
    archetype_of = [archetype_of[i] for i in order]
    names = [ARCHETYPES[a][0] for a in archetype_of]

    constellations = []
    for c in range(N_CONSTELLATIONS):
        members = np.where(labels == c)[0].tolist()
        pts = coords[members]
        brightest = sorted(members, key=lambda i: -bst[i])[:3]
        constellations.append({
            "id": c, "name": names[c], "archetype": ARCHETYPES[archetype_of[c]][1],
            "description": describe(profiles[c]), "size": len(members),
            "colour": PALETTE[c % len(PALETTE)],
            "centre": [round(float(v), 4) for v in pts.mean(0)],
            "spread": round(float(np.sqrt(((pts - pts.mean(0)) ** 2).sum(1).mean())), 4),
            "brightest": [rows[i]["dex"] for i in brightest],
            "lines": [[rows[a]["dex"], rows[b]["dex"]] for a, b in figure_edges(members, coords, bst)],
            "profile": {k: round(float(v), 2) for k, v in zip(STATS + ["bst"], profiles[c])},
        })

    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    nearest = np.argsort(d, 1)[:, :5]

    stars = []
    for i, r in enumerate(rows):
        stars.append({
            "n": r["dex"], "name": r["name"], "t1": r["type1"], "t2": r["type2"],
            "s": [r[k] for k in STATS], "bst": r["bst"], "gen": r["generation"], "leg": r["legendary"],
            "pos": r["position"], "x": round(float(coords[i, 0]), 4), "y": round(float(coords[i, 1]), 4),
            "c": int(labels[i]), "like": [rows[j]["dex"] for j in nearest[i]],
            "why": reason(r, z_all[i], profiles[labels[i]], stats, names[labels[i]]),
        })
    return {"constellations": constellations, "stars": stars, "powerCreep": power_creep(rows, labels, names)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=str(ROOT / "data" / "pokemon.csv"))
    ap.add_argument("--output", default=str(ROOT / "data" / "sky.json"))
    ap.add_argument("--force", action="store_true", help="rebuild even if the Pokémon data hasn't changed")
    args = ap.parse_args()
    src, out = Path(args.input), Path(args.output)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    if out.exists() and not args.force:
        old = json.loads(out.read_text(encoding="utf-8"))
        if old.get("sourceHash") == digest:
            print("Pokémon data unchanged: keeping the existing sky so stars stay where they are.")
            return
    rows = load(src)
    sky = build(rows)
    sky = {"sourceHash": digest, "built": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "count": len(rows), **sky}
    out.write_text(json.dumps(sky, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Built {out} with {len(rows)} stars in {len(sky['constellations'])} constellations.")
    for c in sky["constellations"]:
        print(f"  {c['name']:16s} {c['size']:4d}  {c['description']}")
    print("  Power creep:", sky["powerCreep"]["verdict"])


if __name__ == "__main__":
    main()

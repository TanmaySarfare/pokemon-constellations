#!/usr/bin/env python3
"""Refresh data/pokemon.csv from PokéAPI's open dataset.

PokéAPI publishes its whole database as CSV files on GitHub. Reading those six files is
one quick download instead of 2,000+ API calls, which keeps the load on PokéAPI's free
servers low. The new file only replaces the old one if it passes sanity checks.

Run:  python scripts/fetch_pokeapi.py
"""
from __future__ import annotations

import csv
import io
import os
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = os.environ.get("POKEAPI_CSV", "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/")
FILES = ["pokemon_species.csv", "pokemon.csv", "pokemon_stats.csv", "pokemon_types.csv", "types.csv", "pokemon_species_names.csv"]
STAT_IDS = {1: "hp", 2: "attack", 3: "defense", 4: "spAtk", 5: "spDef", 6: "speed"}
ENGLISH = "9"
COLUMNS = ["dex", "name", "type1", "type2", "hp", "attack", "defense", "spAtk", "spDef", "speed", "generation", "evolvesFrom", "familyRoot", "stage", "legendary"]


def download(name: str) -> list[dict]:
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "pokemon-constellations data pipeline"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode("utf-8"))))


def build_rows(t: dict[str, list[dict]]) -> list[dict]:
    species = {int(r["id"]): r for r in t["pokemon_species.csv"]}
    names = {int(r["pokemon_species_id"]): r["name"] for r in t["pokemon_species_names.csv"] if r["local_language_id"] == ENGLISH}
    default_form = {int(r["species_id"]): int(r["id"]) for r in t["pokemon.csv"] if r["is_default"] == "1"}
    stats: dict[int, dict] = defaultdict(dict)
    for r in t["pokemon_stats.csv"]:
        sid = int(r["stat_id"])
        if sid in STAT_IDS:
            stats[int(r["pokemon_id"])][STAT_IDS[sid]] = int(r["base_stat"])
    type_name = {int(r["id"]): r["identifier"].capitalize() for r in t["types.csv"]}
    types: dict[int, dict] = defaultdict(dict)
    for r in t["pokemon_types.csv"]:
        types[int(r["pokemon_id"])][int(r["slot"])] = type_name[int(r["type_id"])]

    def parent(sid: int) -> int:
        v = species[sid]["evolves_from_species_id"]
        return int(v) if v else 0

    rows = []
    for sid in sorted(species):
        pid = default_form.get(sid)
        if pid is None or len(stats[pid]) < 6 or 1 not in types[pid]:
            continue
        root, stage = sid, 1
        while parent(root):
            root, stage = parent(root), stage + 1
        sp = species[sid]
        rows.append({
            "dex": sid, "name": names.get(sid, sp["identifier"].title()),
            "type1": types[pid][1], "type2": types[pid].get(2, ""),
            **stats[pid],
            "generation": int(sp["generation_id"]), "evolvesFrom": parent(sid) or "",
            "familyRoot": root, "stage": stage,
            "legendary": 2 if sp["is_mythical"] == "1" else 1 if sp["is_legendary"] == "1" else 0,
        })
    return rows


def sane(rows: list[dict], previous: int) -> str | None:
    if len(rows) < max(1000, previous):
        return f"only {len(rows)} Pokémon (had {previous})"
    if len({r["dex"] for r in rows}) != len(rows):
        return "duplicate Pokédex numbers"
    if any(not 1 <= r[k] <= 255 for r in rows for k in STAT_IDS.values()):
        return "a base stat outside 1-255"
    return None


def main() -> int:
    out = ROOT / "data" / "pokemon.csv"
    previous = sum(1 for _ in out.open(encoding="utf-8")) - 1 if out.exists() else 0
    try:
        tables = {name: download(name) for name in FILES}
        rows = build_rows(tables)
    except Exception as e:   # network trouble or a changed file layout: keep what we have
        print(f"Couldn't refresh from PokéAPI ({e}); keeping the existing data.")
        return 0
    problem = sane(rows, previous)
    if problem:
        print(f"PokéAPI data looks wrong ({problem}); keeping the existing data.")
        return 0
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"Refreshed {out} with {len(rows)} Pokémon from PokéAPI.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

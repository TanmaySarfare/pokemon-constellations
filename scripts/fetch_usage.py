#!/usr/bin/env python3
"""Download Smogon's monthly competitive usage statistics into data/usage.json.

Smogon publishes usage for each battle format every month at https://www.smogon.com/stats/.
This script reads the last few months for one format (Gen 9 OU by default), matches each
entry to a Pokédex number (alternate forms count towards their species) and saves:

  {"format": "gen9ou", "rating": 1695, "months": ["2025-11", ...],
   "usage": {"984": [34.39, 33.1, ...], ...}}     usage % per month, null when absent

Run:  python scripts/fetch_usage.py [--format gen9ou] [--rating 1695] [--months 12]
If Smogon can't be reached, the existing data/usage.json is left untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://www.smogon.com/stats/"
HEADERS = {"User-Agent": "pokemon-constellations data pipeline (GitHub Actions; monthly)"}
ROW = re.compile(r"^\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([\d.]+)%")
MONTH = re.compile(r'href="(\d{4}-\d{2})/"')


def norm(name: str) -> str:
    """'Farfetch’d' -> 'farfetchd', 'Nidoran♀' / 'Nidoran-F' -> 'nidoranf', 'Flabébé' -> 'flabebe'."""
    s = name.replace("♀", "f").replace("♂", "m")
    s = unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def parse_usage(text: str) -> list[tuple[str, float]]:
    """Rows of a Smogon usage table: (Pokémon name as Smogon writes it, usage %)."""
    out = []
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            out.append((m.group(2).strip(), float(m.group(3))))
    return out


def match_dex(smogon_name: str, index: dict[str, int]) -> int | None:
    """Exact name first, then drop form suffixes: 'Landorus-Therian' -> 'Landorus'."""
    parts = smogon_name.split("-")
    for cut in range(len(parts), 0, -1):
        key = norm("-".join(parts[:cut]))
        if key in index:
            return index[key]
    return None


def aggregate(rows: list[tuple[str, float]], index: dict[str, int]) -> tuple[dict[int, float], list[str]]:
    totals: dict[int, float] = {}
    unmatched = []
    for name, pct in rows:
        dex = match_dex(name, index)
        if dex is None:
            unmatched.append(name)
            continue
        totals[dex] = min(100.0, totals.get(dex, 0.0) + pct)   # forms of one species add up
    return totals, unmatched


def get(url: str, tries: int = 3) -> str | None:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 * (attempt + 1))
    return None


def load_index(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8") as f:
        return {norm(r["name"]): int(r["dex"]) for r in csv.DictReader(f)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--format", default="gen9ou")
    ap.add_argument("--rating", default="1695", help="rating cutoff; falls back to 1630 or 1500 if missing")
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--output", default=str(ROOT / "data" / "usage.json"))
    args = ap.parse_args()

    index = load_index(ROOT / "data" / "pokemon.csv")
    listing = get(BASE)
    if not listing:
        print("Couldn't reach Smogon; keeping the existing usage data.")
        return 0
    months = sorted(set(MONTH.findall(listing)))[-(args.months + 3):]
    found: list[tuple[str, dict[int, float]]] = []
    rating_used = args.rating
    for month in months:
        for rating in dict.fromkeys([args.rating, "1630", "1500"]):
            text = get(f"{BASE}{month}/{args.format}-{rating}.txt")
            time.sleep(1)    # be gentle with Smogon's server
            if text:
                totals, unmatched = aggregate(parse_usage(text), index)
                if totals:
                    found.append((month, totals))
                    rating_used = rating
                    if unmatched:
                        print(f"{month}: couldn't match {len(unmatched)} names, e.g. {unmatched[:5]}")
                    break
    found = found[-args.months:]
    if not found:
        print(f"No usage files found for {args.format}; keeping the existing usage data.")
        return 0
    dexes = sorted({d for _, t in found for d, v in t.items() if v >= 0.01})
    data = {
        "source": "Smogon University usage statistics", "url": BASE, "format": args.format,
        "rating": int(rating_used), "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "months": [m for m, _ in found],
        "usage": {str(d): [round(t[d], 3) if d in t else None for _, t in found] for d in dexes},
    }
    Path(args.output).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Saved usage for {len(dexes)} Pokémon across {len(found)} months ({found[0][0]} to {found[-1][0]}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

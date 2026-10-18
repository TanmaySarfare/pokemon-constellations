"""Tests for the data pipeline. Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_sky      # noqa: E402
import fetch_pokeapi  # noqa: E402
import fetch_usage    # noqa: E402

# A few lines in the layout of a Smogon usage file (numbers are made up for the test).
SMOGON_SAMPLE = """ Total battles: 1000
 Avg. weight/team: 0.02
 + ---- + ------------------ + --------- + ------ + ------- + ------ + ------- +
 | Rank | Pokemon            | Usage %   | Raw    | %       | Real   | %       |
 + ---- + ------------------ + --------- + ------ + ------- + ------ + ------- +
 | 1    | Great Tusk         | 30.50000% | 5000   | 30.000% | 4000   | 29.000% |
 | 2    | Landorus-Therian   | 20.25000% | 3000   | 20.000% | 2500   | 19.000% |
 | 3    | Landorus           |  2.00000% | 300    |  2.000% | 250    |  1.900% |
 | 4    | Ho-Oh              |  1.50000% | 200    |  1.500% | 150    |  1.400% |
 | 5    | Mystery-Mon        |  0.50000% | 50     |  0.500% | 40     |  0.400% |
 + ---- + ------------------ + --------- + ------ + ------- + ------ + ------- +
"""
INDEX = {fetch_usage.norm(n): d for n, d in [("Great Tusk", 984), ("Landorus", 645), ("Ho-Oh", 250), ("Nidoran♀", 29),
                                               ("Farfetch’d", 83), ("Urshifu", 892), ("Porygon-Z", 474), ("Mr. Mime", 122)]}


class UsageTests(unittest.TestCase):
    def test_reads_table_rows(self):
        rows = fetch_usage.parse_usage(SMOGON_SAMPLE)
        self.assertEqual(rows[0], ("Great Tusk", 30.5))
        self.assertEqual(len(rows), 5)

    def test_matches_names_and_forms(self):
        cases = {"Landorus-Therian": 645, "Ho-Oh": 250, "Nidoran-F": 29, "Farfetch'd": 83, "Farfetch’d-Galar": 83,
                 "Urshifu-Rapid-Strike": 892, "Porygon-Z": 474, "Mr. Mime-Galar": 122, "Nobody": None}
        for name, dex in cases.items():
            self.assertEqual(fetch_usage.match_dex(name, INDEX), dex, name)

    def test_forms_add_up(self):
        totals, unmatched = fetch_usage.aggregate(fetch_usage.parse_usage(SMOGON_SAMPLE), INDEX)
        self.assertAlmostEqual(totals[645], 22.25)
        self.assertEqual(unmatched, ["Mystery-Mon"])


class PokeApiTests(unittest.TestCase):
    def tables(self):
        sp = lambda i, ident, gen, frm="", leg="0", myth="0": {"id": str(i), "identifier": ident, "generation_id": str(gen), "evolves_from_species_id": frm, "is_legendary": leg, "is_mythical": myth}
        species = [sp(1, "bulbasaur", 1), sp(2, "ivysaur", 1, "1"), sp(3, "venusaur", 1, "2"), sp(150, "mewtwo", 1, leg="1"), sp(151, "mew", 1, myth="1")]
        pokemon = [{"id": str(i), "species_id": str(i), "is_default": "1"} for i in (1, 2, 3, 150, 151)] + [{"id": "10033", "species_id": "3", "is_default": "0"}]
        stats = [{"pokemon_id": str(p), "stat_id": str(s), "base_stat": str(40 + s)} for p in (1, 2, 3, 150, 151, 10033) for s in range(1, 7)]
        types = [{"pokemon_id": "1", "type_id": "12", "slot": "1"}, {"pokemon_id": "1", "type_id": "4", "slot": "2"},
                 {"pokemon_id": "2", "type_id": "12", "slot": "1"}, {"pokemon_id": "3", "type_id": "12", "slot": "1"},
                 {"pokemon_id": "150", "type_id": "14", "slot": "1"}, {"pokemon_id": "151", "type_id": "14", "slot": "1"}]
        type_rows = [{"id": "4", "identifier": "poison"}, {"id": "12", "identifier": "grass"}, {"id": "14", "identifier": "psychic"}]
        names = [{"pokemon_species_id": str(i), "local_language_id": "9", "name": n} for i, n in ((1, "Bulbasaur"), (2, "Ivysaur"), (3, "Venusaur"), (150, "Mewtwo"), (151, "Mew"))]
        names.append({"pokemon_species_id": "1", "local_language_id": "1", "name": "フシギダネ"})
        return {"pokemon_species.csv": species, "pokemon.csv": pokemon, "pokemon_stats.csv": stats, "pokemon_types.csv": types, "types.csv": type_rows, "pokemon_species_names.csv": names}

    def test_builds_rows(self):
        rows = {r["dex"]: r for r in fetch_pokeapi.build_rows(self.tables())}
        self.assertEqual(rows[1]["name"], "Bulbasaur")
        self.assertEqual((rows[1]["type1"], rows[1]["type2"]), ("Grass", "Poison"))
        self.assertEqual((rows[3]["stage"], rows[3]["familyRoot"], rows[3]["evolvesFrom"]), (3, 1, 2))
        self.assertEqual((rows[150]["legendary"], rows[151]["legendary"], rows[1]["legendary"]), (1, 2, 0))
        self.assertEqual(rows[2]["hp"], 41)
        self.assertEqual(len(rows), 5)       # the alternate form is ignored

    def test_rejects_short_data(self):
        self.assertIsNotNone(fetch_pokeapi.sane(fetch_pokeapi.build_rows(self.tables()), 1025))


class SkyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = build_sky.load(ROOT / "data" / "pokemon.csv")
        cls.sky = build_sky.build(cls.rows)

    def test_every_star_has_a_place(self):
        stars = self.sky["stars"]
        self.assertEqual(len(stars), len(self.rows))
        for s in stars:
            self.assertTrue(0 <= s["x"] <= 1 and 0 <= s["y"] <= 1)
            self.assertEqual(len(s["like"]), 5)
            self.assertNotIn(s["n"], s["like"])
            self.assertTrue(s["why"].startswith("In The "))

    def test_constellations_are_named_once_and_drawn(self):
        cons = self.sky["constellations"]
        self.assertEqual(len(cons), build_sky.N_CONSTELLATIONS)
        self.assertEqual(len({c["name"] for c in cons}), len(cons))
        self.assertEqual(sum(c["size"] for c in cons), len(self.rows))
        for c in cons:
            self.assertGreaterEqual(len(c["lines"]), 4)

    def test_power_creep_covers_every_generation(self):
        pc = self.sky["powerCreep"]
        self.assertEqual([g["gen"] for g in pc["perGeneration"]], sorted({r["generation"] for r in self.rows}))
        self.assertLessEqual(pc["range95"][0], pc["adjustedSlope"])
        self.assertLessEqual(pc["adjustedSlope"], pc["range95"][1])

    def test_plain_language_helpers(self):
        import numpy as np
        self.assertEqual(build_sky.percentile_phrase(np.arange(100), 99), "top 1%")
        self.assertEqual(build_sky.percentile_phrase(np.arange(100), 10), "bottom 10%")
        self.assertEqual(build_sky.describe(np.array([0, 0, 1.5, 0, 0, -1.2, 0])), "Very high Defense, very low Speed")


if __name__ == "__main__":
    unittest.main()

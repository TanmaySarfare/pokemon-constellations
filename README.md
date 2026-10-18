# Pokémon Constellations

**All 1,025 Pokémon as stars in a night sky, arranged by how they actually play.**
Pokémon with similar stats sit close together, the constellations are groups the data found on its own, and once a month the sky updates with real competitive usage.

**Live site:** https://tanmaysarfare.github.io/pokemon-constellations/

![The sky on desktop](docs/screenshots/desktop.png)

## What you can do

- **Explore the sky.** Drag, pinch or scroll to zoom. Names fade in as you get closer.
- **Tap a star** to see its stats, which constellation it belongs to and *why* (for example, “Snorlax belongs to The Colossus for its Attack 110 (top 16%) and HP 160 (top 1%)”), plus the five Pokémon it plays most like.
- **Tap a constellation** to highlight it and read what its members have in common.
- **Play the generations** as a time-lapse and watch where each generation’s newcomers landed, next to a chart that answers *is there power creep?*
- **Switch brightness to competitive usage** and slide through the months to watch Pokémon rise and fade in Smogon’s Gen 9 OU.
- **Draw your own constellation**, save it, and share it as a link.

## How it works

```mermaid
flowchart LR
  A[PokéAPI open dataset] -->|fetch_pokeapi.py| B[data/pokemon.csv]
  B -->|build_sky.py| C[data/sky.json]
  D[Smogon monthly usage stats] -->|fetch_usage.py| E[data/usage.json]
  C --> F[index.html]
  E --> F
```

A GitHub Actions workflow runs on the 5th of every month (and on demand). It refreshes the Pokémon data from PokéAPI, downloads the latest Smogon usage statistics, rebuilds the sky only if the Pokémon data changed (so stars don’t jump around), commits the new data and republishes the site. If a source can’t be reached, the last good data is kept.

### The analysis (`scripts/build_sky.py`)

| Step | Method | Why |
|---|---|---|
| Describe each Pokémon | How its base stat total is shared across the six stats, plus its overall power (log of the total), all standardised | Separates *role* (fast attacker, wall…) from *strength*, so a weak and a strong Pokémon with the same role still look alike |
| Place the stars | t-SNE (scikit-learn), fixed seed | Puts similar Pokémon next to each other in 2D |
| Find constellations | Ward hierarchical clustering into 12 groups | Compact groups that sit together in the sky (96% of each star’s nearest neighbours share its group) |
| Name them | Match each group’s average stat profile to 15 archetypes with the Hungarian algorithm | Each constellation gets the most fitting name, and no name is used twice |
| Draw them | Minimum spanning tree over each group’s brightest stars | Joins the brightest stars with the shortest lines, like real constellations |
| Explain them | Percentiles of the stats that define each group | Every star says why it belongs, in plain numbers |
| Look-alikes | Five nearest neighbours in the stat space | “Plays most like…” |
| Power creep | Least squares: base stat total by generation, controlling for Legendary status and evolution stage; 2,000 bootstrap resamples for the range | Raw averages mislead because later generations added more Legendaries and fully evolved Pokémon |

### What the data says about power creep

Raw averages rise by about 6 points per generation, but once Legendaries and evolution stage are taken into account the trend is only about **+1.4 points per generation** (likely between +0.1 and +2.7). So there is power creep, but it’s small. The biggest jump is from Gen 3 to Gen 4.

*(These figures come from the starting dataset and will update automatically once the workflow refreshes the data from PokéAPI.)*

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
python -m unittest discover -s tests -v      # 9 tests
python scripts/fetch_pokeapi.py              # optional: refresh Pokémon data
python scripts/fetch_usage.py                # optional: download usage stats
python scripts/build_sky.py --force          # rebuild data/sky.json
python -m http.server 8000                   # then open http://localhost:8000
```

## Project structure

```
index.html                 the site (canvas sky, no build step)
data/pokemon.csv           base stats, types, generations, evolutions, Legendary status
data/sky.json              positions, constellations, look-alikes, power creep results
data/usage.json            monthly competitive usage (created by the workflow)
scripts/build_sky.py       the analysis
scripts/fetch_pokeapi.py   refreshes Pokémon data from PokéAPI's open dataset
scripts/fetch_usage.py     downloads Smogon's monthly usage statistics
tests/test_pipeline.py     unit tests for all three scripts
.github/workflows/update.yml  monthly update and GitHub Pages deploy
```

## Data sources

- **Pokémon data:** [PokéAPI](https://pokeapi.co/), read from its open CSV dataset on GitHub (one download instead of thousands of API calls).
- **Competitive usage:** [Smogon University usage statistics](https://www.smogon.com/stats/), Gen 9 OU at the 1695 rating cutoff by default (change it with `--format` and `--rating`).

## Credits

Made by **Tanmay Sarfare**: [Instagram @tanmay_4115](https://www.instagram.com/tanmay_4115/) · [LinkedIn](https://www.linkedin.com/in/tanmaysarfare)

A fan project, not affiliated with Nintendo, Game Freak or The Pokémon Company. Pokémon and Pokémon character names are trademarks of Nintendo.

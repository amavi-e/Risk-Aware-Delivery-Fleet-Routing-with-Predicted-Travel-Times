# Risk-aware delivery fleet routing (CM4607 Part A prototype)

ML forecasts travel-time *distributions* from real NYC taxi GPS trips, a Monte Carlo
generator turns them into possible future traffic days, and a DEAP genetic algorithm
finds the van routes that are cheapest and most reliable across those days.

## Data source

**NYC Yellow Taxi Trip Data** on Kaggle:
https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data

These are the official NYC Taxi & Limousine Commission (TLC) trip records
(https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) for Jan 2015 and
Jan-Mar 2016, in their original form *with GPS pickup/drop-off coordinates*. The files
now served by the TLC and NYC Open Data sites give only taxi-zone numbers, which are
too coarse for street-level travel times. The project uses `yellow_tripdata_2016-03.csv`,
3-10 March 2016.

## How to run (VS Code terminal, inside this folder)

```bash
pip install -r requirements.txt
```

**Step 1: download and clean the data (once)**

Option A, automatic (needs a free Kaggle API token):
1. kaggle.com, then profile picture, then Settings, then API, then **Create New Token**. This downloads `kaggle.json`.
2. Save it as `C:\Users\<you>\.kaggle\kaggle.json` (Windows) or `~/.kaggle/kaggle.json` (macOS/Linux).
3. Run:
```bash
python scripts/download_data.py
```

Option B, manual: download `yellow_tripdata_2016-03.csv` from the Kaggle page (unzip it if needed), then
```bash
python scripts/download_data.py --csv "path/to/yellow_tripdata_2016-03.csv"
```

Cleaning keeps trips that start and end in Manhattan, last 1-120 minutes, are longer
than 0.2 km and average 1-60 km/h, then saves a random 300,000-trip sample to
`data/nyc_taxi_sample.csv`. Days 3-7 March train the model, 8 March calibrates its
uncertainty band, and 9-10 March are unseen test days.

**Step 2: run the whole pipeline**
```bash
python run_all.py
```
About 10-20 minutes depending on the CPU (it uses up to 4 cores). Results are
reproducible (fixed random seeds).

## Outputs (`outputs/`)

| File | What it is |
|---|---|
| `results.json` | all metrics: ML accuracy, GA results, baselines, tuning, risk sensitivity |
| `route_sheet.csv` | final plan: van, stop order, window, median ETA, P(late) |
| `routes_map.html` | interactive map of the final routes (open in a browser) |
| `instance.csv` | the 50-customer delivery instance |
| `travel_time_model.pkl` | trained quantile LightGBM model |
| `figures/` | every figure used in the report, including the diagrams |

## Code map (matches the modular diagram)

| Module | File |
|---|---|
| M1 Data ingestion & features | `scripts/download_data.py`, `src/data_prep.py` |
| M2 Probabilistic travel-time ML | `src/travel_model.py` |
| M3 Delivery instance builder | `src/instance.py` |
| M4 Scenario generator (Monte Carlo) | `src/scenarios.py` |
| M5 Simulator & fitness function | `src/evaluator.py` |
| M6 Genetic algorithm (DEAP) | `src/ga.py`, baselines in `src/baselines.py` |
| M7 Validation & decision support | `src/visualise.py`, `run_all.py` |
| Diagrams (holistic, modular, chromosome) | `scripts/draw_diagrams.py` |
| Settings (costs, GA parameters, fleet) | `src/config.py` |

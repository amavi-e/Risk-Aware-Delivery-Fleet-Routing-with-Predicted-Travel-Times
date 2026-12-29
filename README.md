# Risk-Aware Delivery Fleet Routing with Machine Learning and a Genetic Algorithm

CM4607 Computational Intelligence coursework.

## About the project

Last-mile delivery companies must decide each morning which van serves which customer and in what order. Most customers book a two-hour delivery window, every van has a capacity limit and travel times in a city change through the day and are never known in advance. A plan that looks perfect on an "average" day can fail badly when traffic is heavy.

This project builds an adaptive AI system that plans delivery routes for **50 customers and 5 vans in Manhattan, New York**. It combines machine learning with evolutionary computation:

1. **Predict:** a LightGBM model trained on real NYC taxi GPS trips learns how long a journey takes at each hour of the day. It predicts a *range* of times (10th, 50th and 90th percentiles), not a single value.
2. **Simulate:** a Monte Carlo generator uses those ranges to create many possible future traffic days, including bad ones.
3. **Optimise:** a genetic algorithm (DEAP) evolves route plans and scores each plan across 30 simulated days. It balances the average cost against the cost of the worst days (CVaR).

## Why a genetic algorithm?

With 50 stops and 5 vans there are about **6 × 10⁶⁹ possible plans**, far too many to check one by one. Travel times come from an ML model rather than a formula, time windows make the problem highly constrained and lateness penalties make the cost function jumpy and non-smooth. Exact and gradient-based optimisation methods do not suit this problem and simple dispatch rules give poor plans. A genetic algorithm searches this huge space efficiently and can optimise directly against uncertain, simulated futures.

## Data

Real NYC Taxi & Limousine Commission yellow taxi trip records, 3 to 10 March 2016, with GPS pickup and drop-off coordinates. Source: [NYC Yellow Taxi Trip Data on Kaggle](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data?select=yellow_tripdata_2016-03.csv). About 2.76 million cleaned Manhattan trips, sampled to 300,000 and split by day into training, calibration and test sets.

## How to run

1. Install the packages:

```bash
pip install -r requirements.txt
```

2. Download `yellow_tripdata_2016-03.csv` manually from the Kaggle page above, then clean it:

```bash
python scripts/download_data.py --csv "path/to/yellow_tripdata_2016-03.csv"
```

3. Run the whole pipeline (about 10-20 minutes):

```bash
python run_all.py
```
All results are saved in `outputs/`: `results.json`, `route_sheet.csv`, `routes_map.html` and `figures/`.

## Results

Each plan was tested on 500 simulated traffic days that the optimiser never saw.

| Method | Mean cost per day | Days with every delivery on time |
|---|---:|---:|
| Nearest-neighbour rule | £915 | 2% |
| GA using a single median forecast | £615 | 21% |
| **GA planning over many scenarios (this project)** | **£608** | **65%** |

- The robust GA plan is **33% cheaper** than a simple nearest-stop rule.
- It delivers everything on time on **three times as many days** as a GA that plans on one median forecast.
- The travel-time model's average error is 2.5 minutes, against 3.9 for a simple baseline and its 80% prediction range covered 80.7% of real test trips.

## Tech stack

Python · LightGBM · scikit-learn · DEAP · NumPy · pandas · Matplotlib · Folium
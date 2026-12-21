"""
Step 1 of the pipeline: download real NYC yellow-taxi trips, clean them and
save the sample the model is trained on (data/nyc_taxi_sample.csv).

DATA SOURCE
  Kaggle dataset "NYC Yellow Taxi Trip Data" (elemento)
  https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data
  It contains the original NYC Taxi & Limousine Commission (TLC) yellow-taxi
  trip records (https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
  for January 2015 and January-March 2016, *with GPS pickup and drop-off
  coordinates*. The current files on the TLC / NYC Open Data sites only give
  taxi-zone numbers, which are too coarse for street-level travel times.

  By default the file yellow_tripdata_2016-03.csv is used and the 8 days
  3-10 March 2016 (Thursday to Thursday) are kept.

OPTION A - automatic download (needs a free Kaggle API token)
  1. pip install kaggle
  2. kaggle.com -> click your profile picture -> Settings -> API ->
     "Create New Token". This downloads kaggle.json.
  3. Save it as  C:\\Users\\<you>\\.kaggle\\kaggle.json   (Windows)
             or  ~/.kaggle/kaggle.json                     (macOS / Linux)
  4. python scripts/download_data.py

OPTION B - manual download (no token)
  1. Open the Kaggle page above, select yellow_tripdata_2016-03.csv and
     click Download. Unzip it if it arrives as a .zip.
  2. python scripts/download_data.py --csv "path/to/yellow_tripdata_2016-03.csv"

CLEANING (src/data_prep.clean_trips)
  - keep only the chosen week
  - pickup and drop-off inside the Manhattan box (lat 40.70-40.88, lon -74.02 to -73.905),
    which removes 0,0 and other bad GPS points
  - duration 1-120 minutes, straight-line distance > 0.2 km, average speed 1-60 km/h
  - random sample of 300,000 trips (fixed seed, so it is reproducible)
  The last two days of the week become the ML test set, the day before them
  the calibration set, and the earlier days the training set.

Then run step 2:  python run_all.py
"""
import argparse
import glob
import os
import sys
import zipfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data_prep import clean_trips  # noqa: E402
from src import config as C  # noqa: E402

RAW_DIR = os.path.join(ROOT, "data", "raw")
KAGGLE_DATASET = "elemento/nyc-yellow-taxi-trip-data"
COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime",
        "pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]


def download_from_kaggle(file_name):
    """Downloads one CSV of the Kaggle dataset into data/raw/ (skipped if present)."""
    os.makedirs(RAW_DIR, exist_ok=True)
    csv = os.path.join(RAW_DIR, file_name)
    if os.path.exists(csv):
        print("Already downloaded:", csv)
        return csv
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("The 'kaggle' package is missing: run  pip install kaggle  "
                 "(or download the file by hand and use --csv, see the top of this file).")
    api = KaggleApi()
    api.authenticate()  # reads ~/.kaggle/kaggle.json
    print(f"Downloading {file_name} from https://www.kaggle.com/datasets/{KAGGLE_DATASET} "
          "(about 2 GB, this can take a while) ...")
    api.dataset_download_file(KAGGLE_DATASET, file_name, path=RAW_DIR)
    for z in glob.glob(os.path.join(RAW_DIR, "*.zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(RAW_DIR)
        os.remove(z)
    if not os.path.exists(csv):
        sys.exit(f"Download finished but {csv} was not found; check data/raw/.")
    return csv


def read_week(csv, start, end, chunksize=1_000_000):
    """The CSV is about 2 GB, so it is read in chunks and only the chosen days are kept."""
    header = pd.read_csv(csv, nrows=0).columns
    missing = [c for c in COLS if c not in header]
    if missing:
        sys.exit(f"{csv} has no column(s) {missing}. The model needs GPS coordinates; "
                 "use one of the Kaggle files listed in the docstring.")
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    parts, n = [], 0
    for ch in pd.read_csv(csv, usecols=COLS, chunksize=chunksize,
                          parse_dates=["tpep_pickup_datetime"]):
        n += len(ch)
        t = ch.tpep_pickup_datetime
        parts.append(ch[(t >= t0) & (t < t1)])
        print(f"\r  read {n:,} rows", end="", flush=True)
    print()
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="use a CSV you downloaded by hand instead of the Kaggle API")
    ap.add_argument("--file", default="yellow_tripdata_2016-03.csv",
                    help="Kaggle file: yellow_tripdata_2015-01.csv, _2016-01, _2016-02 or _2016-03")
    ap.add_argument("--start", default="2016-03-03", help="first day kept (YYYY-MM-DD)")
    ap.add_argument("--end", default="2016-03-10", help="last day kept (YYYY-MM-DD)")
    ap.add_argument("--n", type=int, default=300_000, help="number of trips in the saved sample")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    csv = a.csv or download_from_kaggle(a.file)
    df = read_week(csv, a.start, a.end)
    print(f"trips {a.start} to {a.end}: {len(df):,}")
    if df.empty:
        sys.exit("No trips in that date range; check --start/--end against the file's month.")
    df = clean_trips(df)
    print(f"after cleaning (Manhattan, valid durations and speeds): {len(df):,}")
    print("trips per day:\n" + df.pickup_datetime.dt.date.value_counts().sort_index().to_string())
    df = df.sample(n=min(a.n, len(df)), random_state=a.seed).sort_values("pickup_datetime")
    df.to_csv(C.TAXI_SAMPLE, index=False, float_format="%.6f")
    print(f"saved {len(df):,} trips to {C.TAXI_SAMPLE}\nNext:  python run_all.py")


if __name__ == "__main__":
    main()

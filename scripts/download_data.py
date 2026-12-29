"""
Data: yellow_tripdata_2016-03.csv, downloaded manually from Kaggle
https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data

Cleaning:
  - keep 3-10 March 2016
  - keep trips inside the Manhattan box (removes bad GPS points)
  - keep trips of 1-120 min, over 0.2 km, at 1-60 km/h
  - take a random sample of 300,000 trips (fixed seed)

sample used to train the model (data/nyc_taxi_sample.csv).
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

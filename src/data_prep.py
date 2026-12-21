"""Module 1 - Data ingestion, cleaning and feature engineering.

Input : raw NYC taxi trip records (pickup/dropoff time and GPS coordinates)
Output: a clean feature table X and target y = log(travel time in minutes)
"""
import numpy as np
import pandas as pd

from . import config as C

R_EARTH_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    y = np.sin(lon2 - lon1) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def in_box(lat, lon):
    return (lat.between(C.LAT_MIN, C.LAT_MAX) & lon.between(C.LON_MIN, C.LON_MAX))


def clean_trips(df):
    """Remove GPS errors, impossible durations and speeds; keep Manhattan trips."""
    df = df.rename(columns={"tpep_pickup_datetime": "pickup_datetime",
                            "tpep_dropoff_datetime": "dropoff_datetime"})
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    df["dropoff_datetime"] = pd.to_datetime(df["dropoff_datetime"])
    df = df[in_box(df.pickup_latitude, df.pickup_longitude)
            & in_box(df.dropoff_latitude, df.dropoff_longitude)].copy()
    df["duration_min"] = (df.dropoff_datetime - df.pickup_datetime).dt.total_seconds() / 60
    df["dist_km"] = haversine_km(df.pickup_latitude, df.pickup_longitude,
                                 df.dropoff_latitude, df.dropoff_longitude)
    speed = df.dist_km / (df.duration_min / 60)
    ok = (df.duration_min.between(1, 120) & (df.dist_km > 0.2)
          & speed.between(1, 60))
    keep = ["pickup_datetime", "pickup_latitude", "pickup_longitude",
            "dropoff_latitude", "dropoff_longitude", "duration_min"]
    return df.loc[ok, keep].reset_index(drop=True)


def load_trips(path=C.TAXI_SAMPLE):
    df = pd.read_csv(path, parse_dates=["pickup_datetime"])
    return df


def make_features(lat1, lon1, lat2, lon2, hour_float, weekday):
    """Feature table used both for training and for building the cost matrices."""
    lat1, lon1, lat2, lon2 = map(np.asarray, (lat1, lon1, lat2, lon2))
    hour_float = np.asarray(hour_float, dtype=float) * np.ones_like(lat1, dtype=float)
    weekday = np.asarray(weekday) * np.ones_like(lat1, dtype=int)
    d = haversine_km(lat1, lon1, lat2, lon2)
    # Manhattan street grid is rotated ~29 degrees: L1 distance on the grid
    theta = np.radians(29.0)
    dy = (lat2 - lat1) * 111.0
    dx = (lon2 - lon1) * 111.0 * np.cos(np.radians(40.76))
    gx = dx * np.cos(theta) - dy * np.sin(theta)
    gy = dx * np.sin(theta) + dy * np.cos(theta)
    X = pd.DataFrame({
        "lat1": lat1, "lon1": lon1, "lat2": lat2, "lon2": lon2,
        "dist_km": d,
        "grid_km": np.abs(gx) + np.abs(gy),
        "bearing": bearing_deg(lat1, lon1, lat2, lon2),
        "hour": hour_float,
        "hour_sin": np.sin(2 * np.pi * hour_float / 24),
        "hour_cos": np.cos(2 * np.pi * hour_float / 24),
        "weekday": weekday,
        "is_weekend": (weekday >= 5).astype(int),
    })
    return X


def build_xy(trips):
    t = trips.pickup_datetime
    hour = t.dt.hour + t.dt.minute / 60
    X = make_features(trips.pickup_latitude.values, trips.pickup_longitude.values,
                      trips.dropoff_latitude.values, trips.dropoff_longitude.values,
                      hour.values, t.dt.weekday.values)
    y = np.log(trips.duration_min.values)
    return X, y

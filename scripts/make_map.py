"""Rebuilds outputs/routes_map.html from outputs/instance.csv and outputs/results.json,
without rerunning the GA (takes a second).

    python scripts/make_map.py
"""
import json
import os
import sys
from types import SimpleNamespace

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import config as C  # noqa: E402
from src.visualise import folium_map  # noqa: E402


def minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


df = pd.read_csv(os.path.join(C.OUT_DIR, "instance.csv"))
inst = SimpleNamespace(lat=df.lat.values, lon=df.lon.values, demand=df.demand.values,
                       tw_open=df.window_open.map(minutes).values,
                       tw_close=df.window_close.map(minutes).values)
with open(os.path.join(C.OUT_DIR, "results.json")) as f:
    routes = json.load(f)["results"]["GA robust (ours)"]["routes"]
path = folium_map(inst, routes, os.path.join(C.OUT_DIR, "routes_map.html"))
print("saved", path)

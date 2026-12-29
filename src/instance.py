"""Module 3 - Delivery instance builder.

Input : real drop-off locations from the taxi data (where people actually go
        in Manhattan), depot location, fleet settings
Output: a VRPTW instance: node coordinates, demand, time windows,
        service times, vehicle count and capacity
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class Instance:
    lat: np.ndarray          # node 0 = depot, 1..n = customers
    lon: np.ndarray
    demand: np.ndarray       # parcel units (0 for depot)
    tw_open: np.ndarray      # minutes after midnight
    tw_close: np.ndarray
    service: np.ndarray      # minutes spent at the stop
    n_vehicles: int
    capacity: int
    shift_start: int = C.SHIFT_START
    shift_end: int = C.SHIFT_END

    @property
    def n_customers(self):
        return len(self.lat) - 1

    def to_frame(self):
        def hhmm(m): return f"{int(m // 60):02d}:{int(m % 60):02d}"
        return pd.DataFrame({
            "node": np.arange(len(self.lat)), "lat": self.lat, "lon": self.lon,
            "demand": self.demand, "window_open": [hhmm(x) for x in self.tw_open],
            "window_close": [hhmm(x) for x in self.tw_close], "service_min": self.service})


def build_instance(trips, n=C.N_CUSTOMERS, seed=7):
    rng = np.random.default_rng(seed)
    # customer locations: real weekday-daytime drop-off points (realistic density)
    t = trips.pickup_datetime
    pool = trips[(t.dt.weekday < 5) & t.dt.hour.between(9, 17)]
    idx = rng.choice(len(pool), size=n, replace=False)
    lat = np.r_[C.DEPOT[0], pool.dropoff_latitude.values[idx]]
    lon = np.r_[C.DEPOT[1], pool.dropoff_longitude.values[idx]]

    demand = np.r_[0, rng.integers(1, 9, size=n)]           # 1..8 units
    service = np.r_[0, rng.uniform(4, 10, size=n).round(1)]  # parking + hand-over

    # time windows: 30% any time in the shift, 70% a 2-hour slot booked by the customer
    tw_open = np.full(n + 1, C.SHIFT_START, dtype=float)
    tw_close = np.full(n + 1, C.SHIFT_END, dtype=float)
    slot = rng.random(n) < 0.7
    starts = rng.integers(9, 17, size=n) * 60                 # 09:00 .. 16:00
    tw_open[1:][slot] = starts[slot]
    tw_close[1:][slot] = starts[slot] + 120
    tw_close[1:][~slot] = C.SHIFT_END - 30
    return Instance(lat, lon, demand, tw_open, tw_close, service,
                    C.N_VEHICLES, C.VEHICLE_CAPACITY)

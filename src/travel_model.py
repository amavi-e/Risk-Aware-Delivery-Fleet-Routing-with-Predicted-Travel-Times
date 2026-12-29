"""Module 2 - Probabilistic travel-time predictor (machine learning).

Input : features of a trip (origin, destination, distance, time of day, weekday)
Output: quantiles q10, q50, q90 of travel time in minutes, i.e. a forecast
        *distribution*, not a single number. This is what lets the optimiser
        reason about risk.

Three LightGBM gradient-boosting models are trained with the quantile
(pinball) loss on log(travel time). A temporal split (train on earlier
days, test on later days) mimics forecasting the future.
"""
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .data_prep import build_xy

FEATURES = ["lat1", "lon1", "lat2", "lon2", "dist_km", "grid_km", "bearing",
            "hour", "hour_sin", "hour_cos", "weekday", "is_weekend"]


def pinball(y, q, a):
    d = y - q
    return np.mean(np.maximum(a * d, (a - 1) * d))


class QuantileTravelTimeModel:
    def __init__(self, quantiles=C.QUANTILES, params=None):
        self.quantiles = tuple(quantiles)
        self.params = params or C.LGB_PARAMS
        self.models = {}
        self.rho = None          # share of uncertainty that is city-wide (common shock)
        self.spread_scale = 1.0  # conformal widening factor for the q10-q90 band

    def fit(self, X, y):
        for a in self.quantiles:
            m = lgb.LGBMRegressor(objective="quantile", alpha=a, **self.params)
            m.fit(X[FEATURES], y)
            self.models[a] = m
        return self

    def predict_log(self, X):
        P = np.column_stack([self.models[a].predict(X[FEATURES]) for a in self.quantiles])
        P.sort(axis=1)          # guarantee non-crossing quantiles
        m = P[:, 1:2]
        P[:, [0]] = m - self.spread_scale * (m - P[:, [0]])
        P[:, [2]] = m + self.spread_scale * (P[:, [2]] - m)
        return P

    def conformal_calibrate(self, X, y, target=0.80):
        """Conformalised quantile regression (simplified): find the factor k
        that widens/narrows the q10-q90 band (in log space, around q50) so that
        it covers `target` of a held-out calibration set."""
        self.spread_scale = 1.0
        P = self.predict_log(X)
        m = P[:, 1]
        lo, hi = m - P[:, 0], P[:, 2] - m
        # k needed for each point to be covered
        need = np.where(y >= m, (y - m) / np.maximum(hi, 1e-9), (m - y) / np.maximum(lo, 1e-9))
        self.spread_scale = float(np.quantile(need, target))
        return self.spread_scale

    def predict_minutes(self, X):
        return np.exp(self.predict_log(X))

    def calibrate_common_shock(self, trips, X, y):
        """Estimate rho: how much of the forecast error is shared by all trips
        in the same day-hour (city-wide congestion, weather, events) versus
        trip-specific noise. Used by the scenario generator to make arc travel
        times correlated, as they are in reality."""
        r = y - self.predict_log(X)[:, 1]
        key = trips.pickup_datetime.dt.strftime("%Y-%m-%d %H").values
        g = pd.Series(r).groupby(key)
        n = g.size()
        means = g.mean()[n >= 200]
        total_var = np.var(r)
        within = np.mean([np.var(v) for k, v in g if len(v) >= 200])
        between = max(total_var - within, 0)
        self.rho = float(np.sqrt(between / total_var))
        return self.rho

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def train_and_evaluate(trips, cal_date=None, test_date=None):
    """Temporal split by calendar day: the last two days are the test set, the
    day before them is the calibration set, and all earlier days are training.
    (Default data, 3-10 March 2016: train 3-7, calibrate 8, test 9-10 March.)"""
    days = sorted(trips.pickup_datetime.dt.normalize().unique())
    if len(days) < 4:
        raise ValueError("need at least 4 days of trips for the temporal split")
    test_date = test_date or str(days[-2].date())
    cal_date = cal_date or str(days[-3].date())
    tr = trips[trips.pickup_datetime < cal_date].reset_index(drop=True)
    ca = trips[(trips.pickup_datetime >= cal_date)
               & (trips.pickup_datetime < test_date)].reset_index(drop=True)
    te = trips[trips.pickup_datetime >= test_date].reset_index(drop=True)
    Xtr, ytr = build_xy(tr)
    Xca, yca = build_xy(ca)
    Xte, yte = build_xy(te)

    model = QuantileTravelTimeModel().fit(Xtr, ytr)
    k = model.conformal_calibrate(Xca, yca)
    rho = model.calibrate_common_shock(ca, Xca, yca)

    P = model.predict_log(Xte)
    q10, q50, q90 = np.exp(P[:, 0]), np.exp(P[:, 1]), np.exp(P[:, 2])
    actual = np.exp(yte)

    # Baseline 1: distance / average speed (typical "IT system" estimate)
    v_avg = np.median(Xtr.dist_km / (np.exp(ytr) / 60))
    base1 = Xte.dist_km / v_avg * 60
    # Baseline 2: distance / average speed for that hour of day
    hr = Xtr.hour.astype(int)
    v_hr = (Xtr.dist_km / (np.exp(ytr) / 60)).groupby(hr).median()
    base2 = Xte.dist_km / Xte.hour.astype(int).map(v_hr).values * 60

    def mae(p): return float(np.mean(np.abs(actual - p)))
    def mape(p): return float(np.mean(np.abs(actual - p) / actual) * 100)

    metrics = {
        "train_days": f"{days[0].date()} to {days[-4].date()}",
        "calibration_day": cal_date, "test_days": f"{test_date} to {days[-1].date()}",
        "n_train": len(tr), "n_calibration": len(ca), "n_test": len(te),
        "conformal_scale_k": k,
        "MAE_min": {"constant speed": mae(base1), "speed by hour": mae(base2),
                    "LightGBM q50": mae(q50)},
        "MAPE_%": {"constant speed": mape(base1), "speed by hour": mape(base2),
                   "LightGBM q50": mape(q50)},
        "pinball_log": {a: pinball(yte, P[:, i], a) for i, a in enumerate(model.quantiles)},
        "coverage_q10_q90_%": float(np.mean((actual >= q10) & (actual <= q90)) * 100),
        "below_q10_%": float(np.mean(actual < q10) * 100),
        "above_q90_%": float(np.mean(actual > q90) * 100),
        "rho_common_shock": rho,
    }
    return model, metrics, (te, Xte, actual, q10, q50, q90)

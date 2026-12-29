"""Module 4 - Traffic scenario generator (simulating the future under uncertainty).

Input : the trained quantile travel-time model and the instance's nodes
Output: a tensor T[s, h, i, j] = travel time (minutes) from node i to node j
        when leaving during hour h, in sampled future scenario s.

For every arc and hour the model gives q10, q50, q90. A two-piece lognormal
distribution is fitted through them (skewed: delays are longer than gains).
Each scenario draws
    z = rho * g_s + sqrt(1 - rho^2) * e_{s,h,i,j},   g_s, e ~ N(0, 1)
where g_s is a city-wide shock shared by every arc on that day (a bad-traffic
day slows every van at once) and e is arc-specific noise. rho is estimated
from the data by the travel-time module.
"""
import numpy as np

from . import config as C
from .data_prep import make_features

Z90 = 1.2815515655446004   # standard normal 90% quantile


class TravelTimeOracle:
    """Holds the forecast quantile matrices for one instance."""

    def __init__(self, model, inst, first_hour=C.FIRST_HOUR, last_hour=C.LAST_HOUR,
                 weekday=C.WEEKDAY):
        self.first_hour, self.last_hour = first_hour, last_hour
        self.hours = np.arange(first_hour, last_hour)
        n = len(inst.lat)
        I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        I, J = I.ravel(), J.ravel()
        H = len(self.hours)
        logq = np.zeros((3, H, n, n))
        for k, h in enumerate(self.hours):
            X = make_features(inst.lat[I], inst.lon[I], inst.lat[J], inst.lon[J],
                              h + 0.5, weekday)
            P = model.predict_log(X)
            for q in range(3):
                logq[q, k] = P[:, q].reshape(n, n)
        eye = np.eye(n, dtype=bool)
        self.logq = logq
        self.mu = logq[1]
        self.sig_lo = (logq[1] - logq[0]) / Z90
        self.sig_hi = (logq[2] - logq[1]) / Z90
        self.q50 = np.exp(logq[1])
        self.q50[:, eye] = 0.0
        self.eye = eye
        self.rho = model.rho if model.rho is not None else 0.0

    def median_tensor(self):
        """Single deterministic 'scenario' = point forecast (q50)."""
        return self.q50[None].astype(np.float32)

    def sample(self, n_scenarios, seed=0):
        rng = np.random.default_rng(seed)
        H, n, _ = self.mu.shape
        g = rng.standard_normal((n_scenarios, 1, 1, 1))
        e = rng.standard_normal((n_scenarios, H, n, n))
        z = self.rho * g + np.sqrt(1 - self.rho ** 2) * e
        sig = np.where(z < 0, self.sig_lo[None], self.sig_hi[None])
        T = np.exp(self.mu[None] + sig * z)
        T[:, :, self.eye] = 0.0
        return T.astype(np.float32)

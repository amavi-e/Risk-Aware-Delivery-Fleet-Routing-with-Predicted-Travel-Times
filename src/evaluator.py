"""Module 5 - Route simulator and fitness function.

Input : a chromosome (giant tour with route separators), the instance and a
        scenario tensor T[s, h, i, j]
Output: cost of the plan in every scenario, the robust fitness
        f = (1 - lambda) * E[cost] + lambda * CVaR_alpha[cost],
        and service KPIs (late stops, overtime, capacity use).

Simulation is time-dependent: the travel time of an arc depends on the hour
in which the van leaves, so the same route costs more in the rush hour. All
scenarios and all vans are simulated at once with NumPy (vectorised), which is
what makes evaluating thousands of chromosomes feasible.
"""
import numpy as np

from . import config as C


def decode(chrom, n):
    """Genes 0..n-1 are customers (node = gene + 1); genes >= n are separators."""
    routes, cur = [], []
    for g in chrom:
        if g >= n:
            routes.append(cur)
            cur = []
        else:
            cur.append(g + 1)
    routes.append(cur)
    return routes


def encode(routes, n, k):
    chrom, sep = [], n
    for r_i, r in enumerate(routes):
        chrom += [c - 1 for c in r]
        if r_i < k - 1:
            chrom.append(sep)
            sep += 1
    for s in range(sep, n + k - 1):
        chrom.append(s)
    return chrom


class Evaluator:
    def __init__(self, inst, T, oracle, risk_weight=C.RISK_WEIGHT, alpha=C.CVAR_ALPHA):
        self.inst = inst
        self.T = T                          # (S, H, N, N)
        self.S = T.shape[0]
        self.first_hour = oracle.first_hour
        self.H = T.shape[1]
        self.q50 = oracle.q50               # for planning departure times
        self.risk_weight = risk_weight
        self.alpha = alpha
        self.n = inst.n_customers
        self.k = inst.n_vehicles
        self.n_evals = 0

    def _hour_idx(self, t):
        return np.clip((t // 60).astype(int) - self.first_hour, 0, self.H - 1)

    def simulate(self, routes):
        """Returns dict of per-scenario arrays (shape (S,)) and per-stop lateness."""
        inst, S = self.inst, self.S
        routes = [r for r in routes if len(r) > 0]
        K = len(routes)
        out = dict(cost=np.zeros(S), travel=np.zeros(S), duration=np.zeros(S),
                   late_min=np.zeros(S), late_stops=np.zeros(S), overtime=np.zeros(S),
                   overload=0.0, vans=K)
        if K == 0:
            return out
        L = max(len(r) for r in routes)
        # padded node matrix: depot, stops..., depot, depot...
        R = np.zeros((K, L + 2), dtype=int)
        lens = np.array([len(r) for r in routes])
        for k, r in enumerate(routes):
            R[k, 1:1 + len(r)] = r
        load = np.array([inst.demand[r].sum() for r in routes])
        out["overload"] = float(np.maximum(load - inst.capacity, 0).sum())

        # planned departure: leave at shift start, or later so as to arrive at
        # the first stop when its window opens (planned with median forecast)
        first = R[:, 1]
        h0 = self._hour_idx(np.maximum(inst.tw_open[first] - 30, inst.shift_start))
        plan_tt = self.q50[h0, 0, first]
        depart = np.maximum(inst.shift_start, inst.tw_open[first] - plan_tt)

        t = np.broadcast_to(depart, (S, K)).astype(float).copy()
        s_idx = np.arange(S)[:, None]
        travel = np.zeros((S, K))
        late = np.zeros((S, K))
        nlate = np.zeros((S, K))
        for j in range(1, L + 2):
            prev, cur = R[:, j - 1], R[:, j]
            active = j <= lens + 1                       # still on the road
            h = self._hour_idx(t)
            tt = self.T[s_idx, h, prev[None, :], cur[None, :]] * active
            t = t + tt
            travel += tt
            is_cust = active & (j <= lens)
            o, c = inst.tw_open[cur], inst.tw_close[cur]
            t = np.where(is_cust, np.maximum(t, o), t)      # wait if early
            lt = np.where(is_cust, np.maximum(t - c, 0), 0)
            late += lt
            nlate += lt > 0.5
            t = t + np.where(is_cust, inst.service[cur], 0)
        duration = t - depart                                 # van-minutes paid
        overtime = np.maximum(t - inst.shift_end, 0)

        cost = (C.COST_PER_MIN * duration.sum(1) + C.COST_PER_VAN * K
                + C.LATE_PER_MIN * late.sum(1) + C.OVERTIME_PER_MIN * overtime.sum(1)
                + C.CAPACITY_PENALTY * out["overload"])
        out.update(cost=cost, travel=travel.sum(1), duration=duration.sum(1),
                   late_min=late.sum(1), late_stops=nlate.sum(1),
                   overtime=overtime.sum(1), load=load, depart=depart)
        return out

    def risk_measure(self, cost):
        var = np.quantile(cost, self.alpha)
        cvar = cost[cost >= var].mean()
        return (1 - self.risk_weight) * cost.mean() + self.risk_weight * cvar

    def fitness(self, chrom):
        self.n_evals += 1
        sim = self.simulate(decode(chrom, self.n))
        return (float(self.risk_measure(sim["cost"])),)

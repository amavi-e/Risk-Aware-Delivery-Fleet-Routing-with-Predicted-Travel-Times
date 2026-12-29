"""Comparison methods used to show what the GA adds.

1. Time-oriented nearest neighbour - a typical rule-based 'IT system'
   dispatcher: each van repeatedly drives to the closest reachable customer
   (median travel time plus a penalty for windows that open late or are about
   to close) until its capacity is used.
2. Random search with the same number of fitness evaluations as the GA.
"""
import numpy as np

from .evaluator import encode


def nearest_neighbour(inst, oracle, w_wait=0.5, w_urgency=0.2, noise=0.0, rng=None):
    n, k = inst.n_customers, inst.n_vehicles
    unvisited = set(range(1, n + 1))
    routes = []
    # a balanced share per van, so later vans are not left with all urgent stops
    for v in range(k):
        r, load, t, cur = [], 0, float(inst.shift_start), 0
        share = int(np.ceil(len(unvisited) / (k - v))) if v < k - 1 else len(unvisited)
        while unvisited and len(r) < share:
            h = int(np.clip(t // 60 - oracle.first_hour, 0, len(oracle.hours) - 1))
            best, best_score = None, np.inf
            for c in unvisited:
                if load + inst.demand[c] > inst.capacity:
                    continue
                arr = t + oracle.q50[h, cur, c]
                wait = max(inst.tw_open[c] - arr, 0)
                slack = inst.tw_close[c] - arr
                score = oracle.q50[h, cur, c] + w_wait * wait + w_urgency * max(slack, 0) \
                    + (1000 if slack < 0 else 0)
                if noise:
                    score *= 1 + noise * rng.random()
                if score < best_score:
                    best, best_score = c, score
            if best is None:
                break
            arr = max(t + oracle.q50[h, cur, best], inst.tw_open[best])
            t = arr + inst.service[best]
            load += inst.demand[best]
            r.append(best)
            unvisited.remove(best)
            cur = best
        routes.append(r)
    for c in list(unvisited):                    # leftovers (should be rare)
        routes[int(np.argmin([inst.demand[x].sum() for x in routes]))].append(c)
    return routes, encode(routes, n, k)


def random_search(evaluator, n_evals, seed=0):
    rng = np.random.default_rng(seed)
    size = evaluator.n + evaluator.k - 1
    best, best_f, hist = None, np.inf, []
    for e in range(n_evals):
        ch = list(rng.permutation(size))
        f = evaluator.fitness(ch)[0]
        if f < best_f:
            best, best_f = ch, f
        hist.append(best_f)
    return best, best_f, hist


def heuristic_population(inst, oracle, size, seed=0):
    """Hybrid initialisation: the deterministic nearest-neighbour plan plus
    randomised variants (random weights and noisy scores) for diversity."""
    rng = np.random.default_rng(seed)
    out = [nearest_neighbour(inst, oracle)[1]]
    while len(out) < size:
        _, ch = nearest_neighbour(inst, oracle, w_wait=rng.uniform(0, 1),
                                  w_urgency=rng.uniform(0, 0.5), noise=0.5, rng=rng)
        out.append(ch)
    return out

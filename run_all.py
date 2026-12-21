"""End-to-end pipeline: data -> ML forecast -> scenarios -> GA -> evaluation -> outputs.

    python scripts/download_data.py   # step 1: get and clean the data (once)
    python run_all.py                 # step 2: full experiment (about 10-20 min)

Everything the report shows is produced by this script into ./outputs.
"""
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.baselines import heuristic_population, nearest_neighbour, random_search
from src.data_prep import load_trips
from src.evaluator import Evaluator, decode
from src.ga import run_ga
from src.instance import build_instance
from src.scenarios import TravelTimeOracle
from src.travel_model import train_and_evaluate
from src import visualise as V
from scripts import draw_diagrams

G = {}   # shared state for worker processes


def _init_worker(state):
    G.update(state)


def _job(args):
    kind, seed, params = args
    init = [] if kind.startswith("pure") else G["seeds_init"]
    ev = Evaluator(G["inst"], G["T_det"] if kind.endswith("det") else G["T_train"], G["oracle"],
                   risk_weight=params.pop("risk_weight", C.RISK_WEIGHT))
    if kind == "rs":
        best, f, hist = random_search(ev, params["budget"], seed=seed)
        return kind, seed, best, f, hist[:: max(1, len(hist) // 400)]
    best, f, hist = run_ga(ev, params, seed=seed, seeds_init=init)
    return kind, seed, best, f, hist


def summarise(sim):
    c = sim["cost"]
    var = np.quantile(c, C.CVAR_ALPHA)
    return dict(mean_cost=float(c.mean()), std_cost=float(c.std()),
                cvar90=float(c[c >= var].mean()), p95=float(np.quantile(c, .95)),
                late_stops=float(sim["late_stops"].mean()),
                late_min=float(sim["late_min"].mean()),
                p_all_on_time=float(np.mean(sim["late_stops"] == 0) * 100),
                overtime_min=float(sim["overtime"].mean()),
                van_hours=float(sim["duration"].mean() / 60),
                overload=float(sim["overload"]))


def main():
    t0 = time.time()
    os.makedirs(C.FIG_DIR, exist_ok=True)
    gens = C.GA_PARAMS["generations"]
    seeds = [0, 1, 2, 3, 4]
    n_proc = min(4, os.cpu_count() or 1)

    print("[1] Data: loading cleaned NYC taxi trips ...")
    if not os.path.exists(C.TAXI_SAMPLE):
        raise SystemExit("No data yet. Run  python scripts/download_data.py  first.")
    trips = load_trips()
    print(f"    {len(trips):,} trips {trips.pickup_datetime.min()} .. {trips.pickup_datetime.max()}")

    print("[2] ML: training quantile LightGBM travel-time model ...")
    model, ml_metrics, (te, Xte, actual, q10, q50, q90) = train_and_evaluate(trips)
    model.save(os.path.join(C.OUT_DIR, "travel_time_model.pkl"))
    print(json.dumps(ml_metrics, indent=2, default=float))

    print("[3] Instance: building 50-customer, 5-van VRPTW in Manhattan ...")
    inst = build_instance(trips)
    inst.to_frame().to_csv(os.path.join(C.OUT_DIR, "instance.csv"), index=False)
    V.plot_ml(actual, q10, q50, q90, model, inst, ml_metrics["test_days"])

    print("[4] Scenarios: forecasting the time-dependent cost matrices ...")
    oracle = TravelTimeOracle(model, inst)
    G.update(inst=inst, oracle=oracle,
             T_train=oracle.sample(C.N_TRAIN_SCENARIOS, seed=1),
             T_det=oracle.median_tensor())
    T_test = oracle.sample(C.N_TEST_SCENARIOS, seed=12345)    # unseen futures
    ev_test = Evaluator(inst, T_test, oracle)

    nn_routes, nn_chrom = nearest_neighbour(inst, oracle)
    # hybrid initialisation: 10% of the population from randomised heuristics
    G["seeds_init"] = heuristic_population(inst, oracle, C.GA_PARAMS["pop_size"] // 10)

    print(f"[5] GA: {len(seeds)} seeds x (robust, point-forecast) + random search, {n_proc} processes ...")
    budget = C.GA_PARAMS["pop_size"] + gens * (C.GA_PARAMS["pop_size"] - C.GA_PARAMS["elite"])
    jobs = [("rob", s, dict(generations=gens)) for s in seeds] + \
           [("det", s, dict(generations=gens)) for s in seeds] + \
           [("rs", s, dict(budget=int(budget))) for s in seeds[:3]]
    # ablation: purely random initial population
    jobs += [("pure_rob", s, dict(generations=gens)) for s in seeds[:3]]
    # risk attitude sensitivity (lambda), 3 seeds each
    jobs += [(f"lam{l}", s, dict(generations=gens, risk_weight=l))
             for l in (0.0, 1.0) for s in seeds[:3]]
    # parameter tuning at an equal budget of ~60k evaluations, 3 seeds each
    for pop, mut in ((50, 0.2), (50, 0.6), (150, 0.2), (150, 0.6), (300, 0.4)):
        g = int(60_000 / (pop - 4))
        jobs += [(f"tune_p{pop}_m{mut}", s, dict(pop_size=pop, mut_prob=mut, generations=g))
                 for s in seeds[:3]]
    # works on Windows, macOS and Linux (state is passed to each worker once)
    with mp.Pool(n_proc, initializer=_init_worker, initargs=(dict(G),)) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            res.append(r)
            print(f"    finished {i}/{len(jobs)} runs  ({time.time() - t0:.0f}s)", flush=True)
    print(f"    done in {time.time() - t0:.0f}s")

    by = {}
    for kind, seed, best, f, hist in res:
        by.setdefault(kind, []).append(dict(seed=seed, best=best, fit=f, hist=hist))

    print("[6] Out-of-sample evaluation on", C.N_TEST_SCENARIOS, "unseen scenarios ...")
    table = {}
    sims = {}

    def add(name, routes, fit_in=None):
        s = ev_test.simulate(routes)
        sims[name] = s
        d = summarise(s)
        d["in_sample_fitness"] = fit_in
        d["oos_fitness"] = float(ev_test.risk_measure(s["cost"]))
        d["routes"] = [list(map(int, r)) for r in routes]
        table[name] = d

    add("Nearest neighbour", nn_routes)
    for kind, label in (("rs", "Random search"), ("det", "GA point forecast"),
                        ("rob", "GA robust (ours)")):
        runs = by[kind]
        oos = []
        for r in runs:
            s = ev_test.simulate(decode(r["best"], inst.n_customers))
            oos.append(summarise(s))
        best = min(runs, key=lambda r: r["fit"])
        add(label, decode(best["best"], inst.n_customers), best["fit"])
        table[label]["across_seeds"] = {
            k: [float(np.mean([o[k] for o in oos])), float(np.std([o[k] for o in oos]))]
            for k in ("mean_cost", "cvar90", "late_stops", "p_all_on_time")}
        table[label]["in_sample_fit_seeds"] = [float(r["fit"]) for r in runs]

    extra = {}
    for kind, runs in by.items():
        if kind.startswith(("lam", "tune", "pure")):
            oos = [summarise(ev_test.simulate(decode(r["best"], inst.n_customers))) for r in runs]
            extra[kind] = dict(fit_mean=float(np.mean([r["fit"] for r in runs])),
                               fit_std=float(np.std([r["fit"] for r in runs])),
                               oos_mean_cost=float(np.mean([o["mean_cost"] for o in oos])),
                               oos_cvar90=float(np.mean([o["cvar90"] for o in oos])),
                               oos_late=float(np.mean([o["late_stops"] for o in oos])))
    rob = by["rob"]
    oos = [summarise(ev_test.simulate(decode(r["best"], inst.n_customers))) for r in rob]
    extra["lam0.5"] = dict(fit_mean=float(np.mean([r["fit"] for r in rob])),
                           oos_mean_cost=float(np.mean([o["mean_cost"] for o in oos])),
                           oos_cvar90=float(np.mean([o["cvar90"] for o in oos])),
                           oos_late=float(np.mean([o["late_stops"] for o in oos])))

    print("[7] Outputs: figures, diagrams, route sheet, map ...")
    draw_diagrams.holistic(); draw_diagrams.modular(); draw_diagrams.chromosome()
    best_rob = table["GA robust (ours)"]["routes"]
    V.plot_convergence([r["hist"] for r in by["rob"]], [r["hist"] for r in by["det"]],
                       [r["hist"] for r in by["rs"]], budget,
                       nn_fit=table["Nearest neighbour"]["oos_fitness"])
    V.plot_routes(inst, best_rob, "GA robust plan", "fig_routes_ga.png")
    V.plot_routes(inst, nn_routes, "Nearest-neighbour plan", "fig_routes_nn.png")
    V.plot_routes_compare(inst, best_rob, nn_routes, ("(a) GA robust plan", "(b) Nearest-neighbour plan"))
    V.plot_out_of_sample({k: sims[k] for k in ("Nearest neighbour", "GA point forecast",
                                                "GA robust (ours)")})
    V.plot_schedule(inst, best_rob, ev_test)
    V.route_sheet(inst, best_rob, ev_test).to_csv(os.path.join(C.OUT_DIR, "route_sheet.csv"), index=False)
    V.folium_map(inst, best_rob, os.path.join(C.OUT_DIR, "routes_map.html"))

    summary = dict(ml=ml_metrics, results=table, experiments=extra, budget=budget,
                   generations=gens, seeds=seeds, runtime_s=time.time() - t0)
    with open(os.path.join(C.OUT_DIR, "results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    cols = ["mean_cost", "cvar90", "std_cost", "late_stops", "p_all_on_time", "van_hours"]
    print(pd.DataFrame({k: {c: v[c] for c in cols} for k, v in table.items()}).T.round(1))
    print(f"Total runtime {time.time() - t0:.0f}s. Outputs in {C.OUT_DIR}")


if __name__ == "__main__":
    main()

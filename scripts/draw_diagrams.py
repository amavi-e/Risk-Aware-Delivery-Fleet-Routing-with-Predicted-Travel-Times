"""Draws the holistic view (Fig. 1) and the modular diagram (Fig. 2) of the report."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "outputs", "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, GREEN, ORANGE, GREY, PURPLE = "#dbe9f6", "#dff0d8", "#fde7cf", "#eeeeee", "#e8def3"
EDGE = {BLUE: "#2c6fbb", GREEN: "#3c8d40", ORANGE: "#d9822b", GREY: "#777777", PURPLE: "#7b52ab"}


def box(ax, x, y, w, h, color, title=None, text=None, fs=7.2, tfs=8.5, lw=1.2, ha="left"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=EDGE.get(color, "#555"), lw=lw))
    if title:
        ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=tfs,
                fontweight="bold", color=EDGE.get(color, "#222"))
    if text:
        tx = x + 0.1 if ha == "left" else x + w / 2
        nl = title.count("\n") if title else 0
        ax.text(tx, y + h - ((0.5 + 0.42 * nl) if title else 0.12), text, ha=ha, va="top", fontsize=fs,
                linespacing=1.35)


def arrow(ax, p, q, label=None, color="#333", rad=0.0, fs=6.8, lpos=0.5, off=(0, 0.12), ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.3,
                                 color=color, connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if label:
        mx = p[0] + (q[0] - p[0]) * lpos + off[0]
        my = p[1] + (q[1] - p[1]) * lpos + off[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs, color=color,
                bbox=dict(fc="white", ec="none", pad=0.6))


def holistic():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 20); ax.set_ylim(-0.3, 9.2); ax.axis("off")
    # environment
    box(ax, 0.2, 1.6, 3.8, 6.6, GREY, "Real world (uncertain)",
        "• 50 customer orders:\n   address, parcels,\n   2-hour delivery slot\n\n"
        "• City traffic: varies by\n   hour, day, incidents\n   (not known in advance)\n\n"
        "• Fleet: 5 vans,\n   50 units each,\n   08:00-18:00 shift\n\n• Historical GPS trips")
    # AI solution container
    ax.add_patch(FancyBboxPatch((4.7, 1.0), 10.4, 7.8, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="white", ec="#444", lw=1.5, ls="--"))
    ax.text(9.9, 8.55, "AI solution: predict  →  simulate  →  optimise", ha="center",
            fontsize=10, fontweight="bold")
    box(ax, 5.1, 4.6, 3.0, 3.4, BLUE, "1. PREDICT\n(Machine learning)",
        "Quantile LightGBM\nlearns how long each\nstreet trip takes at each\nhour, as a range:\nq10 / q50 / q90", ha="center")
    box(ax, 8.6, 4.6, 3.0, 3.4, PURPLE, "2. SIMULATE\n(Monte Carlo)",
        "Samples many possible\nfuture traffic days\n(correlated, skewed)\n→ time-dependent\ntravel-time scenarios", ha="center")
    box(ax, 12.1, 4.6, 2.7, 3.4, GREEN, "3. OPTIMISE\n(Genetic algorithm)",
        "Evolves route plans;\nscores each plan on\nALL scenarios\n(expected cost +\ntail risk, CVaR)", ha="center", tfs=7.8)
    arrow(ax, (8.1, 6.3), (8.6, 6.3)); arrow(ax, (11.6, 6.3), (12.1, 6.3))
    box(ax, 5.1, 1.3, 9.7, 2.7, ORANGE, "Shared simulation model of a delivery day",
        "Vans leave depot → drive (time depends on departure hour & scenario)\n"
        "→ wait if early → serve customer → next stop → return to depot.\n"
        "Measured per scenario: van-hours, late minutes, late stops, overtime.\n"
        "This 'digital twin' is the GA's fitness function, and it is reused to\n"
        "validate the final plan on 500 unseen futures.",
        fs=7.2)
    arrow(ax, (13.45, 4.6), (13.45, 4.0), color=EDGE[GREEN]); arrow(ax, (10.1, 4.6), (10.1, 4.0), color=EDGE[PURPLE])
    # outputs
    box(ax, 15.8, 1.6, 4.0, 6.6, GREEN, "Decisions & insight",
        "• Which van serves which\n   customer, in what order\n\n• Departure times and\n   ETA per stop\n\n"
        "• Risk per stop:\n   P(late) and ETA band\n\n• KPIs: cost, CVaR,\n   on-time %, van-hours")
    arrow(ax, (4.0, 5.6), (5.1, 6.0), "trip history")
    arrow(ax, (4.0, 2.2), (5.1, 2.2), "orders, fleet", off=(-0.3, -0.35))
    arrow(ax, (15.1, 5.0), (15.8, 5.0))
    # feedback
    ax.plot([17.8, 17.8, 2.1], [1.6, 0.45, 0.45], color="#555", lw=1.3, ls="--")
    arrow(ax, (2.1, 0.45), (2.1, 1.6), color="#555", ls="--")
    ax.text(10, 0.05, "Feedback: routes are driven, new GPS trip times are logged and the model is retrained (adaptive system)",
            ha="center", fontsize=7.5, style="italic", color="#444")
    fig.savefig(os.path.join(FIG, "fig_holistic.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def modular():
    fig, ax = plt.subplots(figsize=(11, 8.6))
    ax.set_xlim(0, 22); ax.set_ylim(0, 17.2); ax.axis("off")
    W, H = 6.6, 4.9
    X = [0.2, 7.7, 15.2]
    Y = [11.9, 6.2, 0.4]

    def mod(c, r, color, title, ins, does, outs, h=H):
        txt = "IN:\n" + ins + "\nPROCESS:\n" + does + "\nOUT:\n" + outs
        box(ax, X[c], Y[r] + (H - h), W, h, color, title, txt, fs=6.6, tfs=8)

    mod(0, 0, BLUE, "M1  Data ingestion & features",
        "  NYC TLC yellow-taxi trips (Kaggle), 3-10 Mar 2016\n  (pickup/drop-off time + GPS coordinates)",
        "  Manhattan box; 1-120 min; 1-60 km/h; >0.2 km\n  split by day: train 3-7 | calibrate 8 | test 9-10",
        "  X = [lat/lon O-D, haversine km, grid km,\n        bearing, hour, sin/cos hour, weekday]\n  y = log(travel minutes)   (300 k sample)")
    mod(1, 0, BLUE, "M2  Probabilistic travel-time ML",
        "  X, y from M1",
        "  3 LightGBM models, pinball loss α=0.1/0.5/0.9\n  conformal widening k (80% band, calibration day)\n  common-shock share ρ from day-hour residuals",
        "  f(i, j, hour) → q10, q50, q90 minutes\n  accuracy report (MAE, coverage); ρ, k\n  saved model: travel_time_model.pkl")
    mod(2, 0, ORANGE, "M3  Delivery instance builder",
        "  orders: location, parcels d_i, slot [e_i, l_i],\n  service s_i; depot; K=5 vans, Q=50",
        "  50 customers from real drop-off points;\n  70% 2-h slots 09-18h, 30% all-day",
        "  VRPTW instance (51 nodes): lat, lon,\n  d_i, e_i, l_i, s_i, K, Q, shift 08-18h")
    mod(1, 1, PURPLE, "M4  Scenario generator (Monte Carlo)",
        "  q10/q50/q90 for 51×51 arcs × 16 hours (M2),\n  node coordinates (M3), ρ, number S",
        "  two-piece lognormal per arc-hour:\n  z = ρ·g_s + √(1-ρ²)·ε,  T = exp(μ + σ±·z)",
        "  T_train[30,16,51,51]  (optimisation)\n  T_test[500,16,51,51]  (unseen validation)\n  T_q50[1,16,51,51]   (point-forecast twin)")
    mod(2, 1, ORANGE, "M5  Simulator & fitness function",
        "  chromosome (M6), instance (M3), T (M4)",
        "  decode → routes; time-dependent drive, wait,\n  serve; vectorised over vans × scenarios\n  cost_s = 0.4·van-min + 40·vans + 1·late-min\n            + 2·overtime + 1000·overload",
        "  f = 0.5·E[cost] + 0.5·CVaR90[cost]\n  KPIs: late stops, van-hours, overtime")
    mod(2, 2, GREEN, "M6  Genetic algorithm (DEAP)",
        "  fitness f (M5); pop 150, 700 gens,\n  pc 0.9, pm 0.4, tournament 3, elite 4",
        "  init: 90% random + 10% heuristic\n  OX crossover; swap / inversion / relocate\n  mutation; elitist generational replacement",
        "  best chromosome = delivery plan\n  convergence log (best, median, diversity)")
    mod(0, 2, GREEN, "M7  Validation & decision support",
        "  best plan (M6), T_test (M4), baselines\n  (nearest neighbour, random search, GA-q50)",
        "  re-simulate on 500 unseen futures;\n  compare mean, CVaR, on-time %",
        "  route sheet with ETA & P(late) per stop,\n  route map (HTML), figures, results.json")

    # arrows (between box edges)
    arrow(ax, (X[0] + W, Y[0] + 2.6), (X[1], Y[0] + 2.6), "X, y")
    arrow(ax, (X[1] + W / 2, Y[0]), (X[1] + W / 2, Y[1] + H), "q10/q50/q90 model, ρ", off=(0, 0))
    arrow(ax, (X[2] + 1.3, Y[0]), (X[1] + W - 0.3, Y[1] + H), "node coords", lpos=0.45, off=(0.3, 0))
    arrow(ax, (X[2] + W / 2 + 1.2, Y[0]), (X[2] + W / 2 + 1.2, Y[1] + H), "d, e, l, s, K, Q", off=(0.2, 0))
    arrow(ax, (X[1] + W, Y[1] + 2.6), (X[2], Y[1] + 2.6), "T_train", off=(0, 0.2))
    arrow(ax, (X[2] + W / 2 - 1.0, Y[1]), (X[2] + W / 2 - 1.0, Y[2] + H), "fitness f", color=EDGE[ORANGE], off=(-0.9, 0))
    arrow(ax, (X[2] + W / 2 + 1.0, Y[2] + H), (X[2] + W / 2 + 1.0, Y[1]), "chromosome", color=EDGE[GREEN], off=(1.0, 0))
    arrow(ax, (X[2], Y[2] + 2.4), (X[0] + W, Y[2] + 2.4), "best plan + convergence log")
    arrow(ax, (X[1] + 1.2, Y[1]), (X[0] + W - 0.5, Y[2] + H), "T_test (500 unseen)", off=(0, 0))
    # feedback loop
    ax.add_patch(FancyArrowPatch((X[0] + 1.0, Y[2] + H), (X[0] + 1.0, Y[0]), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.3, color="#777", linestyle="--"))
    ax.text(X[0] + 1.2, Y[1] + 2.5, "feedback: actual trip\ntimes from executed\nroutes → retrain M2",
            fontsize=6.8, color="#555", style="italic", va="center")
    # legend
    for i, (c, lab) in enumerate(((BLUE, "Machine learning"), (PURPLE, "Uncertainty simulation"),
                                  (ORANGE, "Problem model / fitness"), (GREEN, "Evolutionary optimisation & output"))):
        ax.add_patch(FancyBboxPatch((0.3 + i * 5.4, 17.0 - 0.05), 0.5, 0.3, boxstyle="round,pad=0.02",
                                    fc=c, ec=EDGE[c]))
        ax.text(0.95 + i * 5.4, 17.1, lab, fontsize=7.5, va="center")
    fig.savefig(os.path.join(FIG, "fig_modular.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def chromosome():
    fig, ax = plt.subplots(figsize=(8, 1.9))
    ax.set_xlim(0, 16); ax.set_ylim(0, 3.2); ax.axis("off")
    genes = ["7", "2", "|", "9", "4", "1", "|", "3", "8", "|", "5", "6"]
    cols = ["#1f77b4"] * 2 + [None] + ["#d62728"] * 3 + [None] + ["#2ca02c"] * 2 + [None] + ["#9467bd"] * 2
    for i, (g, c) in enumerate(zip(genes, cols)):
        x = 1 + i * 1.1
        fc = "#ffffff" if c is None else c + "33"
        ax.add_patch(FancyBboxPatch((x, 1.7), 0.9, 0.9, boxstyle="square,pad=0", fc=fc if c else "#444", ec="#333"))
        ax.text(x + 0.45, 2.15, "S" if g == "|" else g, ha="center", va="center", fontsize=9,
                color="white" if g == "|" else "black", fontweight="bold")
    ax.text(0.1, 2.15, "Genes", va="center", fontsize=8)
    ax.text(1, 1.15, "Decoded:  Van 1: depot→7→2→depot   Van 2: depot→9→4→1→depot   "
                     "Van 3: depot→3→8→depot   Van 4: depot→5→6→depot", fontsize=7.5)
    ax.text(1, 0.45, "Real chromosome: permutation of 50 customer genes + 4 separator genes (S) = 54 genes",
            fontsize=7.5, style="italic")
    fig.savefig(os.path.join(FIG, "fig_chromosome.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    holistic(); modular(); chromosome()
    print("diagrams saved to", FIG)

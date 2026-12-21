"""Module 7 - Decision support output: charts, maps and route sheets."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, name):
    os.makedirs(C.FIG_DIR, exist_ok=True)
    path = os.path.join(C.FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_ml(actual, q10, q50, q90, model, inst, test_label="test days"):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    lim = 40
    ax[0].hexbin(actual, q50, gridsize=60, extent=(0, lim, 0, lim), bins="log", cmap="Blues")
    ax[0].plot([0, lim], [0, lim], "k--", lw=0.8)
    ax[0].set(xlabel="Actual travel time (min)", ylabel="Predicted median q50 (min)",
              title=f"(a) Unseen test days ({test_label})")
    # hourly profile for one realistic arc: depot -> Upper East Side
    from .data_prep import make_features
    hrs = np.arange(0, 24, 0.25)
    X = make_features(np.full_like(hrs, inst.lat[0]), np.full_like(hrs, inst.lon[0]),
                      np.full_like(hrs, 40.7736), np.full_like(hrs, -73.9566), hrs, C.WEEKDAY)
    P = np.exp(model.predict_log(X))
    ax[1].fill_between(hrs, P[:, 0], P[:, 2], alpha=0.3, color=COLORS[0], label="q10-q90 band")
    ax[1].plot(hrs, P[:, 1], color=COLORS[0], label="median q50")
    ax[1].set(xlabel="Departure hour", ylabel="Travel time (min)", xlim=(0, 24),
              title="(b) Depot -> Upper East Side, Tuesday")
    ax[1].set_xticks(range(0, 25, 3))
    ax[1].legend(frameon=False)
    return _save(fig, "fig_ml_travel_time.png")


def plot_convergence(hist_rob, hist_det, hist_rs, budget, nn_fit=None):
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for hs, lab, col in ((hist_rob, "GA, robust fitness (30 scenarios)", COLORS[0]),
                         (hist_det, "GA, point-forecast fitness (q50)", COLORS[2])):
        ev = np.array([h["evals"] for h in hs[0]])
        B = np.array([[h["best"] for h in run] for run in hs])
        ax.plot(ev, B.mean(0), color=col, label=lab)
        ax.fill_between(ev, B.min(0), B.max(0), color=col, alpha=0.2)
    if nn_fit is not None:
        ax.axhline(nn_fit, color="k", ls="--", lw=0.9, label="Nearest-neighbour heuristic")
    rs_final = np.mean([h[-1] for h in hist_rs])
    ax.set(xlabel="Fitness evaluations", ylabel="Best fitness so far (GBP)", ylim=(550, 1000),
           title="GA convergence (mean and min-max of 5 seeds)", xlim=(0, budget))
    ax.plot([], [], " ", label=f"Random search, same budget:\nGBP {rs_final:,.0f} (off scale)")
    ax.legend(frameon=False, fontsize=7, loc="center right")
    return _save(fig, "fig_convergence.png")


def plot_routes(inst, routes, title, name):
    fig, ax = plt.subplots(figsize=(4.2, 5.6))
    for k, r in enumerate([r for r in routes if r]):
        path = [0] + list(r) + [0]
        ax.plot(inst.lon[path], inst.lat[path], "-", color=COLORS[k], lw=1.3,
                label=f"Van {k + 1} ({len(r)} stops)")
        ax.scatter(inst.lon[r], inst.lat[r], s=18, color=COLORS[k], zorder=3)
    ax.scatter(inst.lon[0], inst.lat[0], marker="s", s=80, color="k", zorder=4, label="Depot")
    ax.set(xlabel="Longitude", ylabel="Latitude", title=title)
    ax.set_aspect(1 / np.cos(np.radians(40.76)))
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    return _save(fig, name)


def plot_routes_compare(inst, routes_a, routes_b, titles, name="fig_routes_compare.png"):
    fig, axes = plt.subplots(1, 2, figsize=(8, 5.4), sharey=True)
    for ax, routes, title in zip(axes, (routes_a, routes_b), titles):
        for k, r in enumerate([r for r in routes if r]):
            path = [0] + list(r) + [0]
            ax.plot(inst.lon[path], inst.lat[path], "-", color=COLORS[k], lw=1.3,
                    label=f"Van {k + 1} ({len(r)} stops)")
            ax.scatter(inst.lon[r], inst.lat[r], s=16, color=COLORS[k], zorder=3)
        ax.scatter(inst.lon[0], inst.lat[0], marker="s", s=70, color="k", zorder=4, label="Depot")
        ax.set(xlabel="Longitude", title=title)
        ax.set_aspect(1 / np.cos(np.radians(40.76)))
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    axes[0].set_ylabel("Latitude")
    return _save(fig, name)


def plot_out_of_sample(results):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    labels = list(results)
    data = [results[k]["cost"] for k in labels]
    ax[0].boxplot(data, showfliers=False, whis=(5, 95))
    ax[0].set_xticks(range(1, len(labels) + 1), [l.replace(" ", "\n", 1) for l in labels], fontsize=7)
    ax[0].set(ylabel="Daily cost (GBP)", title="(a) Daily cost over 500 unseen days (5-95%)")
    late = [results[k]["late_stops"] for k in labels]
    mx = int(max(l.max() for l in late))
    bins = np.arange(0, mx + 2) - 0.5
    for i, k in enumerate(labels):
        h, _ = np.histogram(results[k]["late_stops"], bins=bins)
        ax[1].plot(np.arange(mx + 1), h / h.sum() * 100, "o-", ms=3, color=COLORS[i], label=k)
    ax[1].set(xlabel="Late deliveries in the day", ylabel="% of scenarios",
              title="(b) Late deliveries per day")
    ax[1].legend(frameon=False, fontsize=7)
    return _save(fig, "fig_out_of_sample.png")


def plot_schedule(inst, routes, evaluator, name="fig_schedule.png"):
    """Arrival time distribution at each stop versus its window."""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    S = evaluator.S
    y = 0
    ticks = []
    routes = [r for r in routes if r]
    for k, r in enumerate(routes):
        arr = _arrivals(inst, r, evaluator)
        for i, c in enumerate(r):
            ax.plot([inst.tw_open[c] / 60, inst.tw_close[c] / 60], [y, y], color="0.82", lw=3.2,
                    solid_capstyle="butt")
            a = arr[:, i] / 60
            lo, md, hi = np.quantile(a, [0.05, 0.5, 0.95])
            ax.plot([lo, hi], [y, y], color=COLORS[k], lw=1.2)
            ax.plot(md, y, "o", ms=3, color=COLORS[k])
            y += 1
        ticks.append(y - len(r) / 2)
        y += 1.5
    ax.set_yticks(ticks, [f"Van {k + 1}" for k in range(len(routes))])
    ax.invert_yaxis()
    ax.set(xlabel="Time of day (h)", title="Arrival time (median, 5-95%) vs. customer window (grey)")
    return _save(fig, name)


def _arrivals(inst, r, ev):
    """Arrival times at each stop of route r in every scenario of evaluator ev."""
    S = ev.S
    first = r[0]
    h0 = ev._hour_idx(np.array([max(inst.tw_open[first] - 30, inst.shift_start)]))[0]
    depart = max(inst.shift_start, inst.tw_open[first] - ev.q50[h0, 0, first])
    t = np.full(S, depart, dtype=float)
    out = np.zeros((S, len(r)))
    prev = 0
    for i, c in enumerate(r):
        h = ev._hour_idx(t)
        t = t + ev.T[np.arange(S), h, prev, c]
        out[:, i] = t
        t = np.maximum(t, inst.tw_open[c]) + inst.service[c]
        prev = c
    return out


def route_sheet(inst, routes, ev):
    rows = []
    for k, r in enumerate([r for r in routes if r]):
        arr = _arrivals(inst, r, ev)
        for i, c in enumerate(r):
            a = arr[:, i]
            rows.append(dict(van=k + 1, seq=i + 1, node=c, lat=inst.lat[c], lon=inst.lon[c],
                             demand=int(inst.demand[c]),
                             window=f"{int(inst.tw_open[c]//60):02d}:{int(inst.tw_open[c]%60):02d}-"
                                    f"{int(inst.tw_close[c]//60):02d}:{int(inst.tw_close[c]%60):02d}",
                             eta_median=f"{int(np.median(a)//60):02d}:{int(np.median(a)%60):02d}",
                             p_late_pct=round(float(np.mean(np.maximum(a, inst.tw_open[c]) > inst.tw_close[c] + 0.5) * 100), 1)))
    return pd.DataFrame(rows)


def folium_map(inst, routes, path):
    try:
        import folium
    except ImportError:
        return None
    # Tile servers that also work when the HTML file is opened straight from disk
    # (OpenStreetMap's own servers block requests from file:// pages).
    m = folium.Map(location=[inst.lat.mean(), inst.lon.mean()], zoom_start=13, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Esri, HERE, Garmin, OpenStreetMap contributors",
        name="Esri street map").add_to(m)
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO", subdomains="abcd",
        name="CARTO light").add_to(m)
    folium.Marker([inst.lat[0], inst.lon[0]], tooltip="Depot",
                  icon=folium.Icon(color="black", icon="home")).add_to(m)
    for k, r in enumerate([r for r in routes if r]):
        p = [0] + list(r) + [0]
        folium.PolyLine(list(zip(inst.lat[p], inst.lon[p])), color=COLORS[k], weight=3,
                        tooltip=f"Van {k + 1}").add_to(m)
        for i, c in enumerate(r):
            folium.CircleMarker([inst.lat[c], inst.lon[c]], radius=5, color=COLORS[k], fill=True,
                                tooltip=f"Van {k+1} stop {i+1}: customer {c}, demand {inst.demand[c]}, "
                                        f"window {int(inst.tw_open[c]//60)}:00-{int(inst.tw_close[c]//60)}:00").add_to(m)
    folium.LayerControl().add_to(m)
    m.save(path)
    return path

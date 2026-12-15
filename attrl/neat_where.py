"""Where and on which decisions does a model lose likelihood on the neatnet network? Uses per-step log-probabilities
(step_logp.py) of the common test trips (same cab + trip on both networks).

1. Decomposition: the paired NLL difference (neat - old) split by step type on each network: left-turn flag,
   number of real alternatives (U-turns excluded), and (neat) whether the step involves a link neatnet changed.
2. Map: sum of -log p per 200 m cell at the decision node (head of the current link), neat minus old, divided by
   the number of common test trips -> the cell's contribution to the mean NLL difference.

Writes results/neat_compare/where_steps.csv, where_cells.csv, neat_where_map.png.
Run: python attrl/neat_where.py   (after step_logp.py --runs city/rl city_neat/rl city/resdgcn city_neat/resdgcn)
     python attrl/neat_where.py --new neatkd --models rl   (keep-dual variant; writes *_kd files)
"""
import argparse, os, sqlite3
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results", "neat_compare")
NET = {"old": ("data_city", "city", "roadnet/data/sf_drive_car_merged.gpkg"),
       "neat": ("data_city_neat", "city_neat", "roadnet/data/sf_drive_car_neat.gpkg")}
MODELS = [("rl", "RL"), ("resdgcn", "ResDGCN-RL")]
CELL = 200.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="neat", choices=["neat", "neatkd", "neatkd2", "neatfix2", "neatfix4c", "neatfix5c"],
                    help="network compared with the old one (neatkd = neatnet keeping dual carriageways)")
    ap.add_argument("--models", nargs="*", default=["rl", "resdgcn"])
    args = ap.parse_args()
    global MODELS
    MODELS = [m for m in MODELS if m[0] in args.models]
    tag = {"neat": "", "neatkd": "_kd", "neatkd2": "_kd2", "neatfix2": "_fix2", "neatfix4c": "_fix4c", "neatfix5c": "_fix5c"}[args.new]
    if args.new != "neat":
        NET["neat"] = (f"data_city_{args.new}", f"city_{args.new}", f"roadnet/data/sf_drive_car_{args.new}.gpkg")
    tr = Transformer.from_crs(4326, 32610, always_xy=True)
    S = {}
    for key, (dd, rd, gp) in NET.items():
        L = pd.read_csv(os.path.join(HERE, dd, "links.csv"))
        net = np.load(os.path.join(HERE, dd, "net.npz"))
        z = np.load(os.path.join(HERE, dd, "trajs.npz"), allow_pickle=True)
        con = sqlite3.connect(os.path.join(PROJ, gp))
        nd = pd.read_sql("select osmid, x, y from nodes", con).set_index("osmid")
        x, y = tr.transform(nd.x.values, nd.y.values)
        nd["X"], nd["Y"] = x, y
        hx, hy = nd.X.reindex(L.v).values, nd.Y.reindex(L.v).values          # head node of each link
        chg = np.zeros(len(L), bool)
        if key == "neat":
            src = pd.read_sql("select edge_id, src from edges", con).set_index("edge_id").src.str.replace("_noev", "")
            chg = src.reindex(L.edge_id).isin(["neat_changed", "neat_new", "repair"]).values
        keys = pd.Series(np.arange(len(z["cab"])), index=pd.MultiIndex.from_arrays([z["cab"].astype(str), z["trip"].astype(int)]))
        S[key] = dict(L=L, net=net, hx=hx, hy=hy, chg=chg, keys=keys,
                      st={m: np.load(os.path.join(HERE, "runs", rd, m, "steps_test.npz")) for m, _ in MODELS})
    common = S["old"]["keys"].index.intersection(S["neat"]["keys"].index)
    sets = {}
    for key in S:
        st = S[key]["st"]["rl"]
        ids = S[key]["keys"].loc[common].values
        present = np.isin(ids, np.unique(st["traj"]))
        sets[key] = (ids, present)
    keep = sets["old"][1] & sets["neat"][1]
    n_trips = int(keep.sum())
    print(f"common test trips with steps on both networks: {n_trips:,}")

    srows, cells = [], {}
    for m, nm in MODELS:
        for key in S:
            d = S[key]; st = d["st"][m]
            ids = sets[key][0][keep]
            sel = np.isin(st["traj"], ids)
            tau, lp, nalt = st["tau"][sel], st["logp"][sel], st["nalt"][sel]
            k, a = d["net"]["k"][tau], d["net"]["a"][tau]
            left = d["net"]["turn"][tau] == 1
            ch = d["chg"][k] | d["chg"][a]
            nb = pd.cut(nalt, [0, 1, 2, 3, 99], labels=["1", "2", "3", "4+"])
            for lab, mask in [("all", np.ones(len(lp), bool)), ("left-turn step", left), ("other step", ~left),
                              ("1 alternative", nb == "1"), ("2 alternatives", nb == "2"), ("3 alternatives", nb == "3"),
                              ("4+ alternatives", nb == "4+"), ("touches changed link", ch), ("unchanged links only", ~ch)]:
                srows.append(dict(model=nm, network=key, step_type=lab, steps_per_trip=round(mask.sum() / n_trips, 3),
                                  nll_per_trip=round(-lp[mask].sum() / n_trips, 4),
                                  mean_neg_logp=round(-lp[mask].mean(), 4) if mask.any() else np.nan))
            cx = np.floor(d["hx"][k] / CELL).astype(int); cy = np.floor(d["hy"][k] / CELL).astype(int)
            g = pd.DataFrame({"cx": cx, "cy": cy, "nl": -lp}).groupby(["cx", "cy"]).nl.sum() / n_trips
            cells[(m, key)] = g
    W = pd.DataFrame(srows)
    W.to_csv(os.path.join(OUT, f"where_steps{tag}.csv"), index=False)
    P = W.pivot_table(index=["model", "step_type"], columns="network", values=["steps_per_trip", "nll_per_trip"], sort=False)
    P[("nll_per_trip", "diff")] = P[("nll_per_trip", "neat")] - P[("nll_per_trip", "old")]
    pd.set_option("display.width", 200)
    print(P.round(4).to_string())

    C = []
    for m, nm in MODELS:
        o, n = cells[(m, "old")], cells[(m, "neat")]
        dlt = n.reindex(n.index.union(o.index)).fillna(0) - o.reindex(n.index.union(o.index)).fillna(0)
        C.append(pd.DataFrame({"model": nm, "old": o.reindex(dlt.index).fillna(0), "neat": n.reindex(dlt.index).fillna(0),
                               "diff": dlt}).reset_index())
    C = pd.concat(C)
    inv = Transformer.from_crs(32610, 4326, always_xy=True)
    lon, lat = inv.transform((C.cx.values + 0.5) * CELL, (C.cy.values + 0.5) * CELL)
    C["lat"], C["lon"] = np.round(lat, 5), np.round(lon, 5)
    C.to_csv(os.path.join(OUT, f"where_cells{tag}.csv"), index=False)
    for nm in [m[1] for m in MODELS]:
        c = C[C.model == nm].sort_values("diff")
        tot = c["diff"].sum(); pos = c["diff"].clip(lower=0).sum()
        print(f"\n{nm}: total diff {tot:.4f} per trip; positive cells sum {pos:.4f}; top 20 cells {c['diff'].tail(20).sum():.4f}, "
              f"top 100 {c['diff'].tail(100).sum():.4f} of {len(c):,} cells")
        print(c.tail(12)[["lat", "lon", "old", "neat", "diff"]].iloc[::-1].round(4).to_string(index=False))

    # map: cells over the (old) street network; full city and a zoom on the Market Street corridor
    import geopandas as gpd
    from matplotlib.patches import Rectangle
    streets = gpd.read_file(os.path.join(PROJ, NET["old"][2]), layer="edges").to_crs(32610)
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10})
    nm_list = [m[1] for m in MODELS]
    one = len(nm_list) == 1
    fig, axs = plt.subplots(2, len(nm_list), figsize=(8 if one else 12, 11.6), squeeze=False,
                            gridspec_kw=dict(height_ratios=[1, 0.95]))
    fig.subplots_adjust(left=0.01, right=0.78 if one else 0.88, top=0.95, bottom=0.01, wspace=0.03, hspace=0.06)
    lim = 0.01
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    x0, x1 = (C.cx.min()) * CELL, (C.cx.max() + 1) * CELL
    y0, y1 = (C.cy.min()) * CELL, (C.cy.max() + 1) * CELL
    zx0, zy0 = tr.transform(-122.452, 37.758); zx1, zy1 = tr.transform(-122.392, 37.800)
    for col, nm in enumerate(nm_list):
        c = C[C.model == nm]
        grid = np.full((C.cy.max() - C.cy.min() + 1, C.cx.max() - C.cx.min() + 1), np.nan)
        grid[c.cy - C.cy.min(), c.cx - C.cx.min()] = c["diff"]
        for row in range(2):
            ax = axs[row, col]
            streets.plot(ax=ax, color="#c9c8c3", lw=0.25 if row == 0 else 0.5, zorder=1)
            ax.imshow(np.ma.masked_invalid(grid), origin="lower", extent=(x0, x1, y0, y1), cmap="RdBu_r", norm=norm,
                      alpha=0.85, zorder=2, interpolation="nearest")
            if row == 0:
                ax.set_xlim(x0, x1); ax.set_ylim(y0 + 2000, y1)
                ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="#0b0b0b", lw=1, ls="--", zorder=3))
                ax.set_title(f"{nm}: Δ NLL ({args.new} − old) = {c['diff'].sum():+.3f} per trip", fontsize=12, color="#0b0b0b")
            else:
                ax.set_xlim(zx0, zx1); ax.set_ylim(zy0, zy1)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(row == 1); sp.set_color("#52514e")
    cax = fig.add_axes([0.81, 0.3, 0.022, 0.4] if one else [0.9, 0.3, 0.015, 0.4])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), cax=cax, extend="both")
    cb.set_label("contribution to Δ NLL per trip (200 m cell)\nred = worse on neatnet network, blue = better", fontsize=9.5)
    fig.savefig(os.path.join(OUT, f"neat_where_map{tag}.png"), dpi=300, facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()

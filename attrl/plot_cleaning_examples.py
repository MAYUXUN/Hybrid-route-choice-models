"""One example each of the trips that the trajectory cleaning of prepare_data.py drops:
(a) a U-turn in the middle of the route, (b) a loop (the route passes the same node twice), (c) too winding
(route length / straight-line distance between origin and destination > --max-tort).

Re-runs the cleaning rules of prepare_data.py on the same input (network, map-matched trips, city crop, trimming of
U-turns near the ends) and records why each trip is dropped, then picks one moderately long trip per reason
(random with --seed, or --ids cab:trip,cab:trip,cab:trip) and draws its matched link sequence with its GPS fixes on
an OpenStreetMap basemap. The offending part is marked in yellow.

Run:  python draw... python plot_cleaning_examples.py [--seed 3] [--ids ...] [--out results/maps/cleaning_examples.png]
"""
import argparse, json, math, os
import numpy as np, pandas as pd, geopandas as gpd, shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from draw_city_map import basemap, SOURCES
from draw_trajs import load_gps, scale_bar
from prepare_data import compass_bearing, TZ, HOLIDAY

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
INK, INK2, BLUE, GPS, MARK = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#eda100"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_city", help="dataset whose prep_info.json gives the cleaning parameters")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--ids", default="", help="cab:trip for (a),(b),(c), comma-separated")
    ap.add_argument("--zoom", type=int, default=16)
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--out", default="results/maps/cleaning_examples.jpg")
    a = ap.parse_args()
    P = json.load(open(os.path.join(HERE, a.data, "prep_info.json")))["params"]
    absp = lambda p: p if os.path.isabs(p) else os.path.join(PROJ, p)

    e = gpd.read_file(absp(P["network"]), layer="edges").sort_values("edge_id").reset_index(drop=True)
    nodes = gpd.read_file(absp(P["network"]), layer="nodes")
    nlon = dict(zip(nodes.osmid.astype(np.int64), nodes.geometry.x))
    nlat = dict(zip(nodes.osmid.astype(np.int64), nodes.geometry.y))
    U, V = e.u.values.astype(np.int64), e.v.values.astype(np.int64)
    LEN = e.to_crs(32610).geometry.length.values
    brg = compass_bearing(np.array([nlat[x] for x in U]), np.array([nlon[x] for x in U]),
                          np.array([nlat[x] for x in V]), np.array([nlon[x] for x in V]))
    nxy = gpd.GeoSeries(gpd.points_from_xy(nodes.geometry.x, nodes.geometry.y), crs=4326).to_crs(32610)
    nX = dict(zip(nodes.osmid.astype(np.int64), nxy.x)); nY = dict(zip(nodes.osmid.astype(np.int64), nxy.y))

    def is_uturn(k, a_):
        d = (brg[a_] - brg[k]) % 360.0
        return ((d > 170) & (d <= 190)) | ((U[a_] == V[k]) & (V[a_] == U[k]))

    # same trip selection and crop as prepare_data.py
    t = pd.read_csv(os.path.join(absp(P["mapmatch"]), "trips_occupied.csv.gz"),
                    usecols=["cab", "trip", "t_start", "n_points", "connected", "n_edges", "cpath"])
    t = t[t.connected & (t.n_points >= 2) & (t.n_edges >= 2)].reset_index(drop=True)
    dn = (t.t_start - TZ) // 86400
    t = t[((dn + 3) % 7 < 5) & (dn != HOLIDAY)].reset_index(drop=True)
    paths = [np.array(s.split(), dtype=np.int64) for s in t.cpath.astype(str)]
    if P.get("lat_min") is not None:
        inside = shapely.get_y(shapely.line_interpolate_point(e.geometry.values, 0.5, normalized=True)) >= P["lat_min"]
        for i, p in enumerate(paths):
            m = inside[p]
            if not m.all():
                if not m.any():
                    paths[i] = p[:0]; continue
                b = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
                j = int(np.argmax(b[1::2] - b[::2])); paths[i] = p[b[2 * j]:b[2 * j + 1]]

    # cleaning, recording the reason a trip is dropped
    rows = []
    for i, p in enumerate(paths):
        if len(p) < 2:
            continue
        ut = np.flatnonzero(is_uturn(p[:-1], p[1:]))
        if len(ut) and ut[0] < P["trim"]:
            p = p[ut[ut < P["trim"]][-1] + 1:]; ut = np.flatnonzero(is_uturn(p[:-1], p[1:]))
        if len(ut) and ut[-1] >= len(p) - 1 - P["trim"]:
            p = p[:ut[ut >= len(p) - 1 - P["trim"]][0] + 1]; ut = np.flatnonzero(is_uturn(p[:-1], p[1:]))
        dist = math.hypot(nX[V[p[-1]]] - nX[U[p[0]]], nY[V[p[-1]]] - nY[U[p[0]]])
        r = dict(i=i, p=p, dist=dist, n=len(p), km=LEN[p].sum() / 1000)
        if len(ut):
            rows.append({**r, "why": "uturn", "at": ut}); continue
        nseq = np.r_[U[p[0]], V[p]]
        if len(np.unique(nseq)) < len(nseq):
            first = {}
            for j, nd in enumerate(nseq):
                if nd in first:
                    rows.append({**r, "why": "loop", "at": (first[nd], j)}); break
                first[nd] = j
            continue
        if len(p) < 3 or dist < P["min_dist"]:
            continue
        if LEN[p].sum() / dist > P["max_tort"]:
            rows.append({**r, "why": "tort", "at": LEN[p].sum() / dist})
    R = pd.DataFrame(rows)
    print(R.why.value_counts().to_dict())

    # one moderately long, readable example per reason
    ok = R.n.between(15, 30) & R.dist.between(700, 1600)
    cand = {"uturn": R[ok & (R.why == "uturn") & R["at"].map(lambda x: isinstance(x, np.ndarray) and len(x) == 1)],
            "loop": R[ok & (R.why == "loop") & R["at"].map(lambda x: isinstance(x, tuple) and 4 <= x[1] - x[0] <= 10)],
            "tort": R[R.n.between(15, 45) & (R.dist >= 500) & (R.why == "tort") & R["at"].map(lambda x: isinstance(x, float) and 2.3 <= x <= 3.5)]}
    cand["uturn"] = cand["uturn"][cand["uturn"].apply(lambda r: 6 <= r["at"][0] <= r.n - 8, axis=1)]
    cand["loop"] = cand["loop"][cand["loop"].apply(lambda r: r["at"][0] >= 5 and r["at"][1] <= r.n - 5, axis=1)]
    rng = np.random.default_rng(a.seed)
    if a.ids:
        want = [tuple(s.split(":")) for s in a.ids.split(",")]
        key = {(str(t.cab[r.i]), str(t.trip[r.i])): r for _, r in R.iterrows()}
        pick = [key[(c, tr)] for c, tr in want]
    else:
        pick = [cand[w].iloc[rng.integers(len(cand[w]))] for w in ("uturn", "loop", "tort")]
    for w in ("uturn", "loop", "tort"):
        print(f"  {w}: {len(cand[w]):,} candidates")

    g3857 = e.to_crs(3857).geometry.values
    gps = load_gps(absp(P["mapmatch"]), [(str(t.cab[r.i]), int(t.trip[r.i])) for r in pick])
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11})
    fig, axs = plt.subplots(1, 3, figsize=(15.6, 6.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.13, wspace=0.04)
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    for k, (ax, r) in enumerate(zip(axs, pick)):
        p = r.p
        geo = [np.asarray(g3857[x].coords)[:, :2] for x in p]
        xy = np.concatenate(geo)
        fx = gps.get((str(t.cab[r.i]), int(t.trip[r.i])), np.empty((0, 2)))
        allxy = np.vstack([xy, fx])
        cx, cy = (allxy[:, 0].min() + allxy[:, 0].max()) / 2, (allxy[:, 1].min() + allxy[:, 1].max()) / 2
        half = max(allxy[:, 0].ptp(), allxy[:, 1].ptp() * 5.2 / 5.0) / 2 * 1.15 + 120
        X0, X1, Y0, Y1 = cx - half, cx + half, cy - half * 5.0 / 5.2, cy + half * 5.0 / 5.2
        im, iext = basemap(X0, X1, Y0, Y1, a.zoom, "osm", os.path.join(HERE, "results", "maps", "tiles"))
        ax.imshow(im, extent=iext, origin="upper", interpolation="lanczos", zorder=0)
        if r.why == "uturn":
            j = int(r["at"][0])
            for c in geo[max(j - 1, 0):j + 3]:
                ax.plot(c[:, 0], c[:, 1], color=MARK, lw=11, alpha=0.6, solid_capstyle="round", zorder=1.5)
            title = "(a) U-turn"
        elif r.why == "loop":
            j0, j1 = r["at"]
            for c in geo[j0:j1]:
                ax.plot(c[:, 0], c[:, 1], color=MARK, lw=11, alpha=0.6, solid_capstyle="round", zorder=1.5)
            title = "(b) Loop"
        else:
            title = "(c) Too winding"
        for c in geo:
            ax.plot(c[:, 0], c[:, 1], color=BLUE, lw=2.6, solid_capstyle="round", zorder=2)
        ax.plot(*geo[0][0], "o", ms=9, color=INK, mec="white", mew=1.4, zorder=5)
        ax.plot(*geo[-1][-1], "s", ms=8.5, color=INK, mec="white", mew=1.4, zorder=5)
        ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal"); ax.set_axis_off()
        lat_c = math.degrees(2 * math.atan(math.exp(cy / 6378137.0)) - math.pi / 2)
        scale_bar(ax, 0.2 if half < 900 else 0.5 if half < 2200 else 1, lat_c, xy, fx, fs=18, lw=2)
        ax.text(0.99, 0.01, SOURCES["osm"][2], transform=ax.transAxes, ha="right", va="bottom", fontsize=11,
                color=INK2, path_effects=halo, zorder=21)
        ax.set_title(title, loc="left", fontsize=24, color=INK, pad=10)
        print(f"({chr(97 + k)}) {r.why}: cab {t.cab[r.i]} trip {t.trip[r.i]}, {r.n} links, {r.km:.2f} km, "
              f"straight {r.dist:.0f} m, detail {r['at']}, {len(fx)} GPS fixes")
    hand = [Line2D([], [], color=BLUE, lw=4),
            Line2D([], [], ls="", marker="o", ms=14, color=INK, mec="white"),
            Line2D([], [], ls="", marker="s", ms=13, color=INK, mec="white"),
            Line2D([], [], color=MARK, lw=14, alpha=0.6)]
    fig.legend(hand, ["Route", "Origin", "Destination", "Reason for removal"],
               loc="lower center", ncol=4, frameon=False, fontsize=22, labelcolor=INK, handlelength=2.4, columnspacing=2.5, bbox_to_anchor=(0.5, 0.0))
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    fig.savefig(out, dpi=a.dpi, **({"pil_kwargs": {"quality": 95, "subsampling": 0}} if out.endswith(".jpg") else {}))
    print("saved", out)


if __name__ == "__main__":
    main()

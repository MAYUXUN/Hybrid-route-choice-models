"""Paper figure: map matching of one passenger trip on the final network (fix5c): GPS points, their matched
positions and the matched route, on an OpenStreetMap basemap.

Candidates: connected trips kept unchanged in the dataset (data_city_neatfix5c), 9-12 GPS points all matched,
1.2-2.5 km, gaps <= 75 s, median GPS-to-road distance 6-20 m (so the projection is visible). --id cab:trip picks one.
Run:  python attrl/plot_mapmatch_example.py [--id cab:trip] [--list] [--out results/maps/mapmatch_example.jpg]
"""
import argparse, math, os
import numpy as np, pandas as pd, geopandas as gpd, shapely
from shapely import ops
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from draw_city_map import basemap, SOURCES
from draw_trajs import scale_bar

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
MM = os.path.join(PROJ, "mapmatch", "output_neatfix5c")
NET = os.path.join(PROJ, "roadnet", "data", "sf_drive_car_neatfix5c.gpkg")
INK, INK2, BLUE, GPS = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"


def candidates(n_cabs=15, seed=5):
    z = np.load(os.path.join(HERE, "data_city_neatfix5c", "trajs.npz"), allow_pickle=True)
    eid = pd.read_csv(os.path.join(HERE, "data_city_neatfix5c", "links.csv")).edge_id.values
    T = pd.read_csv(os.path.join(MM, "trips_occupied.csv.gz"), usecols=["cab", "trip", "t_start", "t_end", "n_points",
                                                                      "match_rate", "connected", "length_m", "cpath"])
    T = T[T.connected & T.n_points.between(9, 12) & T.length_m.between(1200, 2500) & (T.match_rate == 1)]
    key = {(c, int(t)): i for i, (c, t) in enumerate(zip(z["cab"], z["trip"]))}
    ok = []
    for r in T.itertuples():
        i = key.get((r.cab, r.trip))
        ok.append(i is not None and
                  list(eid[z["seq"][z["off"][i]:z["off"][i + 1]]]) == [int(x) for x in str(r.cpath).split()])
    T = T[np.array(ok)]
    rng = np.random.default_rng(seed)
    rows = []
    for c in rng.choice(T.cab.unique(), n_cabs, replace=False):
        P = pd.read_csv(os.path.join(MM, "points", f"{c}.csv.gz"), usecols=["t", "status", "err_m"])
        for r in T[T.cab == c].itertuples():
            q = P[(P.t >= r.t_start) & (P.t <= r.t_end)]
            if len(q) and (q.status == "matched").all():
                rows.append((c, r.trip, len(q), round(r.length_m), q.err_m.median(), q.err_m.max(),
                             np.diff(q.t.values).max(), len(str(r.cpath).split())))
    R = pd.DataFrame(rows, columns=["cab", "trip", "n", "len_m", "err_med", "err_max", "gap_max", "links"])
    return R[R.err_med.between(6, 20) & (R.err_max < 40) & (R.gap_max <= 75)].sort_values("err_med", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--zoom", type=int, default=17)
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "maps", "mapmatch_example.jpg"))
    a = ap.parse_args()
    if a.list or not a.id:
        R = candidates()
        print(R.head(20).to_string(index=False))
        if a.list:
            return
        a.id = f"{R.cab.iloc[0]}:{R.trip.iloc[0]}"
    cab, trip = a.id.split(":"); trip = int(trip)
    T = pd.read_csv(os.path.join(MM, "trips_occupied.csv.gz"), usecols=["cab", "trip", "t_start", "t_end", "cpath"])
    r = T[(T.cab == cab) & (T.trip == trip)].iloc[0]
    P = pd.read_csv(os.path.join(MM, "points", f"{cab}.csv.gz"))
    P = P[(P.t >= r.t_start) & (P.t <= r.t_end)].sort_values("t")
    E = gpd.read_file(NET, layer="edges").set_index("edge_id")
    path = [int(x) for x in str(r.cpath).split()]
    G = E.loc[path].to_crs(3857).geometry.values
    L4326 = E.loc[path].to_crs(32610).geometry.length.values
    # route from the first to the last matched position (offsets are metres along the link)
    segs = []
    for j, g in enumerate(G):
        f0 = P.offset_m.iloc[0] / L4326[j] if j == 0 else 0.0
        f1 = P.offset_m.iloc[-1] / L4326[j] if j == len(G) - 1 else 1.0
        sub = ops.substring(g, max(0, min(1, f0)), max(0, min(1, f1)), normalized=True)
        segs.append(np.asarray(sub.coords)[:, :2] if sub.length > 0 else np.asarray(g.coords)[:1, :2])
    tr = Transformer.from_crs(4326, 3857, always_xy=True)
    gx, gy = tr.transform(P.lon.values, P.lat.values)
    mx, my = tr.transform(P.mlon.values, P.mlat.values)
    xy = np.vstack(segs + [np.c_[gx, gy]])
    cx, cy = (xy[:, 0].min() + xy[:, 0].max()) / 2, (xy[:, 1].min() + xy[:, 1].max()) / 2
    hx = np.ptp(xy[:, 0]) / 2 * 1.06 + 90                  # frame fitted to the route (not square)
    hy = max(np.ptp(xy[:, 1]) / 2 * 1.06 + 90, 0.45 * hx)
    X0, X1, Y0, Y1 = cx - hx, cx + hx, cy - hy, cy + hy
    half = hx

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})
    W = 7.5; H_map = W * 0.98 * hy / hx; H = H_map + 0.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.01, 0.6 / H, 0.98, H_map / H])
    im, iext = basemap(X0, X1, Y0, Y1, a.zoom, "osm", os.path.join(HERE, "results", "maps", "tiles"))
    ax.imshow(im, extent=iext, origin="upper", interpolation="lanczos", zorder=0)
    for c in segs:
        ax.plot(c[:, 0], c[:, 1], color=BLUE, lw=3, solid_capstyle="round", zorder=2)
    for x0, y0, x1, y1 in zip(gx, gy, mx, my):
        ax.plot([x0, x1], [y0, y1], color=INK2, lw=1, ls=(0, (2, 1.5)), zorder=3)
    ax.plot(mx, my, ls="", marker="o", ms=6.5, color="white", mec=BLUE, mew=1.8, zorder=4)
    ax.plot(gx, gy, ls="", marker="o", ms=7.5, color=GPS, mec="white", mew=0.8, zorder=5)
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal"); ax.set_axis_off()
    lat_c = math.degrees(2 * math.atan(math.exp(cy / 6378137.0)) - math.pi / 2)
    scale_bar(ax, 0.2 if half < 900 else 0.5, lat_c, np.vstack(segs), np.c_[gx, gy], fs=13, lw=2)
    ax.text(0.99, 0.01, SOURCES["osm"][2], transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK2, zorder=21)
    hand = [Line2D([], [], ls="", marker="o", ms=8, color=GPS, mec="white"),
            Line2D([], [], ls="", marker="o", ms=7, color="white", mec=BLUE, mew=1.8),
            Line2D([], [], color=BLUE, lw=3)]
    fig.legend(hand, ["GPS point", "Matched point", "Matched route"], loc="lower center", ncol=3, frameon=False,
               fontsize=14, labelcolor=INK, columnspacing=1.8, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(a.out, dpi=a.dpi, **({"pil_kwargs": {"quality": 95, "subsampling": 0}} if a.out.endswith(".jpg") else {}))
    print(f"{cab}:{trip}: {len(P)} GPS points, {len(path)} links, err median {P.err_m.median():.1f} m -> saved {a.out}")


if __name__ == "__main__":
    main()

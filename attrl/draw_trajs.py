"""Three randomly chosen long trajectories of data_city, drawn as their link sequences on an OpenStreetMap
basemap (one panel each, no title).

Each panel: the links of the trajectory (blue), the raw GPS fixes of that trip (orange dots, from the map-matching
output; --no-gps to leave them out), origin (circle) and destination (square), scale bar, attribution.
"Long" = at least the --pct percentile of links per trip in the chosen split; the pick is random with --seed.

Run:  python draw_trajs.py [--split 0] [--pct 90] [--seed 2026] [--dpi 600] [--out results/maps/city_trajs.png]
"""
import argparse, json, math, os
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from pyproj import Transformer
from draw_city_map import basemap, SOURCES

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
INK, INK2, BLUE, GPS = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
SPLITS = {0: "train", 1: "validation", 2: "test"}


def load_gps(mm_dir, pairs):
    """GPS fixes (EPSG:3857 x, y) of the given (cab, trip) pairs, read from <mm_dir>/trip_points.csv.gz."""
    want = pd.DataFrame(pairs, columns=["cab", "trip"])
    out = []
    for ch in pd.read_csv(os.path.join(mm_dir, "trip_points.csv.gz"), usecols=["cab", "trip", "t", "lat", "lon"],
                          chunksize=2_000_000):
        ch = ch[ch.cab.isin(set(want.cab))]
        if len(ch):
            out.append(ch.merge(want, on=["cab", "trip"]))
    p = pd.concat(out).sort_values(["cab", "trip", "t"])
    p["x"], p["y"] = Transformer.from_crs(4326, 3857, always_xy=True).transform(p.lon.values, p.lat.values)
    return {k: g[["x", "y"]].values for k, g in p.groupby(["cab", "trip"])}


def scale_bar(ax, km, lat, xy, pts=None, fs=9, lw=1.2):
    """Scale bar in the first corner (lower left, upper left, upper right) that the route (and pts) do not pass through."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    w, h = x1 - x0, y1 - y0
    L = km * 1000 / math.cos(math.radians(lat))
    t = np.linspace(0, 1, 12)[:, None, None]
    dense = (xy[:-1] + t * (xy[1:] - xy[:-1])).reshape(-1, 2)          # route sampled densely
    if pts is not None and len(pts):
        dense = np.vstack([dense, pts])
    for bx, by in ((x0 + 0.05 * w, y0 + 0.07 * h), (x0 + 0.05 * w, y1 - 0.1 * h), (x1 - 0.05 * w - L, y1 - 0.1 * h)):
        inside = ((dense[:, 0] > bx - 0.04 * w) & (dense[:, 0] < bx + L + 0.04 * w) &
                  (dense[:, 1] > by - 0.05 * h) & (dense[:, 1] < by + 0.1 * h))
        if not inside.any():
            break
    tick = 0.012 * h
    ax.plot([bx, bx, bx + L, bx + L], [by + tick, by, by, by + tick], color=INK, lw=lw, zorder=20,
            path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    ax.text(bx + L / 2, by + 1.5 * tick, f"{km:g} km", ha="center", va="bottom", fontsize=fs, color=INK, zorder=21,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_city")
    ap.add_argument("--split", type=int, default=0, help="0 train, 1 val, 2 test")
    ap.add_argument("--pct", type=float, default=90)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--ids", default="4432,6927,28322",
                    help="comma-separated trajectory indices to draw instead of a random pick ('' = random); "
                         "default = three long training trips whose GPS support was checked")
    ap.add_argument("--zoom", type=int, default=15)
    ap.add_argument("--no-gps", action="store_true", help="do not draw the raw GPS fixes")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="results/maps/city_trajs.png")
    a = ap.parse_args()
    ddir = os.path.join(HERE, a.data)
    info = json.load(open(os.path.join(ddir, "prep_info.json")))
    net_path = info["params"]["network"]
    net_path = net_path if os.path.isabs(net_path) else os.path.join(PROJ, net_path)

    links = pd.read_csv(os.path.join(ddir, "links.csv"))
    z = np.load(os.path.join(ddir, "trajs.npz"), allow_pickle=True)
    off, seq = z["off"], z["seq"]
    n = np.diff(off)
    cand = np.flatnonzero(z["split"] == a.split)
    thr = np.percentile(n[cand], a.pct)
    cand = cand[n[cand] >= thr]
    if a.ids:
        pick = np.array([int(x) for x in a.ids.split(",")]); a.n = len(pick)
        print(f"drawing given trajectories {pick.tolist()}")
    else:
        pick = np.random.default_rng(a.seed).choice(cand, a.n, replace=False)
        print(f"{SPLITS[a.split]} split: {len(cand):,} trips with >= {thr:.0f} links (p{a.pct:g}); picked {pick.tolist()}")

    gps = {}
    if not a.no_gps:
        mm = info["params"]["mapmatch"]
        gps = load_gps(mm if os.path.isabs(mm) else os.path.join(PROJ, mm),
                       [(str(z["cab"][i]), int(z["trip"][i])) for i in pick])
    e = gpd.read_file(net_path, layer="edges").set_index("edge_id").to_crs(3857)
    eid, length = links.edge_id.values, links.length_m.values
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9})
    fig, axs = plt.subplots(1, a.n, figsize=(5.2 * a.n, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.08, wspace=0.04)
    for k, (ax, i) in enumerate(zip(np.atleast_1d(axs), pick)):
        lids = seq[off[i]:off[i + 1]]
        geo = e.geometry.loc[eid[lids]].values
        xy = np.concatenate([np.asarray(g.coords)[:, :2] for g in geo])
        km = length[lids].sum() / 1000
        fx = gps.get((str(z["cab"][i]), int(z["trip"][i])), np.empty((0, 2)))
        allxy = np.vstack([xy, fx])                                       # frame fits the route and its fixes
        cx, cy = (allxy[:, 0].min() + allxy[:, 0].max()) / 2, (allxy[:, 1].min() + allxy[:, 1].max()) / 2
        half = max(allxy[:, 0].max() - allxy[:, 0].min(),
                   (allxy[:, 1].max() - allxy[:, 1].min()) * 5.2 / 5.0) / 2 * 1.15 + 150
        X0, X1, Y0, Y1 = cx - half, cx + half, cy - half * 5.0 / 5.2, cy + half * 5.0 / 5.2
        im, iext = basemap(X0, X1, Y0, Y1, a.zoom, "osm", os.path.join(HERE, "results", "maps", "tiles"))
        ax.imshow(im, extent=iext, origin="upper", interpolation="lanczos", zorder=0)
        for g in geo:
            c = np.asarray(g.coords)
            ax.plot(c[:, 0], c[:, 1], color=BLUE, lw=2.6, solid_capstyle="round", zorder=2)
        if len(fx):
            ax.plot(fx[:, 0], fx[:, 1], ls="", marker="o", ms=3.6, color=GPS, mec="white", mew=0.6, zorder=4)
        o, d = np.asarray(geo[0].coords)[0], np.asarray(geo[-1].coords)[-1]
        ax.plot(*o, "o", ms=9, color=INK, mec="white", mew=1.4, zorder=5)
        ax.plot(*d, "s", ms=8.5, color=INK, mec="white", mew=1.4, zorder=5)
        ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal"); ax.set_axis_off()
        lat_c = math.degrees(2 * math.atan(math.exp(cy / 6378137.0)) - math.pi / 2)
        scale_bar(ax, 1 if half < 3500 else 2, lat_c, xy, fx)
        ax.text(0.99, 0.01, SOURCES["osm"][2], transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], zorder=21)
        ax.set_title(f"({chr(97 + k)}) {len(lids)} links · {km:.1f} km", loc="left", fontsize=11, color=INK)
        print(f"({chr(97 + k)}) traj {i} (cab {z['cab'][i]}, trip {z['trip'][i]}, hour {z['hour'][i]}): "
              f"{len(lids)} links, {km:.2f} km, {len(fx)} GPS fixes")
    hand = [Line2D([], [], color=BLUE, lw=2.6), Line2D([], [], ls="", marker="o", ms=9, color=INK, mec="white"),
            Line2D([], [], ls="", marker="s", ms=8.5, color=INK, mec="white")]
    labels = ["Trajectory (link sequence)", "Origin", "Destination"]
    if gps:
        hand.insert(1, Line2D([], [], ls="", marker="o", ms=5, color=GPS, mec="white", mew=0.6))
        labels.insert(1, "GPS fix")
    fig.legend(hand, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=11, labelcolor=INK2, bbox_to_anchor=(0.5, 0.0))
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    fig.savefig(out, dpi=a.dpi)
    print("saved", out)


if __name__ == "__main__":
    main()

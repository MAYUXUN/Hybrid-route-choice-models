"""Single map of the city dataset (data_city) on an OpenStreetMap basemap (faded to light grey), no title.

Every link is coloured (light blue -> near black) and thickened by the number of trips (train + val + test)
that pass it, each trip counted once per link. Scale bar + attribution bottom left, small legend top left.
Basemap tiles are cached in results/maps/tiles/<source> so a re-run does not download them again.

Run:  python draw_city_map.py [--no-legend] [--zoom 14] [--out results/maps/city_network.png]
"""
import argparse, json, math, os, time
import numpy as np, pandas as pd, geopandas as gpd, requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
INK, INK2 = "#0b0b0b", "#52514e"
SEQ = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]          # light blue -> near black, one hue
BINS = [(0, 9, "0–9"), (10, 49, "10–49"), (50, 199, "50–199"), (200, 999, "200–999"), (1000, 10**9, "≥ 1,000")]
WIDTH = [0.3, 0.45, 0.65, 0.9, 1.3]
R = 6378137.0
SOURCES = {   # url, tile pixel size, attribution   (CARTO light tiles now need an API key, so not offered)
    "osm": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png", 256, "© OpenStreetMap contributors"),
}


def basemap(x0, x1, y0, y1, z, source, cache):
    """Stitch tiles covering the Web-Mercator box; return the RGB image and its extent."""
    url, px, _ = SOURCES[source]
    n, W = 2 ** z, 2 * math.pi * R
    tx = lambda x: int((x + W / 2) / W * n)
    ty = lambda y: int((W / 2 - y) / W * n)
    xs, ys = range(tx(x0), tx(x1) + 1), range(ty(y1), ty(y0) + 1)
    img = Image.new("RGB", (px * len(xs), px * len(ys)))
    sess = requests.Session(); sess.headers["User-Agent"] = "python-map-figure/1.0"
    got = 0
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            f = os.path.join(cache, source, str(z), str(x), f"{y}.png")
            if not os.path.exists(f):
                r = sess.get(url.format(z=z, x=x, y=y), timeout=30); r.raise_for_status()
                os.makedirs(os.path.dirname(f), exist_ok=True)
                open(f, "wb").write(r.content); got += 1; time.sleep(0.05)
            img.paste(Image.open(f).convert("RGB").resize((px, px)), (px * i, px * j))
    print(f"basemap {source} z{z}: {len(xs) * len(ys)} tiles ({got} downloaded)")
    ext = (xs[0] / n * W - W / 2, (xs[-1] + 1) / n * W - W / 2, W / 2 - (ys[-1] + 1) / n * W, W / 2 - ys[0] / n * W)
    if source == "osm":                                                 # colourful style: grey it out
        g = 255 - (255 - np.asarray(img.convert("L"), dtype=float)) * 0.42
        return np.repeat(g[:, :, None], 3, axis=2).astype(np.uint8), ext
    return np.asarray(img), ext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_city")
    ap.add_argument("--out", default="results/maps/city_network.png")
    ap.add_argument("--source", default="osm", choices=list(SOURCES))
    ap.add_argument("--zoom", type=int, default=14)
    ap.add_argument("--width", type=float, default=8.0, help="figure width in inches")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--scale-km", type=float, default=2)
    ap.add_argument("--no-legend", action="store_true")
    ap.add_argument("--legend-size", type=float, default=11, help="legend font size (pt)")
    ap.add_argument("--legend-xy", default="", help="'x,y' axes fraction of the legend's lower-left corner "
                                                    "(default: upper left corner of the map)")
    ap.add_argument("--crop-from", default="", help="also outline the region of this cropped dataset (e.g. data_city) "
                                                    "as a red dashed rectangle: its links' extent, bottom edge at its --lat-min")
    a = ap.parse_args()
    ddir = os.path.join(HERE, a.data)
    info = json.load(open(os.path.join(ddir, "prep_info.json")))
    net_path = info["params"]["network"]
    net_path = net_path if os.path.isabs(net_path) else os.path.join(PROJ, net_path)

    links = pd.read_csv(os.path.join(ddir, "links.csv"))
    z = np.load(os.path.join(ddir, "trajs.npz"), allow_pickle=True)
    off, seq = z["off"], z["seq"]
    tid = np.repeat(np.arange(len(off) - 1), np.diff(off))
    u = np.unique(np.stack([tid, seq]), axis=1)                      # each trip counted once per link
    cnt = np.bincount(u[1], minlength=len(links))
    cls = np.searchsorted([b[0] for b in BINS], cnt, side="right") - 1

    e = gpd.read_file(net_path, layer="edges").set_index("edge_id").loc[links.edge_id.values]
    lat_c = float(e.total_bounds[[1, 3]].mean())
    g = e.to_crs(3857).geometry.values
    city = [np.asarray(gm.coords)[:, :2] for gm in g]
    cxy = np.concatenate(city)
    pad = 350
    X0, X1, Y0, Y1 = cxy[:, 0].min() - pad, cxy[:, 0].max() + pad, cxy[:, 1].min() - pad, cxy[:, 1].max() + pad

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8})
    fig = plt.figure(figsize=(a.width, a.width * (Y1 - Y0) / (X1 - X0)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off(); ax.set_aspect("equal")
    im, iext = basemap(X0, X1, Y0, Y1, a.zoom, a.source, os.path.join(HERE, "results", "maps", "tiles"))
    ax.imshow(im, extent=iext, origin="upper", interpolation="lanczos", zorder=0)
    for c in range(len(BINS)):
        idx = np.flatnonzero(cls == c)
        ax.add_collection(LineCollection([city[i] for i in idx], colors=SEQ[c], linewidths=WIDTH[c], zorder=2 + c,
                                         capstyle="round"))
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)

    if a.crop_from:                     # outline of the cropped dataset's region
        cdir = os.path.join(HERE, a.crop_from)
        lat_min = json.load(open(os.path.join(cdir, "prep_info.json")))["params"]["lat_min"]
        ids = pd.read_csv(os.path.join(cdir, "links.csv")).edge_id.values
        cb = gpd.read_file(net_path, layer="edges").set_index("edge_id").loc[ids].to_crs(3857).total_bounds
        yb = 6378137.0 * math.log(math.tan(math.pi / 4 + math.radians(lat_min) / 2))   # crop latitude in EPSG:3857
        m = 150
        rx, ry = [cb[0] - m, cb[2] + m, cb[2] + m, cb[0] - m, cb[0] - m], [yb, yb, cb[3] + m, cb[3] + m, yb]
        ax.plot(rx, ry, color="#d7191c", lw=1.8, ls=(0, (6, 4)), zorder=15, solid_joinstyle="miter")

    # scale bar (ground km; Web-Mercator stretches by 1/cos(lat)) + attribution, bottom left
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    L = a.scale_km * 1000 / math.cos(math.radians(lat_c))
    bx, by = X0 + 0.03 * (X1 - X0), Y0 + 0.045 * (Y1 - Y0)
    tick = 0.006 * (Y1 - Y0)
    ax.plot([bx, bx, bx + L, bx + L], [by + tick, by, by, by + tick], color=INK, lw=1.2, zorder=20,
            solid_capstyle="butt", path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    ax.text(bx + L / 2, by + 1.6 * tick, f"{a.scale_km:g} km", ha="center", va="bottom", fontsize=8, color=INK,
            zorder=21, path_effects=halo)
    ax.text(X0 + 0.012 * (X1 - X0), Y0 + 0.01 * (Y1 - Y0), SOURCES[a.source][2], ha="left", va="bottom", fontsize=6,
            color=INK2, zorder=21, path_effects=halo)

    if not a.no_legend:
        hand = [Line2D([], [], color=SEQ[c], lw=WIDTH[c] * 3, solid_capstyle="round") for c in range(len(BINS))]
        where = (dict(loc="lower left", bbox_to_anchor=tuple(float(v) for v in a.legend_xy.split(",")))
                 if a.legend_xy else dict(loc="upper left"))
        leg = ax.legend(hand, [b[2] for b in BINS], title="Trips per link", **where, fontsize=a.legend_size,
                        title_fontsize=a.legend_size + 1, frameon=True, framealpha=0.85, edgecolor="none",
                        handlelength=2.6, borderaxespad=0.8, labelspacing=0.45)
        leg.get_title().set_color(INK); [t.set_color(INK2) for t in leg.get_texts()]

    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=a.dpi)
    print("saved", out)
    print(pd.Series({f"{lo}-{hi}": int((cls == c).sum()) for c, (lo, hi, _) in enumerate(BINS)}).to_string())


if __name__ == "__main__":
    main()

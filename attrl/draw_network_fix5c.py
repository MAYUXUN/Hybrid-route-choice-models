"""Paper figure of the route-choice network (data_city_neatfix5c, 17,333 links), styled after the Tokyo figure of the
earlier paper: light grey basemap, network in one blue, a few district names, scale bar and attribution bottom left,
no title / legend. Line width: one width for every link (--line-width, default); --line-width 0 = width by OSM road class.

Basemap (--source): esri = Esri World Light Gray Canvas base (no labels, no key needed; closest to the CARTO
light map of the Tokyo figure, whose tiles now need an API key), or osm = OpenStreetMap standard tiles faded to grey.
Tiles cached in results/maps/tiles/<source> (draw_city_map.basemap).
Run:  python draw_network_fix5c.py [--source esri|osm] [--zoom 15] [--dpi 400] [--out results/maps/network_fix5c.jpg]
"""
import argparse, json, math, os
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
import draw_city_map as dcm
from draw_city_map import basemap, HERE, PROJ

dcm.SOURCES["esri"] = ("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/"
                       "tile/{z}/{y}/{x}", 256, "Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors")

BLUE = "#2b50e3"
INK, INK2, LABEL = "#0b0b0b", "#52514e", "#8a8f99"
CLASS_W = [({"motorway", "motorway_link", "trunk", "trunk_link"}, 1.0),
           ({"primary", "primary_link"}, 0.75),
           ({"secondary", "secondary_link"}, 0.6),
           ({"tertiary", "tertiary_link"}, 0.5)]
OTHER_W = 0.32                                    # residential, unclassified, living_street
DISTRICTS = [("RICHMOND", 37.7795, -122.4850), ("SUNSET", 37.7525, -122.4930), ("PRESIDIO", 37.7990, -122.4660),
             ("MARINA", 37.8035, -122.4370), ("DOWNTOWN", 37.7900, -122.4060), ("MISSION", 37.7600, -122.4150),
             ("TWIN PEAKS", 37.7530, -122.4470), ("BAYVIEW", 37.7300, -122.3900), ("EXCELSIOR", 37.7235, -122.4300)]


def merc(lat, lon):
    R = 6378137.0
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_city_neatfix5c")
    ap.add_argument("--out", default="results/maps/network_fix5c.jpg")
    ap.add_argument("--zoom", type=int, default=15)
    ap.add_argument("--width", type=float, default=7.5, help="figure width in inches")
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--scale-km", type=float, default=1)
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--line-width", type=float, default=0.4, help="one width (pt) for all links; 0 = width by OSM class")
    ap.add_argument("--source", default="esri", choices=["esri", "osm"])
    ap.add_argument("--fade", type=float, default=0.6, help="basemap contrast kept (1 = tiles as served, 0 = white)")
    a = ap.parse_args()
    ddir = os.path.join(HERE, a.data)
    info = json.load(open(os.path.join(ddir, "prep_info.json")))
    net_path = info["params"]["network"]
    net_path = net_path if os.path.isabs(net_path) else os.path.join(PROJ, net_path)
    links = pd.read_csv(os.path.join(ddir, "links.csv"))
    e = gpd.read_file(net_path, layer="edges").set_index("edge_id").loc[links.edge_id.values]
    lat_c = float(e.total_bounds[[1, 3]].mean())
    g = e.to_crs(3857).geometry.values
    lines = [np.asarray(gm.coords)[:, :2] for gm in g]
    cxy = np.concatenate(lines)
    pad = 450
    X0, X1, Y0, Y1 = cxy[:, 0].min() - pad, cxy[:, 0].max() + pad, cxy[:, 1].min() - pad, cxy[:, 1].max() + pad

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8})
    fig = plt.figure(figsize=(a.width, a.width * (Y1 - Y0) / (X1 - X0)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")
    im, iext = basemap(X0, X1, Y0, Y1, a.zoom, a.source, os.path.join(HERE, "results", "maps", "tiles"))
    im = (255 - (255 - im.astype(float)) * a.fade).astype(np.uint8)       # lighter, like the CARTO light map
    ax.imshow(im, extent=iext, origin="upper", interpolation="lanczos", zorder=0)

    hw = links.highway.values
    width = np.full(len(links), a.line_width if a.line_width > 0 else OTHER_W)
    for cls, w in (CLASS_W if a.line_width <= 0 else []):
        width[np.isin(hw, list(cls))] = w
    order = np.argsort(width, kind="stable")                                 # arterials drawn on top
    ax.add_collection(LineCollection([lines[i] for i in order], colors=BLUE, linewidths=width[order],
                                     capstyle="round", joinstyle="round", zorder=3))
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)

    if not a.no_labels:
        halo = [pe.withStroke(linewidth=2.5, foreground="white")]
        for name, lat, lon in DISTRICTS:
            x, y = merc(lat, lon)
            ax.text(x, y, name, ha="center", va="center", fontsize=11, fontweight="bold", color=LABEL, alpha=0.95,
                    zorder=5, path_effects=halo)

    # scale bar (ground distance: Web Mercator stretches by 1/cos(lat)) + attribution, bottom left
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    Lm = a.scale_km * 1000 / math.cos(math.radians(lat_c))
    bx, by = X0 + 0.035 * (X1 - X0), Y0 + 0.05 * (Y1 - Y0)
    tick = 0.007 * (Y1 - Y0)
    ax.plot([bx, bx, bx + Lm, bx + Lm], [by + tick, by, by, by + tick], color=INK, lw=1.3, zorder=20,
            solid_capstyle="butt", path_effects=[pe.withStroke(linewidth=3.2, foreground="white")])
    ax.text(bx + Lm / 2, by + 1.5 * tick, f"{a.scale_km:g} km", ha="center", va="bottom", fontsize=9, color=INK,
            zorder=21, path_effects=halo)
    ax.text(X0 + 0.012 * (X1 - X0), Y0 + 0.012 * (Y1 - Y0), dcm.SOURCES[a.source][2], ha="left", va="bottom",
            fontsize=6.5, color=INK2, zorder=21, path_effects=halo)
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=a.dpi, pil_kwargs={"quality": 95, "subsampling": 0} if out.lower().endswith((".jpg", ".jpeg")) else None)
    print("saved", out, f"({a.width:.1f} x {a.width * (Y1 - Y0) / (X1 - X0):.1f} in, {a.dpi} dpi)")
    print(pd.Series(width).value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()

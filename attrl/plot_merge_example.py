"""Paper figure: one junction before (OSM) and after junction consolidation (final network fix5c).

Left: the OSM network (sf_drive_car_merged), nodes in black, the short links inside the junction highlighted.
Right: fix5c, where those nodes are one node. Link geometry and length are NOT changed by the consolidation; for
readability the end of every link is drawn to the node it belongs to (display only).
Run:  python attrl/plot_merge_example.py --node 11962 [--r 50]   (3rd St / Thornton Ave / Thomas Ave)
      python attrl/plot_merge_example.py --preview 511,6383,1330 --out <png>   (several candidates, small)
"""
import argparse, os, sys
import numpy as np, geopandas as gpd, shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(os.path.dirname(HERE), "roadnet", "data")
NETS = {"orig": "sf_drive_car_merged.gpkg", "fix5c": "sf_drive_car_neatfix5c.gpkg"}
C_TWO, C_ONE, C_HL, C_NODE, INK = "#7a7a7a", "#e07b00", "#2a78d6", "#111111", "#0b0b0b"


def load(net, x, y, r):
    t = gpd.GeoSeries(gpd.points_from_xy([x], [y]), crs=32610).to_crs(4326).iloc[0]
    d = r / 111000 * 2.5
    E = gpd.read_file(os.path.join(RD, NETS[net]), layer="edges", bbox=(t.x - d * 1.3, t.y - d, t.x + d * 1.3, t.y + d))
    N = gpd.read_file(os.path.join(RD, NETS[net]), layer="nodes", bbox=(t.x - d * 1.6, t.y - d * 1.3, t.x + d * 1.6, t.y + d * 1.3))
    E, N = E.to_crs(32610), N.to_crs(32610)
    return E, dict(zip(N.osmid.astype(np.int64), zip(N.geometry.x, N.geometry.y)))


def oneway(E):
    """two-way = a reverse link on the same geometry (midpoints < 3 m apart)"""
    mid = {}
    for u, v, g in zip(E.u, E.v, E.geometry.values):
        mid.setdefault((u, v), []).append(g.interpolate(0.5, normalized=True))
    return np.array([not any(g.interpolate(0.5, normalized=True).distance(m) < 3 for m in mid.get((v, u), []))
                     for u, v, g in zip(E.u, E.v, E.geometry.values)])


def draw(ax, net, x, y, r, snap, inner=None, fs=16):
    E, NXY = load(net, x, y, r)
    view = shapely.box(x - r, y - r, x + r, y + r)
    E = E[E.intersects(view.buffer(r * 0.3))]
    ow = oneway(E)
    nodes = set()
    for (u, v, g, o, eid) in sorted(zip(E.u.astype(np.int64), E.v.astype(np.int64), E.geometry.values, ow, E.edge_id),
                                    key=lambda t: t[3]):
        c = np.asarray(g.coords)[:, :2].copy()
        if snap:                                            # display only: draw the link to its (merged) node
            c[0], c[-1] = NXY.get(u, c[0]), NXY.get(v, c[-1])
        nodes.update([tuple(np.round(c[0], 2)), tuple(np.round(c[-1], 2))])
        hl = inner is not None and eid in inner
        col, lw, z = (C_HL, 5, 4) if hl else ((C_ONE, 2.2, 2) if o else (C_TWO, 2.2, 1))
        ax.plot(c[:, 0], c[:, 1], "-", color=col, lw=lw, zorder=z, solid_capstyle="round", alpha=0.85 if hl else 1)
        if o and not hl:                                    # arrow on the visible part, away from the junction
            L = shapely.LineString(c)
            vis = L.intersection(shapely.box(x - 0.85 * r, y - 0.85 * r, x + 0.85 * r, y + 0.85 * r))
            if not vis.is_empty and vis.length > 12:
                parts = list(getattr(vis, "geoms", [vis]))
                q = max(parts, key=lambda g: g.length)
                pts = [q.interpolate(f, normalized=True) for f in np.linspace(0.15, 0.85, 15)]
                d = [np.hypot(pt.x - x, pt.y - y) for pt in pts]
                m = L.project(pts[int(np.argmin(np.abs(np.array(d) - 0.6 * r)))])
                p0 = np.asarray(L.interpolate(m - 3).coords[0]); p1 = np.asarray(L.interpolate(m + 3).coords[0])
                ax.annotate("", xy=p1, xytext=p0, zorder=z + 1,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=18))
    P = np.array([p for p in nodes if abs(p[0] - x) <= r and abs(p[1] - y) <= r])
    if len(P):
        ax.scatter(P[:, 0], P[:, 1], s=50, color=C_NODE, zorder=6, edgecolors="white", linewidths=0.8)
    ax.set_xlim(x - r, x + r); ax.set_ylim(y - r, y + r); ax.set_aspect("equal"); ax.set_axis_off()
    return E, len(P)


def inner_links(x, y, r_join=30, max_len=25):
    """OSM links inside the junction: both ends within r_join m of the merged node, shorter than max_len m"""
    E, NXY = load("orig", x, y, 60)
    out = set()
    for u, v, g, eid in zip(E.u.astype(np.int64), E.v.astype(np.int64), E.geometry.values, E.edge_id):
        a, b = np.asarray(g.coords[0]), np.asarray(g.coords[-1])
        if g.length < max_len and np.hypot(*(a - [x, y])) < r_join and np.hypot(*(b - [x, y])) < r_join:
            out.add(eid)
    return out


def node_xy(nid):
    N = gpd.read_file(os.path.join(RD, NETS["fix5c"]), layer="nodes").to_crs(32610)
    g = N[N.osmid.astype(np.int64) == nid].geometry.iloc[0]
    return g.x, g.y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", type=int, default=11962, help="fix5c node id of the merged junction")
    ap.add_argument("--r", type=float, default=50)
    ap.add_argument("--preview", default="")
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "maps", "merge_example.jpg"))
    a = ap.parse_args()
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})
    if a.preview:
        ids = [int(s) for s in a.preview.split(",")]
        fig, axs = plt.subplots(len(ids), 2, figsize=(8, 4 * len(ids)))
        for row, nid in zip(np.atleast_2d(axs), ids):
            x, y = node_xy(nid)
            _, n0 = draw(row[0], "orig", x, y, a.r, False, inner_links(x, y))
            _, n1 = draw(row[1], "fix5c", x, y, a.r, True)
            row[0].set_title(f"{nid} OSM ({n0} nodes)"); row[1].set_title(f"fix5c ({n1} nodes)")
        fig.savefig(a.out, dpi=80); print("saved", a.out); return
    x, y = node_xy(a.node)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.14, wspace=0.06)
    draw(axs[0], "orig", x, y, a.r, False)
    draw(axs[1], "fix5c", x, y, a.r, True)
    axs[0].set_title("(a) OSM", loc="left", fontsize=18, color=INK)
    axs[1].set_title("(b) Processed network", loc="left", fontsize=18, color=INK)
    for ax in axs:                                           # 20 m scale bar, lower left
        bx, by = x - a.r * 0.9, y - a.r * 0.9
        ax.plot([bx, bx, bx + 20, bx + 20], [by + 2, by, by, by + 2], color=INK, lw=2, zorder=10)
        ax.text(bx + 10, by + 3, "20 m", ha="center", va="bottom", fontsize=13, color=INK)
    hand = [Line2D([], [], color=C_TWO, lw=2.6), Line2D([], [], color=C_ONE, lw=2.6, marker=">", ms=9),
            Line2D([], [], ls="", marker="o", ms=9, color=C_NODE, mec="white")]
    fig.legend(hand, ["Two-way link", "One-way link", "Node"], loc="lower center",
               ncol=3, frameon=False, fontsize=14, labelcolor=INK, handlelength=2.2, columnspacing=1.8)
    fig.savefig(a.out, dpi=a.dpi, **({"pil_kwargs": {"quality": 95, "subsampling": 0}} if a.out.endswith(".jpg") else {}))
    print("saved", a.out)


if __name__ == "__main__":
    main()

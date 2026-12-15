"""Intersection cross-effect figure for the SF paper (after Figs. 'weightmap' + 'matrixcompare' of the earlier paper):
  (1) map of one junction with its outgoing links highlighted in red and labelled with their link IDs;
  (2) side-by-side heatmaps of the first-layer weight submatrices theta^{r,0} (Res-RL) and theta^{d,0}
      (ResDGCN-RL) restricted to those outgoing links (rows = source link a', columns = target link a).
theta_{a'a} with a', a in O(n) is the intersection cross-effect between two exits of node n (both models store
these entries: every approach into n reaches every exit of n). Values are read from the sparse theta vector via
best.pt["theta_keys"] (key = a' * L + a); a missing entry would be drawn grey and reported.

Junction choice (--list prints the candidates): out-degree >= --min-out, a clean single-node junction (no incident
link shorter than --min-len m and no other node within --min-len m, so the unmerged dual-carriageway boxes of
fix5c are excluded), ranked by the number of training trips that enter one of its exits.

Run:  python plot_theta_junction.py [--node 9041] [--res runs/city_neatfix5c/resrl_lam0.01/best.pt]
          [--resdgcn runs/city_neatfix5c/resdgcn_lam0.01/best.pt] [--tag lam0.01] [--list]
Outputs: results/maps/theta_junction_map.jpg, results/maps/theta_submatrix_<tag>.jpg (400 dpi), and a csv.
"""
import argparse, json, math, os
import numpy as np, pandas as pd, geopandas as gpd, torch as t
import rcm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
import draw_city_map as dcm
from draw_city_map import basemap, HERE, PROJ

RED, BLUE, INK, INK2 = "#e8000b", "#2b50e3", "#0b0b0b", "#52514e"


def jpg_kw(out):
    return {"pil_kwargs": {"quality": 95, "subsampling": 0}} if out.lower().endswith((".jpg", ".jpeg")) else {}


def load_net(data):
    ddir = os.path.join(HERE, data)
    info = json.load(open(os.path.join(ddir, "prep_info.json")))
    gp = info["params"]["network"]
    gp = gp if os.path.isabs(gp) else os.path.join(PROJ, gp)
    links = pd.read_csv(os.path.join(ddir, "links.csv"))
    nodes = gpd.read_file(gp, layer="nodes").set_index("osmid")
    edges = gpd.read_file(gp, layer="edges").set_index("edge_id").loc[links.edge_id.values]
    return ddir, links, nodes, edges


def candidates(ddir, links, nodes, min_out, min_len):
    z = np.load(os.path.join(ddir, "trajs.npz"))
    seq, off, split = z["seq"], z["off"], z["split"]
    tr = np.flatnonzero(split == 0)
    nxt = np.concatenate([seq[off[i] + 1:off[i + 1]] for i in tr])          # every link entered as a next link
    use = np.bincount(nxt, minlength=len(links))
    nu = nodes.to_crs(32610)
    xy = np.c_[nu.geometry.x, nu.geometry.y]; ids = nu.index.values
    tree = cKDTree(xy)
    outs, ins = links.groupby("u").lid.apply(list), links.groupby("v").lid.apply(list)
    rows = []
    for n, O in outs.items():
        if len(O) < min_out:
            continue
        inc = np.r_[O, ins.get(n, [])].astype(int)
        p = xy[np.flatnonzero(ids == n)[0]]
        near = [j for j in tree.query_ball_point(p, min_len) if ids[j] != n]
        rows.append(dict(node=n, n_out=len(O), n_in=len(ins.get(n, [])),
                         min_incident_len=round(float(links.length_m.values[inc].min()), 1), nodes_within=len(near),
                         trips_into_exits=int(use[O].sum()), min_exit_use=int(use[O].min()),
                         streets="/".join(sorted(set(links.name.values[O].astype(str))))))
    R = pd.DataFrame(rows)
    R["clean"] = (R.min_incident_len >= min_len) & (R.nodes_within == 0)
    return R.sort_values(["clean", "trips_into_exits"], ascending=[False, False])


def theta_sub(ckpt, layer, idx, L):
    ck = t.load(ckpt, map_location="cpu", weights_only=False)
    keys = np.asarray(ck["theta_keys"]); th = ck["model"][f"theta_layers.{layer}"].numpy()
    assert (np.diff(keys) > 0).all()
    want = (np.asarray(idx)[:, None] * L + np.asarray(idx)[None, :]).ravel()
    pos = np.minimum(np.searchsorted(keys, want), len(keys) - 1)
    hit = keys[pos] == want
    S = np.where(hit, th[pos], np.nan).reshape(len(idx), len(idx))
    return S, int((~hit).sum()), ck


def bearing(line, n_xy):
    c = np.asarray(line.coords)[:, :2]
    if np.hypot(*(c[-1] - n_xy)) < np.hypot(*(c[0] - n_xy)):
        c = c[::-1]
    d = c[min(len(c) - 1, 1)] - c[0]
    return (math.degrees(math.atan2(d[0], d[1])) + 360) % 360, c


def point_along(c, dist):
    seg = np.hypot(*np.diff(c, axis=0).T); cum = np.r_[0, np.cumsum(seg)]
    dist = min(dist, cum[-1])
    i = min(np.searchsorted(cum, dist, side="right") - 1, len(seg) - 1)
    f = (dist - cum[i]) / max(seg[i], 1e-9)
    p = c[i] + f * (c[i + 1] - c[i])
    return p, (c[i + 1] - c[i]) / max(seg[i], 1e-9)


def heatmap(ax, sub, labels, title, cell_fs, tick_fs, title_fs, vmax=None):
    vmax = vmax or float(np.nanmax(np.abs(sub))) or 1.0
    im = ax.imshow(np.ma.masked_invalid(sub), cmap="bwr", vmin=-vmax, vmax=vmax)
    ax.set_title(title, fontsize=title_fs)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=tick_fs)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=tick_fs)
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            v = sub[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=cell_fs,
                        color="white" if abs(v) > 0.55 * vmax else "black")
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=cell_fs, color="#777")
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_city_neatfix5c")
    ap.add_argument("--node", type=int, default=9041, help="fix5c node id (9041 = Columbus Ave / Chestnut St / Taylor St)")
    ap.add_argument("--res", default="runs/city_neatfix5c/resrl_lam0.01/best.pt")
    ap.add_argument("--resdgcn", default="runs/city_neatfix5c/resdgcn_lam0.01/best.pt")
    ap.add_argument("--tag", default="lam0.01")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="print candidate junctions and exit")
    ap.add_argument("--min-out", type=int, default=5)
    ap.add_argument("--min-len", type=float, default=40.0)
    ap.add_argument("--radius", type=float, default=170.0, help="half size of the map window (ground m)")
    ap.add_argument("--zoom", type=int, default=18)
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--map-out", default="results/maps/theta_junction_map.jpg")
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--separate-scale", action="store_true",
                    help="one colour scale per panel (default: one shared scale and colour bar, user 12-14)")
    ap.add_argument("--cell-fs", type=float, default=12)
    ap.add_argument("--tick-fs", type=float, default=13)
    ap.add_argument("--title-fs", type=float, default=17)
    a = ap.parse_args()
    ddir, links, nodes, edges = load_net(a.data)
    L = len(links)
    if a.list:
        R = candidates(ddir, links, nodes, a.min_out, a.min_len)
        pd.set_option("display.width", 250)
        print(R.to_string(index=False))
        return

    O = links.lid.values[links.u.values == a.node]
    assert len(O) >= 1, f"node {a.node} has no outgoing link"
    nm = nodes.to_crs(3857).loc[a.node].geometry
    nxy = np.array([nm.x, nm.y])
    g3857 = edges.to_crs(3857).geometry.values
    info = []
    for lid in O:
        b, c = bearing(g3857[lid], nxy)
        info.append((b, int(lid), c))
    info.sort()
    idx = sorted(i for _, i, _ in info)                 # rows/columns in ascending link ID (as the earlier paper)
    labels = [str(i) for i in idx]
    print("node", a.node, "outgoing links (clockwise from north):",
          ", ".join(f"{i} {links.name.values[i]} ({b:.0f} deg)" for b, i, _ in info))

    # ---------- heatmaps
    res, miss_r, ck_r = theta_sub(os.path.join(HERE, a.res), a.layer, idx, L)
    dg, miss_d, ck_d = theta_sub(os.path.join(HERE, a.resdgcn), a.layer, idx, L)
    print(f"missing entries: Res-RL {miss_r}, ResDGCN-RL {miss_d}")
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})
    fs = dict(cell_fs=a.cell_fs, tick_fs=a.tick_fs, title_fs=a.title_fs)
    if a.separate_scale:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
        for ax, S, ttl in ((axes[0], res, "Res-RL"), (axes[1], dg, "ResDGCN-RL")):
            im = heatmap(ax, S, labels, ttl, **fs)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=a.tick_fs - 2)
        fig.tight_layout()
    else:                                               # same colour = same value in both panels
        vmax = float(max(np.nanmax(np.abs(res)), np.nanmax(np.abs(dg)))) or 1.0
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), layout="constrained")
        for ax, S, ttl in ((axes[0], res, "Res-RL"), (axes[1], dg, "ResDGCN-RL")):
            im = heatmap(ax, S, labels, ttl, vmax=vmax, **fs)
        fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02).ax.tick_params(labelsize=a.tick_fs - 2)
    out = os.path.join(HERE, f"results/maps/theta_submatrix_{a.tag}.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight", **jpg_kw(out)); plt.close(fig)
    print("saved", out)
    same = np.sign(res) == np.sign(dg)
    off = ~np.eye(len(idx), dtype=bool)
    print(f"same sign: {int(same.sum())}/{same.size} (off-diagonal {int(same[off].sum())}/{int(off.sum())}); "
          f"|theta| max Res-RL {np.nanmax(abs(res)):.4f}, ResDGCN-RL {np.nanmax(abs(dg)):.4f}; "
          f"ResDGCN alpha/beta/gamma = {[round(x, 3) for x in rcm.abg_from_state(ck_d['model'])]}")
    rows = [dict(row_link=idx[i], col_link=idx[j], res_rl=res[i, j], resdgcn_rl=dg[i, j])
            for i in range(len(idx)) for j in range(len(idx))]
    pd.DataFrame(rows).to_csv(out.replace(".jpg", ".csv"), index=False)

    if a.no_map:
        return
    # ---------- map
    lat = float(nodes.loc[a.node].geometry.y)
    k = 1 / math.cos(math.radians(lat))                       # Web Mercator metres per ground metre
    r = a.radius * k
    X0, X1, Y0, Y1 = nxy[0] - r, nxy[0] + r, nxy[1] - r, nxy[1] + r
    fig = plt.figure(figsize=(5, 5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")
    im, ext = basemap(X0, X1, Y0, Y1, a.zoom, "osm", os.path.join(HERE, "results", "maps", "tiles"))
    ax.imshow(im, extent=ext, origin="upper", interpolation="lanczos", zorder=0)
    box = np.array([[X0, Y0], [X1, Y1]])
    near = [i for i, gm in enumerate(g3857) if gm.intersects(__import__("shapely").geometry.box(X0 - r, Y0 - r, X1 + r, Y1 + r))]
    others = [np.asarray(g3857[i].coords)[:, :2] for i in near if i not in set(idx)]
    ax.add_collection(LineCollection(others, colors=BLUE, linewidths=1.1, capstyle="round", zorder=2))
    ax.add_collection(LineCollection([c for _, _, c in info], colors=RED, linewidths=2.8, capstyle="round", zorder=3))
    halo = [pe.withStroke(linewidth=3.0, foreground="white")]
    for b, lid, c in info:
        ln = np.hypot(*np.diff(c, axis=0).T).sum()
        p, d = point_along(c, min(0.6 * ln, 0.62 * r))
        q, dq = point_along(c, min(0.3 * ln, 0.32 * r))
        ax.annotate("", xy=q + dq * 0.06 * r, xytext=q - dq * 0.06 * r, zorder=4,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=RED, lw=0, shrinkA=0, shrinkB=0))
        ax.text(p[0], p[1], str(lid), ha="center", va="center", fontsize=11, fontweight="bold", color=INK,
                zorder=6, path_effects=halo)
    ax.plot(*nxy, "o", ms=5, mfc="white", mec=INK, mew=1.2, zorder=5)
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
    Lm = 50 * k; bx, by = X0 + 0.05 * (X1 - X0), Y0 + 0.07 * (Y1 - Y0); tick = 0.012 * (Y1 - Y0)
    ax.plot([bx, bx, bx + Lm, bx + Lm], [by + tick, by, by, by + tick], color=INK, lw=1.4, zorder=20,
            solid_capstyle="butt", path_effects=[pe.withStroke(linewidth=3.4, foreground="white")])
    ax.text(bx + Lm / 2, by + 1.6 * tick, "50 m", ha="center", va="bottom", fontsize=10, color=INK, zorder=21,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    ax.text(X0 + 0.015 * (X1 - X0), Y0 + 0.012 * (Y1 - Y0), dcm.SOURCES["osm"][2], ha="left", va="bottom",
            fontsize=7, color=INK2, zorder=21, path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    out = os.path.join(HERE, a.map_out)
    fig.savefig(out, dpi=a.dpi, **jpg_kw(out)); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()

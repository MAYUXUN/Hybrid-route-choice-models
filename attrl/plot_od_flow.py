"""Expected link flow (4 panels) and most-probable-route figures for one link pair s -> d, after Figs. 14-15 of the
earlier paper (PD-100 viz_flow.py / viz_flow_panels.py / viz_path.py), on data_city_neatfix5c.

Definitions (identical to PD-100):
  expected flow   unit demand on link s, each step drawn from the model's P^d(a|k) = M[k,a] z_d[a] / z_d[k] with d
                  absorbing; F = expected visits of every link, y = (I - P^d)^{-T} e_s (sparse LU), at one date x hour
  real flow       every trip (train + val + test, any date / hour) that passes s and later d, cut to the stretch
                  s .. first d after s; F = number of times each link appears in those stretches
  colour          log(1 + 10000 * F / sum(F))  (PD-100 flow_to_val), one colour scale shared by the 4 panels
  greedy route    from s always the successor with the largest P^d(a|k), never revisiting a link, until d
                  (PD-100 most_likely_path);  most frequent trajectory = most common observed stretch s .. d

--search lists link pairs (pass-through trips, stretch >= --min-links links) with the observed route split and
whether each model's greedy route equals the most frequent trajectory, at the chosen date x hour.

Run:  python plot_od_flow.py --search
      python plot_od_flow.py --s 1234 --d 5678
Outputs: results/maps/flow_{obs,rl,resrl,resdgcn}_s<s>_d<d>.jpg, flow_panels_s<s>_d<d>.jpg (2x2 preview),
         path_s<s>_d<d>.jpg  (400 dpi)
"""
import argparse, math, os
from collections import Counter
import numpy as np, pandas as pd, geopandas as gpd, torch as t
import scipy.sparse as sp, scipy.sparse.linalg as spl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import rcm
from train import build, load_model_state
import draw_network_fix5c as dnf                       # registers the Esri light grey source
import draw_city_map as dcm
from draw_city_map import basemap, HERE, PROJ

INK, INK2, LABEL = "#0b0b0b", "#52514e", "#8a8f99"
PLACES = [("DOWNTOWN", 37.7880, -122.4075), ("FINANCIAL DISTRICT", 37.7946, -122.3999), ("CHINATOWN", 37.7941, -122.4078),
          ("NORTH BEACH", 37.8061, -122.4103), ("RUSSIAN HILL", 37.8011, -122.4194), ("NOB HILL", 37.7930, -122.4161),
          ("TENDERLOIN", 37.7840, -122.4140), ("SOMA", 37.7785, -122.4056), ("MISSION BAY", 37.7706, -122.3910),
          ("HAYES VALLEY", 37.7735, -122.4245), ("WESTERN ADDITION", 37.7810, -122.4330),
          ("PACIFIC HEIGHTS", 37.7925, -122.4382), ("MARINA", 37.8035, -122.4370), ("PRESIDIO", 37.7990, -122.4660),
          ("RICHMOND", 37.7795, -122.4850), ("HAIGHT-ASHBURY", 37.7692, -122.4481), ("CASTRO", 37.7609, -122.4350),
          ("MISSION", 37.7600, -122.4150), ("POTRERO HILL", 37.7605, -122.4010), ("NOE VALLEY", 37.7502, -122.4337),
          ("TWIN PEAKS", 37.7530, -122.4470), ("SUNSET", 37.7525, -122.4930), ("BERNAL HEIGHTS", 37.7389, -122.4152),
          ("BAYVIEW", 37.7300, -122.3900), ("EXCELSIOR", 37.7235, -122.4300), ("GLEN PARK", 37.7340, -122.4330)]


class A_:
    pass


def jpg_kw(out):
    return {"pil_kwargs": {"quality": 95, "subsampling": 0}} if out.lower().endswith((".jpg", ".jpeg")) else {}


def load_model(run, data):
    ck = t.load(os.path.join(HERE, "runs", run, "best.pt"), map_location="cpu", weights_only=False)
    args = A_(); args.__dict__.update(ck["args"])
    m = build(args, data); load_model_state(m, ck["model"]); m.eval()
    return m


@t.no_grad()
def value(model, data, di, h, dests):
    u = model.utility(di, h).double().numpy()
    Mv = np.exp(u)
    _, X = rcm.solve_dest(t.tensor(u), data, np.asarray(dests))
    return Mv, X


def step_probs(Mv, z, data, d):
    zk, za = z[data.k], z[data.a]
    P = np.where(zk > 0, Mv * za / np.where(zk > 0, zk, 1.0), 0.0)
    P[data.k == d] = 0.0                                                    # d absorbing
    return P


def greedy(P, data, tstart, s, d, max_steps=400):
    path, cur, seen = [s], s, {s}
    for _ in range(max_steps):
        if cur == d:
            break
        s0, s1 = tstart[cur], tstart[cur + 1]
        if s1 == s0:
            break
        j = s0 + int(np.argmax(P[s0:s1]))
        nxt = int(data.a[j])
        if P[j] <= 0 or nxt in seen:
            break
        path.append(nxt); seen.add(nxt); cur = nxt
    return path


def most_probable(Mv, data, s, d):
    """Route with the highest choice probability P(path) = exp(sum u) / z_s (user 12-14; replaces the greedy
    step-by-step route, which is not the most probable route in general): shortest path from s to d with
    cost -u[k,a] >= 0 (all utilities are <= 0), d absorbing."""
    from scipy.sparse.csgraph import dijkstra
    keep = data.k != d
    cost = -np.log(np.maximum(Mv[keep], 1e-300)) + 1e-12
    G = sp.csr_matrix((cost, (data.k[keep], data.a[keep])), shape=(data.L, data.L))
    dist, pred = dijkstra(G, indices=s, return_predecessors=True)
    if not np.isfinite(dist[d]):
        return [s]
    path = [d]
    while path[-1] != s:
        path.append(int(pred[path[-1]]))
    return path[::-1]


def path_logp(P, data, path):
    keys = data.k * data.L + data.a
    tau = np.searchsorted(keys, np.array(path[:-1]) * data.L + np.array(path[1:]))
    return float(np.log(np.maximum(P[tau], 1e-300)).sum())


def expected_flow(P, data, s):
    L = data.L
    A = (sp.identity(L, format="csc") - sp.csc_matrix((P, (data.k, data.a)), shape=(L, L))).T.tocsc()
    e = np.zeros(L); e[s] = 1.0
    return np.maximum(spl.splu(A, permc_spec="COLAMD").solve(e), 0.0)


def stretches(data, s, d):
    """observed stretches s .. first d after s (all splits, all dates / hours)."""
    ps = np.flatnonzero(data.seq == s); pd_ = np.flatnonzero(data.seq == d)
    ts, td = np.searchsorted(data.off, ps, "right") - 1, np.searchsorted(data.off, pd_, "right") - 1
    first_s = {}
    for p, tr in zip(ps, ts):
        first_s.setdefault(int(tr), int(p))
    out = []
    for p, tr in zip(pd_, td):
        i = first_s.get(int(tr))
        if i is not None and p > i and (not out or out[-1][0] != tr):
            out.append((int(tr), data.seq[i:p + 1].tolist()))
    return [x for _, x in out]


def search(a, data, links, models, di, h):
    tstart = np.searchsorted(data.k, np.arange(data.L + 1))
    n_tr = len(data.off) - 1
    trip_of = np.repeat(np.arange(n_tr), np.diff(data.off))
    uniq = np.unique(trip_of * data.L + data.seq)
    cnt = np.bincount(uniq % data.L, minlength=data.L)
    cand = np.zeros(data.L, bool); cand[np.argsort(-cnt)[:a.top_links]] = True
    pos = np.flatnonzero(cand[data.seq])
    pairs = Counter()
    for tr, grp in pd.Series(pos).groupby(trip_of[pos]):
        p = grp.values; seen = {}
        for q in p:
            seen.setdefault(int(data.seq[q]), int(q))
        items = sorted(seen.items(), key=lambda x: x[1])
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[j][1] - items[i][1] >= a.min_links - 1:
                    pairs[(items[i][0], items[j][0])] += 1
    top = [(k, v) for k, v in pairs.most_common(a.top_pairs) if v >= a.min_trips]
    print(f"{len(pairs):,} pairs, {len(top)} with >= {a.min_trips} trips")
    nm_ = links.name.values.astype(str)
    top = [(k, v) for k, v in top if nm_[k[0]] != nm_[k[1]]]                 # route has to turn somewhere
    stats = {}
    for (s, d), n in top:
        st = Counter(tuple(x) for x in stretches(data, s, d))
        best, nb = st.most_common(1)[0]
        if nb / sum(st.values()) <= a.max_share and len(st) >= 3:
            stats[(s, d)] = (st, best, nb)
    top = [(k, v) for k, v in top if k in stats][:a.max_eval]
    print(f"{len(top)} pairs on different streets with top-route share <= {a.max_share} and >= 3 routes "
          f"(evaluated: at most --max-eval {a.max_eval}, most trips first)")
    dests = sorted({d for (s, d), _ in top})
    sol = {nm: value(m, data, di, h, dests) for nm, m in models.items()}
    col = {d: j for j, d in enumerate(dests)}
    rows = []
    for (s, d), n in top:
        st, best, nb = stats[(s, d)]
        r = dict(s=s, d=d, trips=sum(st.values()), routes=len(st), top_share=round(nb / sum(st.values()), 3),
                 links=len(best), s_name=links.name.values[s], d_name=links.name.values[d])
        for nm, (Mv, X) in sol.items():
            P = step_probs(Mv, X[:, col[d]], data, d)
            g = most_probable(Mv, data, s, d)
            r[f"{nm}_eq"] = int(tuple(g) == best)
            r[f"{nm}_p_top"] = round(math.exp(path_logp(P, data, list(best))), 3)
        rows.append(r)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    sel = R[(R.rl_eq == 0) & (R.resrl_eq == 1) & (R.resdgcn_eq == 1)]
    print(f"\nall {len(R)} pairs: greedy = most frequent route  RL {R.rl_eq.mean():.2f}  Res-RL {R.resrl_eq.mean():.2f}  "
          f"ResDGCN-RL {R.resdgcn_eq.mean():.2f}")
    print("\npairs where RL misses and both residual models hit the most frequent trajectory:")
    print(sel.sort_values("trips", ascending=False).head(40).to_string(index=False))
    print("\nall pairs (most trips first):")
    print(R.sort_values("trips", ascending=False).head(30).to_string(index=False))
    R.to_csv(os.path.join(HERE, "results", "maps", f"od_flow_search_d{di}_h{h}.csv"), index=False)


def draw_panel(ax, im, ext, segs, val, vmax, gray, cmap, vmin_draw=0.1):
    ax.imshow(im, extent=ext, origin="upper", interpolation="lanczos", zorder=0)
    ax.add_collection(LineCollection(gray, colors="#7d7d7d", linewidths=0.45, alpha=0.35, zorder=2))
    norm = Normalize(vmin=0.0, vmax=vmax, clip=True)
    order = np.argsort(val)
    nz = [i for i in order if val[i] >= vmin_draw]          # below: white on the colour scale anyway
    ax.add_collection(LineCollection([segs[i] for i in nz], colors=[cmap(norm(val[i])) for i in nz],
                                     linewidths=1.9, capstyle="round", joinstyle="round", zorder=6))
    return norm


def mark_od(ax, segs, s, d, fs=12, gap=70.0):
    """Bold O just before the start of origin link s, bold D just past the end of destination link d (user 12-14:
    plain bold letters, no marker). gap = offset along the link direction (EPSG:3857 units, ~55 m in SF)."""
    for p0, p1, lab in ((segs[s][1], segs[s][0], "O"), (segs[d][-2], segs[d][-1], "D")):
        v = np.asarray(p1, float) - np.asarray(p0, float); v = v / (np.hypot(*v) or 1.0)
        x, y = np.asarray(p1, float) + gap * v
        ax.text(x, y, lab, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=31,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])


def decorate(ax, X0, X1, Y0, Y1, lat, places=True):
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_axis_off(); ax.set_aspect("equal")
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    if places:
        for nm, la, lo in PLACES:
            x, y = dnf.merc(la, lo)
            if X0 + 0.08 * (X1 - X0) < x < X1 - 0.08 * (X1 - X0) and Y0 + 0.08 * (Y1 - Y0) < y < Y1 - 0.06 * (Y1 - Y0):
                ax.text(x, y, nm, ha="center", va="center", fontsize=8.5, fontweight="bold", color=LABEL, zorder=8,
                        path_effects=halo)
    km = 0.5 if (X1 - X0) * math.cos(math.radians(lat)) < 4000 else 1.0
    Lm = km * 1000 / math.cos(math.radians(lat))
    bx, by = X0 + 0.04 * (X1 - X0), Y0 + 0.06 * (Y1 - Y0); tick = 0.009 * (Y1 - Y0)
    ax.plot([bx, bx, bx + Lm, bx + Lm], [by + tick, by, by, by + tick], color=INK, lw=1.2, zorder=20,
            solid_capstyle="butt", path_effects=[pe.withStroke(linewidth=3.0, foreground="white")])
    ax.text(bx + Lm / 2, by + 1.5 * tick, f"{km * 1000:.0f} m" if km < 1 else "1 km", ha="center", va="bottom",
            fontsize=8, color=INK, zorder=21, path_effects=halo)
    ax.text(X0 + 0.012 * (X1 - X0), Y0 + 0.012 * (Y1 - Y0), dcm.SOURCES["esri"][2], ha="left", va="bottom",
            fontsize=5.5, color=INK2, zorder=21, path_effects=halo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_city_neatfix5c")
    ap.add_argument("--rl", default="city_neatfix5c/rl")
    ap.add_argument("--res", default="city_neatfix5c/resrl_lam0.01")
    ap.add_argument("--resdgcn", default="city_neatfix5c/resdgcn_lam0.01")
    ap.add_argument("--date", default="", help="YYYY-MM-DD (fold 0 copy); default = test weekday with most trips at --hour")
    ap.add_argument("--hour", type=int, default=18)
    ap.add_argument("--s", type=int); ap.add_argument("--d", type=int)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--min-links", type=int, default=15)
    ap.add_argument("--suffix", default="", help="appended to the output names (12-15: _s3 = alpha+beta+gamma=3 runs)")
    ap.add_argument("--min-trips", type=int, default=80)
    ap.add_argument("--max-share", type=float, default=0.85, help="search: most frequent route share at most this")
    ap.add_argument("--max-eval", type=int, default=600, help="search: model-check at most this many pairs (RAM)")
    ap.add_argument("--top-links", type=int, default=800)
    ap.add_argument("--top-pairs", type=int, default=8000)
    ap.add_argument("--zoom", type=int, default=16)
    ap.add_argument("--pad", type=float, default=0.12)
    ap.add_argument("--fmin", type=float, default=2e-3, help="links with F share >= fmin in any panel set the frame")
    ap.add_argument("--width", type=float, default=5.0)
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    import ctypes
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)                 # below normal: training runs going on
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)
    data = rcm.Data(os.path.join(HERE, a.data))
    links = pd.read_csv(os.path.join(HERE, a.data, "links.csv"))
    # date: test weekday with the most trips at the hour (fold-0 copy of the TT array)
    nd = len(data.dates) // 2
    if a.date:
        di = data.dates.index(a.date)
    else:
        te = (data.split == 2) & (data.hour == a.hour)
        di = int(np.bincount(data.date_idx[te] % nd, minlength=nd).argmax())
    print(f"model features at {data.dates[di]} {a.hour}:00 (date index {di})")
    models = {"rl": load_model(a.rl, data), "resrl": load_model(a.res, data), "resdgcn": load_model(a.resdgcn, data)}
    if a.search:
        search(a, data, links, models, di, a.hour)
        return
    s, d = a.s, a.d
    tstart = np.searchsorted(data.k, np.arange(data.L + 1))
    obs = stretches(data, s, d)
    st = Counter(tuple(x) for x in obs)
    top, ntop = st.most_common(1)[0]
    f_obs = np.bincount(np.concatenate(obs), minlength=data.L).astype(float)
    print(f"s {s} ({links.name.values[s]}) -> d {d} ({links.name.values[d]}): {len(obs)} trips, {len(st)} routes, "
          f"most frequent {ntop} ({ntop / len(obs):.1%}), {len(top)} links")
    flows, paths = {"obs": f_obs}, {}
    for nm, m in models.items():
        Mv, X = value(m, data, di, a.hour, [d])
        P = step_probs(Mv, X[:, 0], data, d)
        flows[nm] = expected_flow(P, data, s)
        paths[nm] = most_probable(Mv, data, s, d)
        print(f"  {nm:8s} P(most frequent route) {math.exp(path_logp(P, data, list(top))):.3f} | most probable route "
              f"{'= most frequent' if tuple(paths[nm]) == top else 'differs'} ({len(paths[nm])} links, "
              f"P {math.exp(path_logp(P, data, paths[nm])):.3f}) | expected visits of d {flows[nm][d]:.3f}")
    vals = {k: np.log1p(f / f.sum() * 10000.0) for k, f in flows.items()}
    vmax = max(float(v.max()) for v in vals.values())

    # geometry (Web Mercator)
    import json
    info = json.load(open(os.path.join(HERE, a.data, "prep_info.json")))
    gp = info["params"]["network"]; gp = gp if os.path.isabs(gp) else os.path.join(PROJ, gp)
    e = gpd.read_file(gp, layer="edges").set_index("edge_id").loc[links.edge_id.values].to_crs(3857)
    segs = [np.asarray(g.coords)[:, :2] for g in e.geometry.values]
    frame = np.unique(np.concatenate([np.flatnonzero(f / f.sum() >= a.fmin) for f in flows.values()] + [list(top)]
                                     + [p for p in paths.values()]))
    pts = np.concatenate([segs[i] for i in frame])
    X0, Y0 = pts.min(0); X1, Y1 = pts.max(0)
    w, hgt = X1 - X0, Y1 - Y0
    side = max(w, hgt) * (1 + 2 * a.pad)
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    W_, H_ = max(w * (1 + 2 * a.pad), 0.75 * side), max(hgt * (1 + 2 * a.pad), 0.75 * side)
    X0, X1, Y0, Y1 = cx - W_ / 2, cx + W_ / 2, cy - H_ / 2, cy + H_ / 2
    lat = float(gpd.GeoSeries(gpd.points_from_xy([cx], [cy]), crs=3857).to_crs(4326).y[0])
    im, ext = basemap(X0, X1, Y0, Y1, a.zoom, "esri", os.path.join(HERE, "results", "maps", "tiles"))
    im = (255 - (255 - im.astype(float)) * 0.6).astype(np.uint8)
    inwin = [i for i in range(data.L) if (segs[i][:, 0].max() > X0 and segs[i][:, 0].min() < X1
                                          and segs[i][:, 1].max() > Y0 and segs[i][:, 1].min() < Y1)]
    gray = [segs[i] for i in inwin]
    cmap = plt.get_cmap("Reds")
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})
    titles = {"obs": "(a) Real distribution", "rl": "(b) RL", "resrl": "(c) Res-RL", "resdgcn": "(d) ResDGCN-RL"}
    tag = f"s{s}_d{d}{a.suffix}"
    out_dir = os.path.join(HERE, "results", "maps")
    figh = a.width * (Y1 - Y0) / (X1 - X0)
    for k in ("obs", "rl", "resrl", "resdgcn"):
        fig = plt.figure(figsize=(a.width * 1.16, figh))
        ax = fig.add_axes([0, 0, 1 / 1.16, 1])
        norm = draw_panel(ax, im, ext, segs, vals[k], vmax, gray, cmap)
        decorate(ax, X0, X1, Y0, Y1, lat); mark_od(ax, segs, s, d)
        cax = fig.add_axes([1 / 1.16 + 0.02, 0.08, 0.035, 0.84])
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.set_label(r"$\log(1 + F \times 10000)$", fontsize=10); cb.ax.tick_params(labelsize=8)
        out = os.path.join(out_dir, f"flow_{k}_{tag}.jpg")
        fig.savefig(out, dpi=a.dpi, **jpg_kw(out)); plt.close(fig)
        print("saved", out)
    fig, axes = plt.subplots(2, 2, figsize=(2 * a.width, 2 * figh + 0.6))
    for ax, k in zip(axes.ravel(), ("obs", "rl", "resrl", "resdgcn")):
        norm = draw_panel(ax, im, ext, segs, vals[k], vmax, gray, cmap)
        decorate(ax, X0, X1, Y0, Y1, lat); mark_od(ax, segs, s, d); ax.set_title(titles[k], fontsize=12)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, fraction=0.025, pad=0.01).set_label(
        r"$\log(1 + F \times 10000)$", fontsize=11)
    out = os.path.join(out_dir, f"flow_panels_{tag}.jpg")
    fig.savefig(out, dpi=200, bbox_inches="tight", **jpg_kw(out)); plt.close(fig)
    print("saved", out)

    # most probable routes
    fig = plt.figure(figsize=(a.width, figh)); ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im, extent=ext, origin="upper", interpolation="lanczos", zorder=0)
    ax.add_collection(LineCollection(gray, colors="#7d7d7d", linewidths=0.45, alpha=0.35, zorder=2))
    red_set = [nm for nm in ("resrl", "resdgcn") if tuple(paths[nm]) == top]
    handles = []
    rl_col, red_col = "#1f3fff", "#ff1a1a"
    ax.add_collection(LineCollection([segs[i] for i in paths["rl"]], colors=rl_col, linewidths=3.0, zorder=6,
                                     capstyle="round", joinstyle="round"))
    ax.add_collection(LineCollection([segs[i] for i in top], colors=red_col, linewidths=1.5, zorder=7,
                                     capstyle="round", joinstyle="round"))
    def setting(run):                                   # "(M=2, λ=0.01)" from the run's own training arguments
        ck = t.load(os.path.join(HERE, "runs", run, "best.pt"), map_location="cpu", weights_only=False)
        return f" (M={ck['args']['res_m']}, \u03bb={ck['args']['lambda_ei']:g})"
    names = {"resrl": "Res-RL" + setting(a.res), "resdgcn": "ResDGCN-RL" + setting(a.resdgcn)}
    red_lab = "The most frequent trajectory" + (
        " and the route with the highest predicted\nchoice probability by " + " and ".join(names[n] for n in red_set)
        if red_set else "")
    handles.append(Line2D([0], [0], color=red_col, lw=1.5, label=red_lab))
    handles.append(Line2D([0], [0], color=rl_col, lw=3.0, label="The route with the highest predicted choice probability by RL"))
    for nm, col in (("resrl", "#ff9f1c"), ("resdgcn", "#2ca02c")):
        if nm not in red_set:
            ax.add_collection(LineCollection([segs[i] for i in paths[nm]], colors=col, linewidths=1.2, zorder=8,
                                             linestyles="--"))
            handles.append(Line2D([0], [0], color=col, lw=1.2, ls="--",
                                  label=f"The route with the highest predicted choice probability by {names[nm]}"))
    decorate(ax, X0, X1, Y0, Y1, lat); mark_od(ax, segs, s, d)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), fontsize=8, framealpha=0.9,
              handlelength=2.2, borderaxespad=0.0)
    out = os.path.join(out_dir, f"path_{tag}.jpg")
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight", pad_inches=0.03, **jpg_kw(out)); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()

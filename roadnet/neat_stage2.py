"""Stage 2: a directed route-choice network from the neatnet output (stage 1).

neatnet returns an undirected, morphological network. Route choice needs directed links, one-way streets,
movement (turn) restrictions and intact freeway interchanges, so they are rebuilt from the original directed
network (sf_drive_car_merged):

 1. keep points: original nodes where a freeway / ramp (not simplified) meets a street ('anchors') and street nodes
    where the direction pattern changes (two-way <-> one-way, or head-to-head one-ways), which neatnet's removal of
    degree-2 nodes would merge away. Each is snapped to a simplified node within --snap m (anchors) / --dir-snap m,
    or the nearest simplified line is split there.
 2. directions: every original directed street edge is sampled every --step m; each sample is projected on the
    nearest simplified line within --maxd m; consecutive samples on the same line give the direction of travel along
    that line (accepted when the projected distance moved is >= half the distance moved along the original edge,
    i.e. the edge runs along the line, not across it). A direction is open if some original edge has its main
    evidence on that line in that direction (plus the better-supported direction). Both carriageways of a dual
    carriageway map onto one centreline, which becomes two-way; one-way streets stay one-way. Lines with no evidence
    (rare) are made two-way and flagged.
    (0. before all this, line ends within --node-tol m of another line are joined to it; with --near-miss-cluster
    all line ends at that point move together. 0b. --join-dangling G: a line end that touches nothing but sits on
    an original junction (original node within 5 m with >= 3 neighbours) is joined by a straight line to the nearest
    simplified junction (>= 3 line ends) within G m - neatnet occasionally leaves a leg short of a messy junction,
    e.g. 16th St east of Market / Noe. --orig-check S: a join in 0 / 0b is made only if the original network
    connects the two places within the gap + S m of road (OrigCheck) - with --node-tol 4 the Broadway and Stockton
    tunnels were otherwise joined to the streets a few m beside them.)
 3. freeways / ramps / trunk ramps are kept as they are (directed), their anchor ends moved to the mapped node.
 4. movements: at every node, k -> a (not a U-turn) is allowed if in the ORIGINAL directed network some original
    node of k near its head reaches some original node of a near its tail within --reach m of driving. This keeps
    the restrictions that the original lane-level geometry implies (e.g. no U-turn across a median without a
    crossover) after intersections are merged. U-turns k -> reverse(k) stay allowed (penalised by the model, as in
    the original data).
 5. largest strongly connected component; edge_id 0..n-1; geometry runs u -> v.
 (A closed line of the neatnet output - start = end - is first split in two; before 2026-12-04 it became a link
 u -> u and was dropped, with the streets behind it.)

Outputs: roadnet/data/sf_drive_car_neat.gpkg (layers nodes, edges; same columns the pipeline reads),
         roadnet/data/sf_drive_car_neat_movements.npz (allowed / blocked transition pairs, as edge_id),
         roadnet/data/neat/stage2.json, roadnet/data/neat/links_meta.csv
Run:  python roadnet/neat_stage2.py
"""
import argparse, ast, json, os, time
from collections import Counter, defaultdict
import numpy as np, pandas as pd, geopandas as gpd, shapely
from shapely.ops import substring
from scipy.spatial import cKDTree
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra, connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
UTM = 32610
FIXED = {"motorway", "motorway_link", "trunk_link"}


def first(x):
    if isinstance(x, str) and x.startswith("["):
        try:
            return str(ast.literal_eval(x)[0])
        except Exception:
            return x
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


class OrigCheck:
    """Is joining point p to point q (on simplified line `line`, or a simplified junction) backed by the ORIGINAL
    network? The original node nearest p (within `near` m; none -> nothing to check, accepted) must reach the
    original edge under q - the nearest original edge within 3 m of q that runs along `line` there (within 30
    degrees) - within |pq| + slack m of driving (either direction). A tunnel or bridge passing a few m from a
    junction (Broadway / Stockton tunnels under the streets above) is far by road and is rejected. No original edge
    under q (a line neatnet synthesised, e.g. a merged centreline) -> accepted."""

    def __init__(self, E, Nd, slack, near=6.0):
        ids = Nd.osmid.astype(np.int64).values
        idx = pd.Series(np.arange(len(ids)), index=ids)
        u = idx.reindex(E.u.astype(np.int64)).values; v = idx.reindex(E.v.astype(np.int64)).values
        assert not (pd.isna(u).any() or pd.isna(v).any()), "edge end not in the node table"
        ok = np.ones(len(u), bool)
        self.eu, self.ev = u.astype(np.int64), v.astype(np.int64)
        w = E.geometry.length.values
        W = pd.DataFrame({"a": np.r_[self.eu[ok], self.ev[ok]], "b": np.r_[self.ev[ok], self.eu[ok]],
                          "w": np.r_[w[ok], w[ok]]}).groupby(["a", "b"]).w.min().reset_index()   # parallel edges: min
        self.G = sp.csr_matrix((W.w.values, (W.a.values, W.b.values)), shape=(len(ids), len(ids)))
        self.nk = cKDTree(np.c_[Nd.geometry.x, Nd.geometry.y])
        self.geo = E.geometry.values
        self.tree = shapely.STRtree(self.geo)
        self.slack, self.near = slack, near
        self.rejected = []

    @staticmethod
    def _dir(g, s):
        a = shapely.get_coordinates(shapely.line_interpolate_point(g, max(s - 2.0, 0.0)))[0]
        b = shapely.get_coordinates(shapely.line_interpolate_point(g, min(s + 2.0, g.length)))[0]
        d = b - a
        n = np.hypot(*d)
        return d / n if n > 0 else None

    def ok(self, p, q, line=None, what=""):
        p, q = np.asarray(p, float), np.asarray(q, float)
        d0, a = self.nk.query(p)
        if d0 > self.near:
            return True
        Q = shapely.Point(q)
        cand = list(self.tree.query(Q, predicate="dwithin", distance=3.0))
        if line is not None and cand:
            dl = self._dir(line, float(shapely.line_locate_point(line, Q)))
            if dl is not None:
                keep = []
                for e in cand:
                    de = self._dir(self.geo[e], float(shapely.line_locate_point(self.geo[e], Q)))
                    if de is not None and abs(float(dl @ de)) >= np.cos(np.radians(30)):
                        keep.append(e)
                cand = keep
        if not cand:
            return True
        e = cand[int(np.argmin([shapely.distance(Q, self.geo[k]) for k in cand]))]
        gap = float(np.hypot(*(q - p)))
        lim = gap + self.slack
        D = dijkstra(self.G, directed=False, indices=int(a), limit=lim)
        s = float(shapely.line_locate_point(self.geo[e], Q)); L = float(self.geo[e].length)
        dist = min(D[self.eu[e]] + s, D[self.ev[e]] + L - s)
        if dist <= lim:
            return True
        self.rejected.append(dict(what=what, x=round(float(p[0]), 1), y=round(float(p[1]), 1), gap_m=round(gap, 2),
                                  road_m=None if np.isinf(dist) else round(float(dist), 1)))
        return False


def join_dangling(lines, status, E, Nd, gap, orig_r=5.0, check=None):
    """Lines touching nothing at one end, where the ORIGINAL network had a junction (node with >= 3 neighbours
    within orig_r m), get a straight connector (status neat_new) to the nearest simplified junction (>= 3 line
    ends at one point) within gap m that is not the line's own other end. Returns lines, status, list of joins."""
    nb = pd.DataFrame({"a": np.r_[E.u.values, E.v.values], "b": np.r_[E.v.values, E.u.values]})
    deg0 = nb[nb.a != nb.b].drop_duplicates().groupby("a").size()
    ndeg = deg0.reindex(Nd.osmid.astype(np.int64).values).fillna(0).values
    nk = cKDTree(np.c_[Nd.geometry.x, Nd.geometry.y])
    ends = np.array([c for g in lines for c in (shapely.get_coordinates(g)[0], shapely.get_coordinates(g)[-1])])
    own = np.repeat(np.arange(len(lines)), 2)
    kd = cKDTree(ends)
    cnt = np.array([len(kd.query_ball_point(p, 0.01)) for p in ends])
    tree = shapely.STRtree(lines)
    add, joins = [], []
    for i in np.flatnonzero(cnt == 1):
        if any(j != own[i] for j in tree.query(shapely.Point(ends[i]), predicate="dwithin", distance=0.05)):
            continue
        d0, j0 = nk.query(ends[i])
        if d0 > orig_r or ndeg[j0] < 3:
            continue
        best = None
        for c in kd.query_ball_point(ends[i], gap):
            if own[c] == own[i] or cnt[c] < 3:
                continue
            d = float(np.hypot(*(ends[c] - ends[i])))
            if best is None or d < best[0]:
                best = (d, c)
        if best is None:
            continue
        if check is not None and not check.ok(ends[i], ends[best[1]], None, "dangling"):
            continue
        add.append(shapely.LineString([ends[i], ends[best[1]]]))
        joins.append(dict(x=float(ends[i][0]), y=float(ends[i][1]), gap_m=round(best[0], 2)))
    if add:
        lines = np.r_[lines, np.array(add, dtype=object)]
        status = np.r_[status, np.array(["neat_new"] * len(add))]
    return lines, status, joins


def node_table(lines, nd=2):
    """Endpoints of lines -> node ids (coordinates rounded to 10^-nd m)."""
    p0 = shapely.get_coordinates(shapely.get_point(lines, 0))
    p1 = shapely.get_coordinates(shapely.get_point(lines, -1))
    keys = np.round(np.vstack([p0, p1]), nd)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    return uniq, inv[:len(lines)], inv[len(lines):]


def fix_near_misses(lines, status, tol, cluster=False, check=None):
    """cluster=False (v8): only the one line end is moved, so an end that sits at a junction with other line ends is
    detached from them. cluster=True: all line ends at that point are moved together (the junction is moved onto
    the passing line, which is split there). check (OrigCheck): only joins the original network backs."""
    lines = [shapely.LineString(shapely.get_coordinates(g)) for g in lines]
    ends = []                                              # (line, which end 0/1, point)
    for i, g in enumerate(lines):
        c = shapely.get_coordinates(g)
        ends += [(i, 0, c[0]), (i, 1, c[-1])]
    E = np.array([e[2] for e in ends])
    kd = cKDTree(E)
    tree = shapely.STRtree(lines)
    move, splits, n_fix = {}, defaultdict(list), 0
    for (i, w, p) in ends:
        if (i, w) in move:
            continue
        same = kd.query_ball_point(p, 0.01)                # line ends already at exactly this point
        here = {ends[j][0] for j in same}
        cand = [j for j in tree.query(shapely.Point(p).buffer(tol)) if j not in here]
        if not cand:
            continue
        P = shapely.Point(p)
        dists = [shapely.distance(P, lines[j]) for j in cand]
        j = cand[int(np.argmin(dists))]
        if min(dists) > tol or min(dists) < 1e-6:
            continue
        s = float(shapely.line_locate_point(lines[j], P)); L = lines[j].length
        if s < tol or s > L - tol:                         # near the other line's end: snap to that end
            tgt = shapely.get_coordinates(lines[j])[0 if s < tol else -1]
        else:
            tgt = shapely.get_coordinates(shapely.line_interpolate_point(lines[j], s))[0]
        if check is not None and not check.ok(p, tgt, lines[j], "near_miss"):
            continue
        if tol <= s <= L - tol:
            splits[j].append(s)
        if cluster:
            for jj in same:
                move[(ends[jj][0], ends[jj][1])] = tgt
            for jj in kd.query_ball_point(tgt, 0.01):      # ends already at the target stay there (no swap later)
                move.setdefault((ends[jj][0], ends[jj][1]), tgt)
        else:
            move[(i, w)] = tgt
        n_fix += 1
    out, st = [], []
    for i, g in enumerate(lines):
        c = shapely.get_coordinates(g).copy()
        if (i, 0) in move:
            c[0] = move[(i, 0)]
        if (i, 1) in move:
            c[-1] = move[(i, 1)]
        g = shapely.LineString(c)
        if i in splits:
            cut = [0.0] + sorted(set(round(s, 3) for s in splits[i])) + [g.length]
            for s0, s1 in zip(cut[:-1], cut[1:]):
                if s1 - s0 > 0.05:
                    out.append(substring(g, s0, s1)); st.append(status[i])
        elif g.length > 0.05:
            out.append(g); st.append(status[i])
    return np.array(out, dtype=object), np.array(st), n_fix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-tol", type=float, default=1.0)
    ap.add_argument("--join-dangling", type=float, default=0.0,
                    help="join line ends left short of an original junction to the nearest simplified junction "
                         "within this many m (0 = off, as v8)")
    ap.add_argument("--near-miss-cluster", action="store_true",
                    help="move every line end at a junction point together onto the passing line (default: only the "
                         "one end, as v8, which detaches it from the junction)")
    ap.add_argument("--orig-dir", action="store_true",
                    help="lines neatnet did not change (status original): copy directions from the original directed "
                         "edges under them (default: the evidence rules, as v8)")
    ap.add_argument("--orig-check", type=float, default=0.0,
                    help="near-miss / dangling joins only where the original network connects the two places: by road "
                         "within the gap + this many m (0 = off, as v8; keeps a tunnel or bridge from being joined to "
                         "the streets it passes a few m from)")
    ap.add_argument("--short-len", type=float, default=80.0)
    ap.add_argument("--short-r", type=float, default=20.0)
    ap.add_argument("--short-slack", type=float, default=30.0)
    ap.add_argument("--short-changed-only", action="store_true",
                    help="apply the short-line reachability rule only to lines neatnet changed or created (keep-dual "
                         "variants: the original carriageways around a kept dual x dual box are one-way, but the old "
                         "network can drive round the box, which would open their reverse direction)")
    ap.add_argument("--dir-proj", type=float, default=25.0)
    ap.add_argument("--dir-slack", type=float, default=50.0)
    ap.add_argument("--src", default=os.path.join(HERE, "data", "sf_drive_car_merged.gpkg"))
    ap.add_argument("--neat-dir", default=os.path.join(HERE, "data", "neat"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "sf_drive_car_neat.gpkg"))
    ap.add_argument("--snap", type=float, default=20.0)
    ap.add_argument("--far", type=float, default=60.0)
    ap.add_argument("--dir-snap", type=float, default=5.0)
    ap.add_argument("--step", type=float, default=4.0)
    ap.add_argument("--maxd", type=float, default=30.0)
    ap.add_argument("--near", type=float, default=60.0)
    ap.add_argument("--reach", type=float, default=100.0)
    a = ap.parse_args()
    info = {"params": vars(a)}
    t0 = time.time()

    # ------------------------------------------------------------------ inputs
    E = gpd.read_file(a.src, layer="edges").to_crs(UTM).sort_values("edge_id").reset_index(drop=True)
    E["hw"] = E.highway.map(first)
    E["nm"] = E.name.map(first)
    E["len"] = E.geometry.length
    Nd = gpd.read_file(a.src, layer="nodes").to_crs(UTM)
    nxy = dict(zip(Nd.osmid.astype(np.int64), zip(Nd.geometry.x, Nd.geometry.y)))
    fixed = E.hw.isin(FIXED).values
    S0, F0 = E[~fixed].reset_index(drop=True), E[fixed].reset_index(drop=True)
    lines = gpd.read_file(os.path.join(a.neat_dir, "neatify_out.gpkg"))
    status = lines["_status"].astype(str).values if "_status" in lines else np.array(["?"] * len(lines))
    lines = shapely.line_merge(lines.geometry.values)
    ok = shapely.get_type_id(lines) == 1
    lines, status = lines[ok], status[ok]
    info["neat_lines"] = int(len(lines))
    # a closed line (start = end: a loop street or a block reachable only through one junction, e.g. Fisher Loop,
    # Mary Teresa St) would become a link u -> u and be dropped with everything behind it (fixed 2026-12-04: 31 such
    # lines, 7.9 km, were lost in fix3 and earlier); split it in the middle, the new node offers no choice but stays
    # (both halves join the same two nodes, so it is not a pass-through node)
    c0 = shapely.get_coordinates(shapely.get_point(lines, 0)); c1 = shapely.get_coordinates(shapely.get_point(lines, -1))
    ring = np.hypot(*(c0 - c1).T) < 0.01
    if ring.any():
        halves, hs = [], []
        for gl, st in zip(lines[ring], status[ring]):
            Lg = gl.length
            halves += [substring(gl, 0, Lg / 2), substring(gl, Lg / 2, Lg)]; hs += [st, st]
        lines = np.concatenate([lines[~ring], np.array(halves, dtype=object)])
        status = np.concatenate([status[~ring], np.array(hs)])
    info["rings_split"] = int(ring.sum())
    print(f"closed lines split in two: {int(ring.sum())}", flush=True)

    # ------------------------------------------------------------------ 0. node near-misses
    # a line end within --node-tol m of another line but not on it (neatnet output has a few) is moved onto that
    # line, which is split there (or onto its end, if that is closer than --node-tol)
    chk = OrigCheck(E, Nd, a.orig_check) if a.orig_check > 0 else None
    lines, status, info["near_miss_fixed"] = fix_near_misses(lines, status, a.node_tol, a.near_miss_cluster, chk)
    print(f"[0] near-miss line ends joined: {info['near_miss_fixed']}", flush=True)
    if a.join_dangling > 0:
        lines, status, joins = join_dangling(lines, status, E, Nd, a.join_dangling, check=chk)
        info["dangling_joined"] = joins
        print(f"[0b] dangling ends at original junctions joined: {len(joins)} {joins}", flush=True)
    if chk is not None:
        info["orig_check_rejected"] = chk.rejected
        print(f"[0c] joins rejected (not connected in the original network): {len(chk.rejected)} {chk.rejected}", flush=True)

    # ------------------------------------------------------------------ 1. keep points
    anchors = sorted((set(S0.u) | set(S0.v)) & (set(F0.u) | set(F0.v)))
    side = defaultdict(lambda: defaultdict(set))
    for u, v in zip(S0.u, S0.v):
        side[u][v].add("out"); side[v][u].add("in")
    mirror = {"in": "out", "out": "in"}
    dchange = []
    for n, nb in side.items():
        if len(nb) == 2 and n not in anchors:
            (p, sp_), (q, sq) = nb.items()
            if {mirror[x] for x in sp_} != sq:
                dchange.append(n)
    keep = [(n, "anchor") for n in anchors] + [(n, "dirchange") for n in dchange]
    nodes_xy, lu, lv = node_table(lines)
    kd = cKDTree(nodes_xy)
    tree = shapely.STRtree(lines)
    LEN = shapely.length(lines)
    splits = defaultdict(list)
    kmap, kstat = {}, Counter()
    for n, kind in keep:
        p = nxy[n]
        tol = a.snap if kind == "anchor" else a.dir_snap
        d, j = kd.query(p)
        if d <= tol:
            kmap[n] = ("pt", nodes_xy[j]); kstat[kind + "_node"] += 1; continue
        li = tree.query_nearest(shapely.Point(p), max_distance=tol)
        if len(li):
            li = int(li[0]); s = float(shapely.line_locate_point(lines[li], shapely.Point(p)))
            if 1.0 < s < LEN[li] - 1.0:
                splits[li].append(s)
                kmap[n] = ("pt", np.array(shapely.get_coordinates(shapely.line_interpolate_point(lines[li], s))[0]))
                kstat[kind + "_split"] += 1; continue
            end = nodes_xy[lu[li]] if s <= 1.0 else nodes_xy[lv[li]]
            kmap[n] = ("pt", end); kstat[kind + "_lineend"] += 1; continue
        if kind == "anchor" and d <= a.far:
            kmap[n] = ("pt", nodes_xy[j]); kstat["anchor_far"] += 1; continue
        kmap[n] = None; kstat[kind + "_unmapped"] += 1
    info["keep_points"] = dict(kstat)
    new_lines, new_status = [], []
    for i, g in enumerate(lines):
        if i in splits:
            cut = [0.0] + sorted(set(round(s, 3) for s in splits[i])) + [float(LEN[i])]
            for s0, s1 in zip(cut[:-1], cut[1:]):
                if s1 - s0 > 0.05:
                    new_lines.append(substring(g, s0, s1)); new_status.append(status[i])
        else:
            new_lines.append(g); new_status.append(status[i])
    lines, status = np.array(new_lines, dtype=object), np.array(new_status)
    lines = np.array([shapely.LineString(shapely.get_coordinates(g)) for g in lines], dtype=object)
    LEN = shapely.length(lines)
    nodes_xy, lu, lv = node_table(lines)
    kd = cKDTree(nodes_xy)
    keepnode = {}
    for n, m in kmap.items():
        if m is not None:
            d, j = kd.query(m[1])
            keepnode[n] = int(j) if d < 0.05 else None
            if d >= 0.05:
                kstat["keep_lost"] += 1
    info["lines_after_split"] = int(len(lines))
    print(f"[1] keep points {dict(kstat)} | lines {len(lines):,} | nodes {len(nodes_xy):,} ({time.time() - t0:.0f} s)", flush=True)

    # ------------------------------------------------------------------ 2. directions from original directed edges
    tree = shapely.STRtree(lines)
    le = S0.len.values
    ns = np.maximum((le // a.step).astype(int), 1)
    eidx = np.repeat(np.arange(len(S0)), ns)
    pos = (np.concatenate([np.arange(k) for k in ns]) + 0.5) * np.repeat(le / ns, ns)
    pts = shapely.line_interpolate_point(np.repeat(S0.geometry.values, ns), pos)
    qi, li = tree.query_nearest(pts, max_distance=a.maxd, all_matches=False)
    tt = shapely.line_locate_point(lines[li], pts[qi])
    df = pd.DataFrame({"e": eidx[qi], "pos": pos[qi], "l": li, "t": tt}).sort_values(["e", "pos"])
    run = ((df.e != df.e.shift()) | (df.l != df.l.shift())).cumsum()
    R = df.groupby(run).agg(e=("e", "first"), l=("l", "first"), n=("e", "size"), t0=("t", "first"), t1=("t", "last"),
                            p0=("pos", "first"), p1=("pos", "last"))
    short = (R.n == 1) & (ns[R.e.values] == 1)          # short edge: one sample, use its end points instead
    if short.any():
        ge = S0.geometry.values[R.e.values[short]]
        gl = lines[R.l.values[short]]
        R.loc[short, "t0"] = shapely.line_locate_point(gl, shapely.get_point(ge, 0))
        R.loc[short, "t1"] = shapely.line_locate_point(gl, shapely.get_point(ge, -1))
        R.loc[short, "p0"], R.loc[short, "p1"] = 0.0, le[R.e.values[short]]
    R["dt"], R["dp"] = R.t1 - R.t0, R.p1 - R.p0
    R = R[(R.dt.abs() >= 2.0) & (R.dt.abs() >= 0.5 * R.dp.clip(lower=1e-6))].copy()
    R["dir"] = np.sign(R.dt).astype(int)
    R["w"] = R.dt.abs()
    W = R.groupby(["l", "dir"]).w.sum().unstack(fill_value=0.0).reindex(range(len(lines)), fill_value=0.0)
    fw = W.get(1, pd.Series(0.0, index=W.index)).values
    bw = W.get(-1, pd.Series(0.0, index=W.index)).values
    # a direction is open on a line if some original directed edge has its MAIN evidence (largest matched length)
    # on that line in that direction - every original movement along a street survives; spill-over from a nearby
    # opposite carriageway (e.g. The Embarcadero, where the two carriageways converge) does not open a direction,
    # because those edges have their main evidence on their own line. The better-supported direction is always open.
    noev = (fw + bw) == 0
    ew = R.groupby(["e", "l", "dir"]).w.sum().reset_index()
    main = ew.loc[ew.groupby("e").w.idxmax()]
    main = main[main.w >= np.minimum(8.0, 0.5 * le[main.e.values])]
    share_min = np.where(LEN < 20.0, 0.25, 0.5)           # evidence covering >= half the line (a long original
    fwd = (fw >= bw) | (fw >= share_min * LEN)            # edge spans several lines: main line is only one of them)
    bwd = (bw > fw) | (bw >= share_min * LEN)
    fwd[main.l.values[main.dir.values > 0]] = True
    bwd[main.l.values[main.dir.values < 0]] = True
    fwd[noev], bwd[noev] = True, True
    info["main_line_edges"] = int(len(main))

    # short lines (pieces inside merged intersections) get evidence from only some of the original carriageways;
    # a direction is also open when the ORIGINAL network drives from old nodes near that end of the line (closer to it
    # than to the other end) to old nodes near the other end within len + --short-slack m (e.g. the 16 m piece of
    # Market St between 9th St and Larkin St, which only one carriageway's samples landed on)
    on = np.unique(np.r_[E.u.values, E.v.values]); oid = {n: i for i, n in enumerate(on)}
    gg = pd.DataFrame({"u": [oid[x] for x in E.u], "v": [oid[x] for x in E.v], "w": E.len.values}).groupby(["u", "v"]).w.min()
    G0 = sp.csr_matrix((gg.values, (gg.index.get_level_values(0), gg.index.get_level_values(1))),
                       shape=(len(on), len(on)))                         # parallel edges: the shortest (no summing)
    oxy = np.array([nxy[n] for n in on]); okd = cKDTree(oxy)
    sh = np.flatnonzero((LEN <= a.short_len) & ((status != "original") if a.short_changed_only else True))
    ends = {}
    for l in sh:
        pa, pb = nodes_xy[lu[l]], nodes_xy[lv[l]]
        ia = [i for i in okd.query_ball_point(pa, a.short_r) if np.hypot(*(oxy[i] - pa)) <= np.hypot(*(oxy[i] - pb))]
        ib = [i for i in okd.query_ball_point(pb, a.short_r) if np.hypot(*(oxy[i] - pb)) < np.hypot(*(oxy[i] - pa))]
        if ia and ib:
            ends[l] = (ia, ib)
    srcs = sorted({i for ia, ib in ends.values() for i in ia + ib})
    reach = {}
    for c0 in range(0, len(srcs), 600):
        S = srcs[c0:c0 + 600]
        dm = dijkstra(G0, directed=True, indices=S, limit=a.short_len + a.short_slack + 1)
        for r_, s_ in enumerate(S):
            j = np.flatnonzero(np.isfinite(dm[r_]))
            reach[s_] = dict(zip(j.tolist(), dm[r_, j].tolist()))
    opened = [0, 0]
    for l, (ia, ib) in ends.items():
        lim = LEN[l] + a.short_slack
        f_ok = min((reach[x].get(y, np.inf) for x in ia for y in ib), default=np.inf) <= lim
        b_ok = min((reach[y].get(x, np.inf) for x in ia for y in ib), default=np.inf) <= lim
        opened[0] += int(f_ok and not fwd[l]); opened[1] += int(b_ok and not bwd[l])
        fwd[l] |= f_ok; bwd[l] |= b_ok
    info["short_lines_opened"] = {"checked": len(ends), "forward": opened[0], "backward": opened[1]}
    print(f"[2b] short lines (<= {a.short_len:g} m) checked {len(ends):,}; directions opened by old-network reachability: "
          f"{opened[0] + opened[1]}", flush=True)

    # deciding rule: a direction of a line is open iff the ORIGINAL network lets one drive along the line in that
    # direction: points near both ends of the line are projected on original directed edges within --dir-proj m with
    # the same heading and routed on the original network (validate_neat.Router); open if the distance is at most the
    # distance along the line + --dir-slack. Where no original edge with that heading is near one of the two points
    # (geometry moved by neatnet), the rules above stay.
    from validate_neat import load as vload, Router
    e0v, A0v, _, _, _ = vload(a.src)
    R0 = Router(e0v, A0v, a.dir_proj)
    Garr = np.array(list(lines), dtype=object)
    ltree = shapely.STRtree(Garr)
    at0 = np.minimum(3.0, LEN / 3); at1 = LEN - at0
    pos_stat = {}
    for sgn in (1, -1):
        g = Garr if sgn > 0 else np.array([shapely.reverse(x) for x in Garr], dtype=object)
        dec = np.full(len(Garr), -1)                                   # -1 unknown, 0 closed, 1 open
        for lo, hi in ((0, 150), (150, 600), (600, 1e9)):
            idx = np.flatnonzero((LEN >= lo) & (LEN < hi))
            if not len(idx):
                continue

            def own(C, idx=idx):
                # an original edge vouches for this line only where this line is the new line nearest to it
                # (a separate parallel carriageway nearby keeps its own line: no borrowing of its direction)
                P = shapely.line_interpolate_point(R0.G[C.e.values], C.s.values)
                nl = ltree.query_nearest(P, all_matches=False)[1]
                return nl == idx[C.q.values]
            lim = float(min(hi, LEN[idx].max()) + a.dir_slack + 20)
            d = R0.dist(g[idx], at0[idx], g[idx], at1[idx], lim, keep=own)
            ca, cb = R0.last
            has = np.zeros(len(idx), bool); has[np.intersect1d(ca.q.unique(), cb.q.unique())] = True
            ok = d <= (at1[idx] - at0[idx]) + a.dir_slack
            dec[idx] = np.where(has, ok.astype(int), -1)
        pos_stat[sgn] = dec
    df_, db_ = pos_stat[1], pos_stat[-1]
    both_closed = (df_ == 0) & (db_ == 0)                              # inconsistent: keep the rules above
    chg = 0
    for arr, dec in ((fwd, df_), (bwd, db_)):        # opens only: closing stays with the evidence rules
        m = dec == 1
        chg += int((~arr[m]).sum())
        arr[m] = True
    info["position_rule"] = {"forward_known": int((df_ >= 0).sum()), "backward_known": int((db_ >= 0).sum()),
                             "both_closed_ignored": int(both_closed.sum()), "directions_changed": chg}
    print(f"[2c] position rule: decided fwd {int((df_ >= 0).sum()):,} / bwd {int((db_ >= 0).sum()):,} of {len(LEN):,} lines; "
          f"changed {chg} directions; both-closed ignored {int(both_closed.sum())}", flush=True)
    if a.orig_dir:
        # lines neatnet did not change lie on original edges: copy their directions (open / closed) from the
        # original directed edges under them instead of the evidence rules above (which can close a direction on a
        # short unchanged piece, e.g. Page St, Market St, Delancey St on fix3)
        sg = S0.geometry.values
        st = shapely.STRtree(sg)

        def udir(g, s):
            p = shapely.get_coordinates(shapely.line_interpolate_point(g, [max(s - 1.0, 0.0), min(s + 1.0, g.length)]))
            d = p[1] - p[0]; n = np.hypot(*d)
            return d / n if n > 0 else np.zeros(2)
        n_set = n_chg = n_skip = 0
        for l in np.flatnonzero(status == "original"):
            g = lines[l]
            f_ok = b_ok = True; found = True
            for frac in (0.25, 0.5, 0.75):
                s = frac * LEN[l]
                P = shapely.line_interpolate_point(g, s)
                cand = st.query(P, predicate="dwithin", distance=1.0)
                if not len(cand):
                    found = False; break
                dl = udir(g, s)
                c = [dl @ udir(sg[e], float(shapely.line_locate_point(sg[e], P))) for e in cand]
                f_ok &= any(x > 0.9 for x in c); b_ok &= any(x < -0.9 for x in c)
            if not found or not (f_ok or b_ok):
                n_skip += 1; continue
            n_chg += int(fwd[l] != f_ok) + int(bwd[l] != b_ok)
            fwd[l], bwd[l], noev[l] = f_ok, b_ok, False
            n_set += 1
        info["orig_dir"] = {"lines_copied": n_set, "directions_changed": n_chg, "no_original_edge_under": n_skip}
        print(f"[2d] directions copied from the original edges for {n_set:,} unchanged lines (changed {n_chg}; "
              f"no original edge under {n_skip})", flush=True)
    R.assign(edge_id=S0.edge_id.values[R.e.values], oneway=S0.oneway.values[R.e.values]).to_csv(
        os.path.join(a.neat_dir, "dir_evidence.csv.gz"), index=False)
    pd.DataFrame({"line": np.arange(len(lines)), "len": LEN, "fw": fw, "bw": bw, "status": status}).to_csv(
        os.path.join(a.neat_dir, "dir_lines.csv"), index=False)
    gpd.GeoDataFrame({"line": np.arange(len(lines)), "fw": fw, "bw": bw, "status": status}, geometry=list(lines),
                     crs=UTM).to_file(os.path.join(a.neat_dir, "lines_split.gpkg"), driver="GPKG")
    info["directions"] = {"two_way": int((fwd & bwd & ~noev).sum()), "forward_only": int((fwd & ~bwd).sum()),
                          "backward_only": int((bwd & ~fwd).sum()), "no_evidence_two_way": int(noev.sum()),
                          "no_evidence_km": round(float(LEN[noev].sum()) / 1000, 2)}
    print(f"[2] directions {info['directions']} ({time.time() - t0:.0f} s)", flush=True)

    # attributes per line (weighted by matched length) and original nodes near each end, per direction
    R["hw"] = S0.hw.values[R.e.values]; R["nm"] = S0.nm.values[R.e.values]
    R["spd"] = S0.speed_kph.values[R.e.values]
    R["bridge"] = S0.bridge.astype(str).isin(["yes", "True", "movable", "['movable', 'yes']"]).values[R.e.values]
    R["tunnel"] = S0.tunnel.astype(str).isin(["yes", "True", "building_passage"]).values[R.e.values]
    att = {}
    for l, g in R.groupby("l"):
        w = g.w.values
        att[l] = dict(hw=g.groupby("hw").w.sum().idxmax(), nm=g.groupby("nm").w.sum().idxmax(),
                      spd=float(np.average(g.spd.values, weights=w)), bridge=bool(np.average(g.bridge, weights=w) > 0.5),
                      tunnel=bool(np.average(g.tunnel, weights=w) > 0.5),
                      orig=" ".join(map(str, sorted(set(S0.edge_id.values[g.e.values].tolist())))))
    miss = [l for l in range(len(lines)) if l not in att]
    if miss:                                               # no evidence: nearest original street edge
        j = shapely.STRtree(S0.geometry.values).query_nearest(shapely.line_interpolate_point(lines[miss], 0.5, normalized=True),
                                                             all_matches=False)[1]
        for l, e in zip(miss, j):
            att[l] = dict(hw=S0.hw.values[e], nm=S0.nm.values[e], spd=float(S0.speed_kph.values[e]), bridge=False,
                          tunnel=False, orig="")
    # X: original nodes of the edges matched to line l in direction s that lie near the HEAD of that direction,
    # Y: ... near its TAIL (head/tail of direction +1 = node lv / lu)
    Xs, Ys = {}, {}
    ou, ov = S0.u.values[R.e.values], S0.v.values[R.e.values]
    for (l, s), g in pd.DataFrame({"l": R.l.values, "s": R.dir.values, "u": ou, "v": ov}).groupby(["l", "s"]):
        head = nodes_xy[lv[l]] if s > 0 else nodes_xy[lu[l]]
        tail = nodes_xy[lu[l]] if s > 0 else nodes_xy[lv[l]]
        cand = set(g.u) | set(g.v)
        Xs[(l, s)] = {n for n in cand if np.hypot(*(np.array(nxy[n]) - head)) <= a.near}
        Ys[(l, s)] = {n for n in cand if np.hypot(*(np.array(nxy[n]) - tail)) <= a.near}

    # ------------------------------------------------------------------ 3. directed links (+ freeways)
    rows = []
    for l in range(len(lines)):
        g = lines[l]
        for s, use in ((1, fwd[l]), (-1, bwd[l])):
            if not use:
                continue
            u, v = (lu[l], lv[l]) if s > 0 else (lv[l], lu[l])
            rows.append(dict(u=int(u), v=int(v), geometry=g if s > 0 else g.reverse(), kind="neat", line=l, dirn=s,
                             src=f"neat_{status[l]}" + ("_noev" if noev[l] else ""), X=Xs.get((l, s)), Y=Ys.get((l, s)),
                             **att[l]))
    nsurf = len(nodes_xy)
    extra, extra_xy = {}, []
    def fnode(n):
        j = keepnode.get(n)
        if j is not None:
            return j
        if n not in extra:
            extra[n] = nsurf + len(extra_xy); extra_xy.append(nxy[n])
        return extra[n]
    for r in F0.itertuples():
        u, v = fnode(r.u), fnode(r.v)
        c = shapely.get_coordinates(r.geometry).copy()
        c[0] = nodes_xy[u] if u < nsurf else c[0]
        c[-1] = nodes_xy[v] if v < nsurf else c[-1]
        rows.append(dict(u=u, v=v, geometry=shapely.LineString(c), kind="fixed", line=-1, dirn=0, src="fixed",
                         X={r.v}, Y={r.u}, hw=r.hw, nm=r.nm, spd=float(r.speed_kph),
                         bridge=str(r.bridge) not in ("None", "nan", ""), tunnel=str(r.tunnel) not in ("None", "nan", ""),
                         orig=str(r.edge_id)))
    allxy = np.vstack([nodes_xy, np.array(extra_xy).reshape(-1, 2)])
    L = pd.DataFrame(rows)
    L = L[(L.u != L.v) & (shapely.length(L.geometry.values) > 0.05)].reset_index(drop=True)
    # largest strongly connected component of the node graph
    nN = len(allxy)
    A = sp.csr_matrix((np.ones(len(L)), (L.u.values, L.v.values)), shape=(nN, nN))
    ncomp, lab = connected_components(A, directed=True, connection="strong")
    big = np.bincount(lab).argmax()
    keepl = (lab[L.u.values] == big) & (lab[L.v.values] == big)
    info["scc"] = {"components": int(ncomp), "links_before": int(len(L)), "links_dropped": int((~keepl).sum())}
    L = L[keepl].reset_index(drop=True)
    print(f"[3] links {len(L):,} ({(L.kind == 'fixed').sum():,} freeway/ramp), SCC dropped {info['scc']['links_dropped']} "
          f"({time.time() - t0:.0f} s)", flush=True)

    # ------------------------------------------------------------------ 4. movements
    L["eid"] = np.arange(len(L))
    inc = L.groupby("v").eid.apply(list).to_dict(); out = L.groupby("u").eid.apply(list).to_dict()
    pairs, need_d = [], []
    for n in set(inc) & set(out):
        for k in inc[n]:
            for j in out[n]:
                if L.v[j] == L.u[k] and L.u[j] == L.v[k]:
                    pairs.append((k, j, "uturn")); continue
                X, Y = L.X[k], L.Y[j]
                if not X or not Y:
                    pairs.append((k, j, "noinfo")); continue
                if X & Y:
                    pairs.append((k, j, "same")); continue
                pairs.append((k, j, "check")); need_d.append((k, j))
    xs = sorted({x for k, _ in need_d for x in L.X[k]})
    xrow = {x: i for i, x in enumerate(xs)}
    D = {}
    for c0 in range(0, len(xs), 800):
        idx = [oid[x] for x in xs[c0:c0 + 800]]
        dm = dijkstra(G0, directed=True, indices=idx, limit=a.reach)
        for r, x in enumerate(xs[c0:c0 + 800]):
            D[x] = dm[r]
    status_p = []
    for k, j, st in pairs:
        if st == "check":
            best = min(D[x][oid[y]] for x in L.X[k] for y in L.Y[j])
            st = "reach" if best <= a.reach else "blocked"
        status_p.append(st)
    P = pd.DataFrame(pairs, columns=["k", "a", "_"]).drop(columns="_"); P["status"] = status_p
    info["movements"] = P.status.value_counts().to_dict()
    print(f"[4] movements {info['movements']} ({time.time() - t0:.0f} s)", flush=True)

    # ------------------------------------------------------------------ 5. write
    L = L.sort_values(["u", "v"]).reset_index(drop=True)
    remap = dict(zip(L.eid.values, np.arange(len(L))))
    L["key"] = L.groupby(["u", "v"]).cumcount()
    used = np.unique(np.r_[L.u.values, L.v.values])
    nid = {n: i for i, n in enumerate(used)}
    L["u"], L["v"] = L.u.map(nid), L.v.map(nid)
    L["edge_id"] = np.arange(len(L))
    L["length"] = shapely.length(L.geometry.values)
    L["speed_kph"] = L.spd.clip(lower=5.0)
    L["travel_time"] = L.length / (L.speed_kph / 3.6)
    # one-way = the street itself is open in one direction only (two lines between the same two nodes in opposite
    # directions, e.g. the two carriageways of The Embarcadero, are two one-way links, not one two-way street)
    nd_line = L[L.kind == "neat"].groupby("line").dirn.nunique()
    two = set(zip(L.u, L.v))
    L["oneway"] = [(nd_line[ln] < 2) if k == "neat" else ((v, u) not in two)
                   for ln, k, u, v in zip(L.line, L.kind, L.u, L.v)]
    edges = gpd.GeoDataFrame(L[["edge_id", "u", "v", "key", "oneway", "nm", "hw", "length", "speed_kph", "travel_time",
                                "bridge", "tunnel", "src", "line", "orig"]].rename(columns={"nm": "name", "hw": "highway",
                                                                                   "orig": "orig_edges"}),
                             geometry=L.geometry.values, crs=UTM).to_crs(4326)
    pxy = allxy[used]
    ng = gpd.GeoSeries(gpd.points_from_xy(pxy[:, 0], pxy[:, 1]), crs=UTM).to_crs(4326)
    deg = pd.Series(np.r_[L.u.values, L.v.values]).value_counts()
    nodes = gpd.GeoDataFrame({"osmid": np.arange(len(used)), "x": ng.x.values, "y": ng.y.values,
                              "street_count": deg.reindex(np.arange(len(used)), fill_value=0).values}, geometry=ng.values)
    if os.path.exists(a.out):
        os.remove(a.out)
    nodes.to_file(a.out, layer="nodes", driver="GPKG")
    edges.to_file(a.out, layer="edges", driver="GPKG")
    P["k"], P["a"] = P.k.map(remap), P.a.map(remap)
    allowed = P[P.status != "blocked"]; blocked = P[P.status == "blocked"]
    np.savez_compressed(a.out.replace(".gpkg", "_movements.npz"), k=allowed.k.values.astype(np.int64),
                        a=allowed.a.values.astype(np.int64), blocked_k=blocked.k.values.astype(np.int64),
                        blocked_a=blocked.a.values.astype(np.int64), status=allowed.status.values.astype(str))
    edges.drop(columns="geometry").to_csv(os.path.join(a.neat_dir, "links_meta.csv"), index=False)
    info.update(nodes=int(len(nodes)), edges=int(len(edges)), oneway_share=round(float(edges.oneway.mean()), 4),
                km=round(float(L.length.sum()) / 1000, 1), runtime_s=round(time.time() - t0))
    json.dump(info, open(os.path.join(a.neat_dir, "stage2.json"), "w"), indent=1, default=str)
    print(f"[5] wrote {a.out}: {len(nodes):,} nodes, {len(edges):,} directed edges, one-way share {info['oneway_share']}, "
          f"{info['km']} km ({info['runtime_s']} s)", flush=True)


if __name__ == "__main__":
    main()

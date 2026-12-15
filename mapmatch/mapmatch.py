"""
HMM map matching of the Cabspotting taxi traces onto the OSM road network built by
roadnet/download_sf_roadnet.py. Re-implements the FMM model (Yang & Gidofalvi 2018,
"Fast map matching, an algorithm integrating hidden Markov model with precomputation")
on top of Newson & Krumm (2009):

  candidates   the k nearest directed edges within `radius` m of each GPS point
  emission     Gaussian on GPS-to-edge distance, std = `sigma`
  transition   min(d_gc, d_route) / max(d_gc, d_route)            (FMM)
               d_route = rest of edge 1 + shortest path + offset on edge 2,
               looked up in an upper-bounded origin-destination table (UBODT)
               holding every node pair with shortest path <= `delta`.
               A transition is infeasible if no such path exists or if it
               implies a speed above `vmax` (route > vmax*dt + 2*radius).
  decoding     Viterbi per trajectory. A point that cannot be reached from the
               previous match is skipped as an outlier; after `max_skip`
               consecutive failures the HMM restarts and a new segment begins.

Preprocessing: points sorted by time; trajectories split at time gaps > `max_gap`
and where the trace leaves the network's bounding box; a point closer than
`min_move` to the previous kept point is 'stationary' and inherits its match.

Outputs (in --out):
  points/<cab>.csv.gz   one row per GPS point:
      t, lat, lon, occ   original record (t = UNIX time)
      traj               trajectory id within the cab (split at gaps / bbox exits)
      seg                matched segment id within the cab (-1 if not matched);
                         a segment is a connected path, see segments.csv.gz
      status             matched | stationary | skipped | no_cand | outside
      edge_id            matched edge (= edge_id in sf_drive.gpkg / FMM `id`)
      offset_m           position along that edge from its start node
      err_m              distance GPS point -> matched position
      mlat, mlon         matched position
      cp_idx             index of edge_id in the segment's cpath
  segments.csv.gz       one row per segment: cab, seg, traj, t_start, t_end,
                        n_points (matched observations), length_m (matched travel
                        distance), n_edges, cpath (space-separated edge_ids of the
                        complete, connected route)
  run_info.json         parameters and summary statistics

Usage (Anaconda Python, from the project root):
  python -I mapmatch/mapmatch.py                 # all 536 cabs
  python -I mapmatch/mapmatch.py --cabs 5        # quick test on the first 5 cabs
"""
import argparse
import glob
import json
import math
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numba import njit, prange
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
UTM = 32610  # UTM 10N, metres

MATCHED, STATIONARY, NO_CAND, SKIPPED, OUTSIDE = 0, 1, 2, 3, 4
STATUS = np.array(["matched", "stationary", "no_cand", "skipped", "outside"])
TP_CONST = 10.0  # m, added to both terms of the FMM ratio so tiny moves are not 0/x


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", default=os.path.join(PROJECT, "roadnet", "data", "sf_drive.gpkg"))
    p.add_argument("--gps-dir", default=PROJECT)
    p.add_argument("--out", default=os.path.join(HERE, "output"))
    p.add_argument("--k", type=int, default=10, help="max candidate edges per point")
    p.add_argument("--radius", type=float, default=100.0, help="candidate search radius (m)")
    p.add_argument("--sigma", type=float, default=20.0, help="GPS error std (m)")
    p.add_argument("--delta", type=float, default=5000.0, help="UBODT upper bound (m)")
    p.add_argument("--vmax-kmh", type=float, default=150.0, help="max plausible speed (km/h)")
    p.add_argument("--reverse-tol", type=float, default=20.0,
                   help="backward move on the same edge treated as standing still (m)")
    p.add_argument("--max-gap", type=float, default=300.0, help="split trajectories at time gaps > this (s)")
    p.add_argument("--max-skip", type=int, default=3, help="consecutive outliers before the HMM restarts")
    p.add_argument("--min-move", type=float, default=20.0, help="stationary threshold (m)")
    p.add_argument("--batch-points", type=int, default=400_000)
    p.add_argument("--cabs", type=int, default=0, help="only the first N cabs (0 = all)")
    return p.parse_args()


# ----------------------------------------------------------------------------- network

def load_network(path):
    e = gpd.read_file(path, layer="edges")
    e = e.sort_values("edge_id").reset_index(drop=True)
    assert (e.edge_id.values == np.arange(len(e))).all(), "edge_id must be 0..n-1"
    bounds = e.total_bounds  # lon/lat
    e = e.to_crs(UTM)
    geoms = e.geometry.values
    nodes = np.unique(np.r_[e.u.values, e.v.values])
    src = np.searchsorted(nodes, e.u.values).astype(np.int32)
    dst = np.searchsorted(nodes, e.v.values).astype(np.int32)
    length = shapely.length(geoms).astype(np.float64)
    return dict(geoms=np.asarray(geoms), src=src, dst=dst, length=length, n_nodes=len(nodes),
                bounds=bounds, tree=shapely.STRtree(geoms))


def routing_graph(net):
    """Node graph with the shortest edge for each (u, v) pair (parallel edges collapsed)."""
    m = net["src"] != net["dst"]
    eid = np.flatnonzero(m)
    u, v, L = net["src"][m], net["dst"][m], np.maximum(net["length"][m], 0.01)
    o = np.lexsort((L, v, u))
    u, v, L, eid = u[o], v[o], L[o], eid[o]
    first = np.r_[True, (u[1:] != u[:-1]) | (v[1:] != v[:-1])]
    u, v, L, eid = u[first], v[first], L[first], eid[first]
    n = net["n_nodes"]
    ptr = np.r_[0, np.cumsum(np.bincount(u, minlength=n))].astype(np.int64)
    return dict(ptr=ptr, idx=v.astype(np.int32), length=L, eid=eid.astype(np.int32))


def build_ubodt(g, n, delta):
    """CSR table of all node pairs with shortest path <= delta: distance + predecessor (~10 s)."""
    A = csr_matrix((g["length"], g["idx"], g["ptr"]), shape=(n, n))
    ptrs, idxs, dists, preds = [np.zeros(1, np.int64)], [], [], []
    total = 0
    for s in range(0, n, 500):
        rows = np.arange(s, min(s + 500, n))
        d, p = dijkstra(A, directed=True, indices=rows, limit=delta, return_predecessors=True)
        fin = np.isfinite(d)
        r, c = np.nonzero(fin)
        idxs.append(c.astype(np.int32))
        dists.append(d[r, c].astype(np.float32))
        preds.append(p[r, c].astype(np.int32))
        cnt = fin.sum(1)
        ptrs.append(total + np.cumsum(cnt))
        total += cnt.sum()
    ptr = np.concatenate(ptrs).astype(np.int64)
    idx, dist, pred = np.concatenate(idxs), np.concatenate(dists), np.concatenate(preds)
    return ptr, idx, dist, pred


# ----------------------------------------------------------------------------- numba core

@njit(cache=True)
def csr_find(ptr, idx, row, col):
    lo = ptr[row]
    hi = ptr[row + 1]
    k = np.searchsorted(idx[lo:hi], col)
    if k < hi - lo and idx[lo + k] == col:
        return lo + k
    return -1


@njit(cache=True)
def route_dist(e1, o1, e2, o2, e_src, e_dst, e_len, u_ptr, u_idx, u_dist, rev_tol):
    if e1 == e2 and o2 >= o1 - rev_tol:
        return max(o2 - o1, 0.0)
    s = e_dst[e1]
    t = e_src[e2]
    dn = 0.0
    if s != t:
        k = csr_find(u_ptr, u_idx, s, t)
        if k < 0:
            return -1.0
        dn = u_dist[k]
    return (e_len[e1] - o1) + dn + o2


@njit(cache=True)
def stationary_ref(x, y, traj, min_move):
    n = len(x)
    ref = np.empty(n, np.int64)
    last = -1
    for i in range(n):
        if traj[i] < 0:
            ref[i] = -1
            continue
        if last >= 0 and traj[last] == traj[i] and math.hypot(x[i] - x[last], y[i] - y[last]) < min_move:
            ref[i] = last
        else:
            ref[i] = i
            last = i
    return ref


@njit(cache=True)
def viterbi_traj(s, e, ox, oy, ot, ot_end, c_ptr, c_obs, c_edge, c_off, c_dist,
                 e_src, e_dst, e_len, u_ptr, u_idx, u_dist,
                 inv2s2, vmax, slack, rev_tol, max_skip, max_gap,
                 score, bp, chosen, sub, status):
    nsub = 0
    i = s
    while i < e:
        if c_ptr[i + 1] == c_ptr[i]:
            status[i] = 2  # NO_CAND
            i += 1
            continue
        for c in range(c_ptr[i], c_ptr[i + 1]):
            score[c] = -c_dist[c] * c_dist[c] * inv2s2
            bp[c] = -1
        last = i
        first_skip = -1
        nskip = 0
        j = i + 1
        while j < e:
            if c_ptr[j + 1] == c_ptr[j]:
                status[j] = 2
                j += 1
                continue
            # time since the cab was last seen at `last` (incl. its stationary repeats)
            dt = ot[j] - ot_end[last]
            if dt > max_gap:
                break
            gc = math.hypot(ox[j] - ox[last], oy[j] - oy[last])
            dmax = vmax * dt + slack
            ok = False
            for cj in range(c_ptr[j], c_ptr[j + 1]):
                best = -np.inf
                arg = -1
                for ci in range(c_ptr[last], c_ptr[last + 1]):
                    sc = score[ci]
                    if sc == -np.inf:
                        continue
                    d = route_dist(c_edge[ci], c_off[ci], c_edge[cj], c_off[cj],
                                   e_src, e_dst, e_len, u_ptr, u_idx, u_dist, rev_tol)
                    if d < 0.0 or d > dmax:
                        continue
                    tp = (min(gc, d) + 10.0) / (max(gc, d) + 10.0)
                    v = sc + math.log(tp)
                    if v > best:
                        best = v
                        arg = ci
                if arg >= 0:
                    score[cj] = best - c_dist[cj] * c_dist[cj] * inv2s2
                    bp[cj] = arg
                    ok = True
                else:
                    score[cj] = -np.inf
                    bp[cj] = -1
            if ok:
                last = j
                first_skip = -1
                nskip = 0
            else:
                if first_skip < 0:
                    first_skip = j
                nskip += 1
                if nskip > max_skip:
                    break
            j += 1
        # backtrack from the best state of the last reachable layer
        best = -np.inf
        c = -1
        for cc in range(c_ptr[last], c_ptr[last + 1]):
            if score[cc] > best:
                best = score[cc]
                c = cc
        while c >= 0:
            o = c_obs[c]
            chosen[o] = c
            sub[o] = nsub
            status[o] = 0  # MATCHED
            c = bp[c]
        nsub += 1
        i = first_skip if first_skip >= 0 else j


@njit(parallel=True, cache=True)
def viterbi_all(traj_ptr, ox, oy, ot, ot_end, c_ptr, c_obs, c_edge, c_off, c_dist,
                e_src, e_dst, e_len, u_ptr, u_idx, u_dist,
                inv2s2, vmax, slack, rev_tol, max_skip, max_gap,
                score, bp, chosen, sub, status):
    for ti in prange(len(traj_ptr) - 1):
        viterbi_traj(traj_ptr[ti], traj_ptr[ti + 1], ox, oy, ot, ot_end, c_ptr, c_obs, c_edge, c_off, c_dist,
                     e_src, e_dst, e_len, u_ptr, u_idx, u_dist,
                     inv2s2, vmax, slack, rev_tol, max_skip, max_gap,
                     score, bp, chosen, sub, status)


@njit(cache=True)
def walk_path(s, t, u_ptr, u_idx, u_pred, g_ptr, g_idx, g_eid, out, pos, n):
    """Write the n edges of the shortest path s -> t into out[pos:pos+n]; returns n if n<0 (count only)."""
    if n < 0:
        cnt = 0
        node = t
        while node != s:
            node = u_pred[csr_find(u_ptr, u_idx, s, node)]
            cnt += 1
        return cnt
    node = t
    m = n
    while node != s:
        p = u_pred[csr_find(u_ptr, u_idx, s, node)]
        out[pos + m - 1] = g_eid[csr_find(g_ptr, g_idx, p, node)]
        m -= 1
        node = p
    return n


@njit(parallel=True, cache=True)
def build_paths(traj_ptr, chosen, sub, c_edge, c_off, e_src, e_dst, e_len,
                u_ptr, u_idx, u_dist, u_pred, g_ptr, g_idx, g_eid, rev_tol,
                napp, step_d, ptr, out, fill):
    for ti in prange(len(traj_ptr) - 1):
        prev = -1
        for o in range(traj_ptr[ti], traj_ptr[ti + 1]):
            c = chosen[o]
            if c < 0:
                continue
            e2 = c_edge[c]
            if prev >= 0 and sub[prev] == sub[o]:
                cp = chosen[prev]
                e1 = c_edge[cp]
                o1 = c_off[cp]
                o2 = c_off[c]
                if not fill:
                    step_d[o] = route_dist(e1, o1, e2, o2, e_src, e_dst, e_len, u_ptr, u_idx, u_dist, rev_tol)
                if e1 == e2 and o2 >= o1 - rev_tol:
                    if not fill:
                        napp[o] = 0
                else:
                    s = e_dst[e1]
                    t = e_src[e2]
                    if not fill:
                        napp[o] = walk_path(s, t, u_ptr, u_idx, u_pred, g_ptr, g_idx, g_eid, out, 0, -1) + 1
                    else:
                        h = napp[o] - 1
                        walk_path(s, t, u_ptr, u_idx, u_pred, g_ptr, g_idx, g_eid, out, ptr[o], h)
                        out[ptr[o] + h] = e2
            else:
                if not fill:
                    napp[o] = 1
                    step_d[o] = 0.0
                else:
                    out[ptr[o]] = e2
            prev = o


# ----------------------------------------------------------------------------- batches

def load_cab(path):
    a = pd.read_csv(path, sep=" ", header=None, names=["lat", "lon", "occ", "t"])
    return a.sort_values("t", kind="stable").reset_index(drop=True)


def candidates(px, py, net, k, radius):
    pts = shapely.points(px, py)
    pi, ei = net["tree"].query(pts, predicate="dwithin", distance=radius)
    d = shapely.distance(pts[pi], net["geoms"][ei])
    o = np.lexsort((d, pi))
    pi, ei, d = pi[o], ei[o], d[o]
    start = np.r_[0, np.flatnonzero(np.diff(pi)) + 1]
    rank = np.arange(len(pi)) - np.repeat(start, np.diff(np.r_[start, len(pi)]))
    keep = rank < k
    pi, ei, d = pi[keep], ei[keep], d[keep]
    off = shapely.line_locate_point(net["geoms"][ei], pts[pi])
    c_ptr = np.searchsorted(pi, np.arange(len(px) + 1)).astype(np.int64)
    return c_ptr, pi.astype(np.int64), ei.astype(np.int32), off.astype(np.float64), d.astype(np.float64)


def process_batch(files, net, g, ub, a, to_utm, to_wgs):
    dfs = [load_cab(f) for f in files]
    cab = np.repeat(np.arange(len(files)), [len(x) for x in dfs])
    df = pd.concat(dfs, ignore_index=True)
    lat, lon, t = df.lat.values, df.lon.values, df.t.values.astype(np.float64)
    x, y = to_utm.transform(lon, lat)
    w, s, e, n = net["bounds"]
    inside = (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
    newtraj = np.r_[True, (cab[1:] != cab[:-1]) | (np.diff(t) > a.max_gap) | (inside[1:] != inside[:-1])]
    traj = np.cumsum(newtraj) - 1
    traj[~inside] = -1

    ref = stationary_ref(x, y, traj, a.min_move)
    obs = np.flatnonzero(ref == np.arange(len(ref)))
    ox, oy, ot, otraj = x[obs], y[obs], t[obs], traj[obs]
    traj_ptr = np.r_[0, np.flatnonzero(np.diff(otraj)) + 1, len(obs)].astype(np.int64)
    ot_end = ot.copy()  # time of the last stationary repeat of each observation
    rep = (ref >= 0) & (ref != np.arange(len(ref)))
    np.maximum.at(ot_end, np.searchsorted(obs, ref[rep]), t[rep])

    c_ptr, c_obs, c_edge, c_off, c_dist = candidates(ox, oy, net, a.k, a.radius)
    nc, no = len(c_edge), len(obs)
    score, bp = np.empty(nc), np.empty(nc, np.int64)
    chosen, sub = np.full(no, -1, np.int64), np.full(no, -1, np.int64)
    status = np.full(no, SKIPPED, np.int8)
    u_ptr, u_idx, u_dist, u_pred = ub
    viterbi_all(traj_ptr, ox, oy, ot, ot_end, c_ptr, c_obs, c_edge, c_off, c_dist,
                net["src"], net["dst"], net["length"], u_ptr, u_idx, u_dist,
                0.5 / a.sigma ** 2, a.vmax_kmh / 3.6, 2 * a.radius, a.reverse_tol, a.max_skip, a.max_gap,
                score, bp, chosen, sub, status)

    napp, step_d = np.zeros(no, np.int64), np.zeros(no)
    dummy = np.zeros(1, np.int32)
    args = (traj_ptr, chosen, sub, c_edge, c_off, net["src"], net["dst"], net["length"],
            u_ptr, u_idx, u_dist, u_pred, g["ptr"], g["idx"], g["eid"], a.reverse_tol)
    build_paths(*args, napp, step_d, np.zeros(no + 1, np.int64), dummy, False)
    pptr = np.r_[0, np.cumsum(napp)].astype(np.int64)
    path = np.empty(pptr[-1], np.int32)
    build_paths(*args, napp, step_d, pptr, path, True)

    # --- per observation results
    m = chosen >= 0
    o_edge = np.where(m, c_edge[np.maximum(chosen, 0)], -1)
    o_off = np.where(m, c_off[np.maximum(chosen, 0)], np.nan)
    mx, my = np.full(no, np.nan), np.full(no, np.nan)
    mp = shapely.line_interpolate_point(net["geoms"][o_edge[m]], o_off[m])
    mx[m], my[m] = shapely.get_x(mp), shapely.get_y(mp)
    # segments: consecutive matched obs with the same (traj, sub)
    mi = np.flatnonzero(m)
    newseg = np.r_[True, (otraj[mi][1:] != otraj[mi][:-1]) | (sub[mi][1:] != sub[mi][:-1])]
    seg_of_m = np.cumsum(newseg) - 1
    o_seg = np.full(no, -1, np.int64)
    o_seg[mi] = seg_of_m
    cs = np.cumsum(napp[mi])
    base = (cs - napp[mi])[np.flatnonzero(newseg)]
    o_cp = np.full(no, -1, np.int64)
    o_cp[mi] = cs - base[seg_of_m] - 1

    # --- broadcast to all points via the stationary reference
    npt = len(df)
    pos = np.full(npt, -1, np.int64)
    has = ref >= 0
    pos[has] = np.searchsorted(obs, ref[has])
    st = np.full(npt, OUTSIDE, np.int8)
    st[has] = status[pos[has]]
    stationary = has & (ref != np.arange(npt))
    st[stationary & (st == MATCHED)] = STATIONARY
    take = lambda arr, fill: np.where(has, arr[np.maximum(pos, 0)], fill)
    edge, off, seg, cp = take(o_edge, -1), take(o_off, np.nan), take(o_seg, -1), take(o_cp, -1)
    px, py = take(mx, np.nan), take(my, np.nan)
    err = np.hypot(x - px, y - py)
    mlon, mlat = to_wgs.transform(np.nan_to_num(px), np.nan_to_num(py))
    mlon, mlat = np.where(edge >= 0, mlon, np.nan), np.where(edge >= 0, mlat, np.nan)
    ltraj = take(otraj, -1)

    # --- per segment results
    sfirst = mi[np.flatnonzero(newseg)]
    slast = mi[np.r_[np.flatnonzero(newseg)[1:] - 1, len(mi) - 1]] if len(mi) else mi
    seg_cab = cab[obs[sfirst]]
    seg_len = np.add.reduceat(step_d[mi], np.flatnonzero(newseg)) if len(mi) else np.array([])
    seg_rows = []
    for j in range(len(sfirst)):
        a0, a1 = pptr[sfirst[j]], pptr[slast[j] + 1]
        seg_rows.append((seg_cab[j], j, otraj[sfirst[j]], int(ot[sfirst[j]]), int(ot[slast[j]]),
                         int(np.count_nonzero(m[sfirst[j]:slast[j] + 1])), float(seg_len[j]), int(a1 - a0),
                         " ".join(map(str, path[a0:a1].tolist()))))
    segs = pd.DataFrame(seg_rows, columns=["cabi", "seg", "traj", "t_start", "t_end", "n_points",
                                           "length_m", "n_edges", "cpath"])

    pts = pd.DataFrame({
        "cabi": cab, "t": df.t.values, "lat": lat, "lon": lon, "occ": df.occ.values,
        "traj": ltraj, "seg": seg, "status": STATUS[st], "edge_id": edge,
        "offset_m": np.round(off, 1), "err_m": np.round(err, 1),
        "mlat": np.round(mlat, 6), "mlon": np.round(mlon, 6), "cp_idx": cp,
    })
    # renumber traj / seg from 0 within each cab
    tmin = pts[pts.traj >= 0].groupby("cabi").traj.min()
    smin = segs.groupby("cabi").seg.min()
    for frame in (pts, segs):
        frame["traj"] = np.where(frame.traj >= 0, frame.traj - frame.cabi.map(tmin).fillna(0).astype(int), -1)
        frame["seg"] = np.where(frame.seg >= 0, frame.seg - frame.cabi.map(smin).fillna(0).astype(int), -1)
    return pts, segs


def main():
    a = parse_args()
    t0 = time.time()
    os.makedirs(os.path.join(a.out, "points"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.gps_dir, "new_*.txt")))
    if a.cabs:
        files = files[:a.cabs]
    names = [os.path.basename(f)[4:-4] for f in files]

    print("loading network ...")
    net = load_network(a.network)
    g = routing_graph(net)
    ub = build_ubodt(g, net["n_nodes"], a.delta)
    print(f"  {len(net['src']):,} edges, {net['n_nodes']:,} nodes, UBODT {len(ub[1]):,} entries "
          f"(delta {a.delta:.0f} m) [{time.time()-t0:.0f}s]")
    to_utm = Transformer.from_crs(4326, UTM, always_xy=True)
    to_wgs = Transformer.from_crs(UTM, 4326, always_xy=True)

    # batches of whole cabs
    sizes = [os.path.getsize(f) for f in files]
    batches, cur, acc = [], [], 0
    for i, sz in enumerate(sizes):
        cur.append(i)
        acc += sz / 37  # ~37 bytes per GPS record
        if acc >= a.batch_points:
            batches.append(cur); cur, acc = [], 0
    if cur:
        batches.append(cur)

    counts = np.zeros(len(STATUS), np.int64)
    errs, all_segs = [], []
    for b, idx in enumerate(batches):
        tb = time.time()
        pts, segs = process_batch([files[i] for i in idx], net, g, ub, a, to_utm, to_wgs)
        for ci, part in pts.groupby("cabi", sort=True):
            part.drop(columns="cabi").to_csv(os.path.join(a.out, "points", f"{names[idx[ci]]}.csv.gz"),
                                             index=False, compression={"method": "gzip", "compresslevel": 1})
        segs.insert(0, "cab", [names[idx[c]] for c in segs.cabi])
        all_segs.append(segs.drop(columns="cabi"))
        counts += pts.status.value_counts().reindex(STATUS, fill_value=0).values
        e = pts.err_m[pts.status == "matched"].values
        errs.append(e[::20])
        print(f"  batch {b+1}/{len(batches)}: {len(idx)} cabs, {len(pts):,} points, {len(segs):,} segments "
              f"[{time.time()-tb:.0f}s, total {time.time()-t0:.0f}s]")

    segs = pd.concat(all_segs, ignore_index=True)
    segs["length_m"] = segs.length_m.round(1)
    segs.to_csv(os.path.join(a.out, "segments.csv.gz"), index=False,
                compression={"method": "gzip", "compresslevel": 1})

    err = np.concatenate(errs)
    total = int(counts.sum())
    stats = {
        "points": total,
        "status_share_pct": {s: round(float(c) / total * 100, 2) for s, c in zip(STATUS, counts)},
        "matched_err_m_pct": dict(zip(["p50", "p90", "p95", "p99"],
                                      np.percentile(err, [50, 90, 95, 99]).round(1).tolist())),
        "segments": len(segs),
        "segment_points_median": float(segs.n_points.median()),
        "matched_km": round(float(segs.length_m.sum()) / 1000, 1),
        "runtime_s": round(time.time() - t0, 1),
    }
    params = {k: v for k, v in vars(a).items()}
    with open(os.path.join(a.out, "run_info.json"), "w") as f:
        json.dump({"params": params, "stats": stats}, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

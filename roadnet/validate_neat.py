"""Does the new network (sf_drive_car_neat) still allow every movement of the old one (sf_drive_car_merged)?

All tests are position based, as the map matcher sees the network: an original point is projected on the new
directed edges within --proj m whose direction there agrees (within 60 deg); the new distance between two projected
points = rest of the first new edge + shortest path + offset on the last (or the forward offset difference on the
same edge); best over candidate pairs.

1. local: along every original street edge (>= 30 m): from 3 m after its start to 3 m before its end;
   fails if the new distance > old + --slack.
2. turns: every original movement k -> a and k -> x -> a through a short edge x (< 40 m, inside an intersection),
   U-turns excluded: from 10 m before the end of k to 10 m after the start of a (or the middle when shorter);
   fails if the new distance > old + --slack (going round a block is >> 60 m).
3. global: shortest path between random pairs of original street nodes in the city, old vs new.
Writes roadnet/data/neat/validate_*.gpkg (failures) and validate.json.
Run: python roadnet/validate_neat.py
"""
import argparse, json, os
import numpy as np, pandas as pd, geopandas as gpd, scipy.sparse as sp, shapely
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
OFF = 25.0   # turn test points: this far before the end of k / after the start of a (outside the intersection)


def load(p):
    e = gpd.read_file(p, layer="edges").to_crs(32610); n = gpd.read_file(p, layer="nodes").to_crs(32610)
    ids = n.osmid.values; idx = {v: i for i, v in enumerate(ids)}
    e["ui"], e["vi"] = [idx[x] for x in e.u], [idx[x] for x in e.v]
    g = pd.DataFrame({"u": e.ui.values, "v": e.vi.values, "w": e.geometry.length.values}).groupby(["u", "v"]).w.min()
    # parallel edges: keep the shortest (csr_matrix would SUM duplicate entries)
    A = sp.csr_matrix((g.values, (g.index.get_level_values(0), g.index.get_level_values(1))), shape=(len(ids), len(ids)))
    hw = e.highway.astype(str)
    fixed = hw.str.contains("motorway") | hw.str.contains("trunk_link")
    street_nodes = np.unique(np.r_[e.ui[~fixed], e.vi[~fixed]])
    return e, A, np.c_[n.geometry.x, n.geometry.y], fixed.values, street_nodes


def heading(g, at_end):
    c = shapely.get_coordinates(g)
    d = (c[-1] - c[-2]) if at_end else (c[1] - c[0])
    return float(np.degrees(np.arctan2(d[0], d[1])))


def old_moves(e0, f0, city, short=40.0, inner=60.0):
    """Original movements k -> (chain of links each < short m, together <= inner m) -> a, on street links in the city.
    U-turns (a heading back within 30 deg of the reverse of k, or a ending where k started) are excluded, and since
    2026-12-04 also movements with a U-turn at ANY step of the chain (e.g. 22nd St -> 29 m south on Iowa St -> U-turn
    at the degree-2 node there -> back north: a U-turn in the middle of a street, not a movement at a junction; it
    was reported as lost where that degree-2 node is gone).
    Returns S (street links) and T (k, a, n_inner, inner_len, atk, ata, old distance)."""
    S = e0[~f0 & city[e0.ui.values] & city[e0.vi.values]].reset_index(drop=True)
    S["len"] = S.geometry.length
    hin = np.array([heading(g, True) for g in S.geometry.values]); hout = np.array([heading(g, False) for g in S.geometry.values])
    out_ = S.groupby("ui").groups
    rows = set()
    for k in range(len(S)):
        stack = [(S.vi[k], 0.0, 0, k)]
        seen = {S.vi[k]: 0.0}
        while stack:
            n, dist, hops, last = stack.pop()
            for j in out_.get(n, []):
                if S.vi[j] == S.ui[k] or j == k or S.vi[j] == S.ui[last]:
                    continue
                if abs((hout[j] - hin[last] + 180) % 360 - 180) >= 150:   # U-turn at this step
                    continue
                turn = abs((hout[j] - hin[k] + 180) % 360 - 180)
                if turn < 150:
                    rows.add((k, j, hops, round(dist, 2)))
                if S.len[j] < short and dist + S.len[j] <= inner and hops < 4:
                    nd = dist + S.len[j]
                    if nd < seen.get(S.vi[j], np.inf):
                        seen[S.vi[j]] = nd; stack.append((S.vi[j], nd, hops + 1, j))
    T = pd.DataFrame(sorted(rows), columns=["k", "a", "n_inner", "inner"])
    T = T.loc[T.groupby(["k", "a"]).inner.idxmin()].reset_index(drop=True)
    lk, la = S.len.values[T.k.values], S.len.values[T.a.values]
    T["atk"] = lk - np.minimum(OFF, lk / 2); T["ata"] = np.minimum(OFF, la / 2)
    T["old"] = (lk - T.atk.values) + T.inner.values + T.ata.values
    return S, T


class Router:
    """New-network distance between positions on original geometries (see module docstring)."""

    def __init__(self, e1, A1, proj):
        self.G = e1.geometry.values; self.len = shapely.length(self.G); self.tree = shapely.STRtree(self.G)
        self.eu, self.ev, self.A, self.proj = e1.ui.values, e1.vi.values, A1, proj

    def cands(self, g, at):
        pts = shapely.line_interpolate_point(g, at)
        p0 = shapely.line_interpolate_point(g, np.maximum(at - 1.0, 0)); p1 = shapely.line_interpolate_point(g, at + 1.0)
        tang = shapely.get_coordinates(p1) - shapely.get_coordinates(p0)
        qi, ej = self.tree.query(shapely.buffer(pts, self.proj), predicate="intersects")
        s = shapely.line_locate_point(self.G[ej], pts[qi])
        q1 = shapely.line_interpolate_point(self.G[ej], np.minimum(s + 1.0, self.len[ej]))
        q0 = shapely.line_interpolate_point(self.G[ej], np.maximum(s - 1.0, 0))
        t = shapely.get_coordinates(q1) - shapely.get_coordinates(q0)
        cos = (t * tang[qi]).sum(1) / (np.linalg.norm(t, axis=1) * np.linalg.norm(tang[qi], axis=1) + 1e-9)
        ok = (cos > 0.5) & (shapely.distance(pts[qi], self.G[ej]) <= self.proj)
        return pd.DataFrame({"q": qi[ok], "e": ej[ok], "s": s[ok]})

    def dist(self, ga, ata, gb, atb, limit, keep=None):
        A_, B_ = self.cands(ga, ata), self.cands(gb, atb)
        if keep is not None:                                   # optional filter on candidate rows (q, e, s)
            A_, B_ = A_[keep(A_)], B_[keep(B_)]
        self.last = (A_, B_)
        heads = np.unique(self.ev[A_.e.values])
        Dh = {}
        for c in range(0, len(heads), 1500):
            S = heads[c:c + 1500]
            M = dijkstra(self.A, indices=S, limit=float(limit))
            for r, s in enumerate(S):
                j = np.flatnonzero(np.isfinite(M[r]))
                Dh[s] = (j, M[r, j])
        d = np.full(len(ga), np.inf)
        Bg = dict(tuple(B_.groupby("q")))
        for q, gA in A_.groupby("q"):
            if q not in Bg:
                continue
            gB = Bg[q]
            best = np.inf
            for ea, sa in zip(gA.e.values, gA.s.values):
                same = gB.e.values == ea
                if same.any():
                    fw = gB.s.values[same] >= sa - 5
                    if fw.any():
                        best = min(best, float(max(gB.s.values[same][fw].min() - sa, 0)))
                j, dd = Dh[self.ev[ea]]
                full = np.full(len(self.A.indptr) - 1, np.inf); full[j] = dd
                best = min(best, float(((self.len[ea] - sa) + full[self.eu[gB.e.values]] + gB.s.values).min()))
            d[q] = best
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slack", type=float, default=60.0)
    ap.add_argument("--pairs", type=int, default=1500)
    ap.add_argument("--min-len", type=float, default=30.0)
    ap.add_argument("--short", type=float, default=40.0)
    ap.add_argument("--proj", type=float, default=25.0, help="max distance original point -> new edge (m)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--local-end", type=float, default=3.0,
                    help="local test from min(this, L/3) m after the start to as much before the end of each original "
                         "edge; 25 for networks with merged junctions (the last <= 20 m of a link there is the piece to "
                         "the junction centre, on which a point beside the old junction node has no same-heading match)")
    ap.add_argument("--min-arm", type=float, default=0.0,
                    help="test only movements whose in- and out-edge are both >= this long (m); for networks with merged "
                         "junctions (consolidate_junctions.py removes the links < 25 m inside a junction, so a movement "
                         "ONTO such a link no longer exists by design; movements THROUGH it are still tested)")
    ap.add_argument("--net", default=os.path.join(HERE, "data", "sf_drive_car_neat.gpkg"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "neat"))
    a = ap.parse_args()
    out = a.out
    e0, A0, X0, f0, s0 = load(os.path.join(HERE, "data", "sf_drive_car_merged.gpkg"))
    e1, A1, X1, f1, s1 = load(a.net)
    R = Router(e1, A1, a.proj)
    city = X0[:, 1] > 4.1735e6                                     # ~37.708 N
    res = {}

    # 1. local
    E = e0[~f0 & (e0.geometry.length >= a.min_len) & city[e0.ui.values] & city[e0.vi.values]].copy()
    L = E.geometry.length.values
    at0, at1 = np.minimum(a.local_end, L / 3), L - np.minimum(a.local_end, L / 3)
    d = R.dist(E.geometry.values, at0, E.geometry.values, at1, L.max() + a.slack + 50) + (L - (at1 - at0))
    fail = d > L + a.slack
    E["new_d"] = d
    res.update(local_edges=int(len(E)), local_fail=int(fail.sum()), local_fail_km=round(float(L[fail].sum() / 1000), 2))
    print(f"local: {len(E):,} original street edges >= {a.min_len:g} m; failing: {int(fail.sum()):,} ({fail.mean():.2%}), "
          f"{L[fail].sum() / 1000:.1f} km", flush=True)
    E[fail][["edge_id", "name", "highway", "oneway", "new_d", "geometry"]].to_crs(4326).to_file(
        os.path.join(out, f"validate_local_fail{a.tag}.gpkg"), driver="GPKG")

    # 2. movements k -> (short links, <= 60 m) -> a, U-turns excluded
    S, T = old_moves(e0, f0, city, a.short)
    if a.min_arm > 0:
        T = T[(S.len.values[T.k.values] >= a.min_arm) & (S.len.values[T.a.values] >= a.min_arm)].reset_index(drop=True)
    atk, ata, old = T.atk.values, T.ata.values, T.old.values
    dT = R.dist(S.geometry.values[T.k.values], atk, S.geometry.values[T.a.values], ata, old.max() + a.slack + 50)
    tf = dT > old + a.slack
    T["old"], T["new"], T["fail"] = old, dT, tf
    res.update(turns=int(len(T)), turn_fail=int(tf.sum()))
    print(f"turns: {len(T):,} original movements (incl. through short links); failing: {int(tf.sum()):,} ({tf.mean():.2%}); "
          f"new distance infinite {int(np.isinf(dT).sum())}", flush=True)
    F = T[tf]
    pt = shapely.get_point(S.geometry.values[F.k.values], -1)
    nm = [f"{S.name.values[k]} -> {S.name.values[j]}" for k, j in zip(F.k.values, F.a.values)]
    gpd.GeoDataFrame({"move": nm, "old": F.old.values, "new": F.new.values}, geometry=pt, crs=32610).to_crs(4326).to_file(
        os.path.join(out, f"validate_turn_fail{a.tag}.gpkg"), driver="GPKG")
    print("  failing turns, most common streets:", pd.Series(nm).value_counts().head(12).to_dict(), flush=True)

    # 3. global
    rng = np.random.default_rng(7)
    k1 = cKDTree(X1[s1]); snap = lambda P: s1[k1.query(P)[1]]
    cs = s0[city[s0]]
    P, Q = rng.choice(cs, a.pairs), rng.choice(cs, a.pairs)
    up = np.unique(P)
    D0 = np.empty(a.pairs); D1 = np.empty(a.pairs)
    for c in range(0, len(up), 300):
        U = up[c:c + 300]
        M0 = dijkstra(A0, indices=U); M1 = dijkstra(A1, indices=snap(X0[U]))
        for r, s in enumerate(U):
            m = P == s
            D0[m] = M0[r, Q[m]]; D1[m] = M1[r, snap(X0[Q[m]])]
    ok = np.isfinite(D0) & np.isfinite(D1) & (D0 > 500)
    r = D1[ok] / D0[ok]
    res.update(global_pairs=int(ok.sum()), ratio_p50=float(np.median(r)), ratio_p95=float(np.percentile(r, 95)),
               ratio_p99=float(np.percentile(r, 99)), ratio_gt_1_1=int((r > 1.1).sum()))
    print(f"global: {ok.sum():,} pairs (> 500 m); new/old shortest path p1 {np.percentile(r, 1):.3f} p50 {np.median(r):.3f} "
          f"mean {r.mean():.3f} p95 {np.percentile(r, 95):.3f} p99 {np.percentile(r, 99):.3f} max {r.max():.2f}; "
          f"> 1.1: {(r > 1.1).sum()}, > 1.25: {(r > 1.25).sum()}")
    json.dump(res, open(os.path.join(out, f"validate{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

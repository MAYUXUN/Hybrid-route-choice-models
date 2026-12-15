"""Turn type of every movement of a rebuilt network, taken from the ORIGINAL network (sf_drive_car_merged).

Why: prepare_data's turn feature is the change of the u->v chord bearing between two links. On a network rebuilt from
neatnet output the chord bearings are not those of the streets: where parallel lines were merged on one side of a
junction and not on the other, a ~10 m diagonal stub joins them, and going straight over it reads as a left turn plus
a right turn (Geary Blvd at Gough, Fell St at Octavia Blvd, ...: roadnet/compare_paths.py). Here a movement k -> a of
the new network gets the turns the ORIGINAL network makes for the same manoeuvre:

  e1, e2 candidates: original edges new link k (a) was built from (column orig_edges, same direction as the new
         link there) whose head (tail) lies within --near m of k's head (a's tail)
  pair   the candidate pair (e1, e2) minimising  shortest original path head(e1) -> tail(e2)  + |head(e1) - head(k)|
         + |tail(e2) - tail(a)|  (the original manoeuvre that best matches k -> a; picking the edge nearest the node
         instead sends the path round the block at big merged junctions)
  path   e1 -> that shortest original path (<= --reach m) -> e2; every step is classified as prepare_data does it
         (bearing change 190-320 deg = left turn, (170,190] or reverse edge = U-turn); turn = number of left turns,
         ut = any U-turn step. e1 == e2 (the new node splits one original edge): straight.
  freeway / ramp links are original edges themselves; a repair connector (neat_repair.py, orig_edges "k a")
  stands for the original movement k -> a: its own turns (k -> ... -> a) are added to the movement INTO it.
  new U-turns k -> reverse(k): ut = 1, turn = 0 (as prepare_data).
Movements without an original counterpart (no original edge within --near m, or no original path within --reach m)
keep the chord-bearing definition (how = "fallback").

Output: <net>_turns.npz (k, a as edge_id, turn int8 = number of left turns, ut int8, how) and <net>_turns.json.
prepare_data.py --turns <npz> uses turn / ut from here (also for the U-turn cleaning).
Run:  python roadnet/movement_turns.py --net roadnet/data/sf_drive_car_neatfix3.gpkg
"""
import argparse, json, os, time
from collections import Counter
import numpy as np, pandas as pd, geopandas as gpd, shapely
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
UTM = 32610


def compass_bearing(lat1, lon1, lat2, lon2):                     # = attrl/prepare_data.compass_bearing
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    x = np.sin(lon2 - lon1) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def unit_dir(g, s, h=2.0):
    a = shapely.get_coordinates(shapely.line_interpolate_point(g, max(s - h, 0.0)))[0]
    b = shapely.get_coordinates(shapely.line_interpolate_point(g, min(s + h, g.length)))[0]
    d = b - a; n = np.hypot(*d)
    return d / n if n > 0 else np.zeros(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--orig", default=os.path.join(HERE, "data", "sf_drive_car_merged.gpkg"))
    ap.add_argument("--near", type=float, default=60.0)
    ap.add_argument("--reach", type=float, default=150.0)
    ap.add_argument("--align", type=float, default=60.0, help="max angle (deg) original edge vs new link")
    a = ap.parse_args()
    t0 = time.time()

    # ---------------------------------------------------------------- original network
    O = gpd.read_file(a.orig, layer="edges").sort_values("edge_id").reset_index(drop=True)
    On = gpd.read_file(a.orig, layer="nodes")
    lat = dict(zip(On.osmid.astype(np.int64), On.geometry.y)); lon = dict(zip(On.osmid.astype(np.int64), On.geometry.x))
    ou, ov = O.u.values.astype(np.int64), O.v.values.astype(np.int64)
    brg = compass_bearing(np.array([lat[x] for x in ou]), np.array([lon[x] for x in ou]),
                          np.array([lat[x] for x in ov]), np.array([lon[x] for x in ov]))
    Om = O.to_crs(UTM)
    og = Om.geometry.values
    olen = shapely.length(og)
    p_u = shapely.get_coordinates(shapely.get_point(og, 0)); p_v = shapely.get_coordinates(shapely.get_point(og, -1))
    oid = {e: i for i, e in enumerate(O.edge_id.values.astype(np.int64))}
    nodes = np.unique(np.r_[ou, ov]); ni = {n: i for i, n in enumerate(nodes)}
    uu, vv = np.array([ni[x] for x in ou]), np.array([ni[x] for x in ov])
    W = pd.DataFrame({"u": uu, "v": vv, "w": olen, "e": np.arange(len(O))}).sort_values("w").drop_duplicates(["u", "v"])
    G = sp.csr_matrix((W.w.values, (W.u.values, W.v.values)), shape=(len(nodes), len(nodes)))
    edge_of = dict(zip(zip(W.u.values, W.v.values), W.e.values))          # shortest of parallel edges

    def step(e_a, e_b):
        d = (brg[e_b] - brg[e_a]) % 360.0
        left = 190.0 <= d <= 320.0
        ut = (170.0 < d <= 190.0) or (ou[e_b] == ov[e_a] and ov[e_b] == ou[e_a])
        return int(left), int(ut)

    def classify(seq):
        L = U = 0
        for x, y in zip(seq[:-1], seq[1:]):
            l_, u_ = step(x, y); L += l_; U |= u_
        return L, U

    # ---------------------------------------------------------------- new network: e1 / e2 per link
    N = gpd.read_file(a.net, layer="edges").sort_values("edge_id").reset_index(drop=True).to_crs(UTM)
    ng = N.geometry.values
    head = shapely.get_coordinates(shapely.get_point(ng, -1)); tail = shapely.get_coordinates(shapely.get_point(ng, 0))
    cosmin = np.cos(np.radians(a.align))
    C1 = [[] for _ in range(len(N))]; C2 = [[] for _ in range(len(N))]; conn = {}   # (edge, end offset m)
    kind = Counter()
    for i, (src, oe) in enumerate(zip(N.src.astype(str).values, N.orig_edges.fillna("").astype(str).values)):
        ids = [oid[int(x)] for x in oe.split() if x.strip().lstrip("-").isdigit() and int(x) in oid]
        if not ids:
            kind["no_orig"] += 1; continue
        if src == "repair":                                         # stands for original movement ids[0] -> ids[1]
            C2[i], C1[i] = [(ids[0], 0.0)], [(ids[-1], 0.0)]; conn[i] = (ids[0], ids[-1]); kind["repair"] += 1; continue
        if src == "fixed":
            C1[i] = C2[i] = [(ids[0], 0.0)]; kind["fixed"] += 1; continue
        g = ng[i]
        ok = []
        for e in ids:                                              # same direction as the new link where they run
            mid = shapely.line_interpolate_point(og[e], 0.5, normalized=True)
            s = float(shapely.line_locate_point(g, mid))
            if unit_dir(g, s) @ unit_dir(og[e], olen[e] / 2) >= cosmin:
                ok.append(e)
        if not ok:
            kind["no_aligned"] += 1; continue
        ok = np.array(ok)
        dh = np.hypot(*(p_v[ok] - head[i]).T); dt = np.hypot(*(p_u[ok] - tail[i]).T)
        C1[i] = [(int(e), float(d)) for e, d in zip(ok, dh) if d <= a.near]
        C2[i] = [(int(e), float(d)) for e, d in zip(ok, dt) if d <= a.near]
        kind["neat"] += 1
    has1 = np.array([len(c) > 0 for c in C1]); has2 = np.array([len(c) > 0 for c in C2])
    print(f"links {len(N):,}: {dict(kind)}; e1 found {has1.mean():.1%}, e2 found {has2.mean():.1%} "
          f"({time.time() - t0:.0f} s)", flush=True)

    # internal turns of repair connectors (original movement they restore)
    def path_seq(e_a, e_b, D=None, P=None, row=None):
        if e_a == e_b:
            return [e_a]
        s, t = vv[e_a], uu[e_b]
        if s == t:
            return [e_a, e_b]
        if D is None:
            D, P = dijkstra(G, directed=True, indices=[s], limit=a.reach, return_predecessors=True); row = 0
        if not np.isfinite(D[row, t]):
            return None
        nodes_ = [t]
        while nodes_[-1] != s:
            nodes_.append(P[row, nodes_[-1]])
        nodes_ = nodes_[::-1]
        return [e_a] + [edge_of[(x, y)] for x, y in zip(nodes_[:-1], nodes_[1:])] + [e_b]
    inner = {}
    for i, (k0, a0) in conn.items():
        sq = path_seq(k0, a0)
        inner[i] = classify(sq) if sq is not None else (0, 0)

    # ---------------------------------------------------------------- movements
    nu, nv = N.u.values, N.v.values
    out_ = pd.Series(np.arange(len(N))).groupby(nu).apply(list).to_dict()
    K, A_ = [], []
    for k in range(len(N)):
        for j in out_.get(nv[k], []):
            K.append(k); A_.append(j)
    K, A_ = np.array(K), np.array(A_)
    turn = np.zeros(len(K), np.int8); ut = np.zeros(len(K), np.int8); how = np.empty(len(K), object)
    newu = (nu[A_] == nv[K]) & (nv[A_] == nu[K])
    ut[newu] = 1; how[newu] = "uturn"
    need = np.flatnonzero(~newu)
    have = need[has1[K[need]] & has2[A_[need]]]
    how[np.setdiff1d(need, have)] = "fallback"
    # pass 1: cost of every candidate pair; distances from every candidate head node (original nodes)
    pairs = []                                                      # (movement, e1, e2, offset)
    for m in have:
        for e1, d1 in C1[K[m]]:
            for e2, d2 in C2[A_[m]]:
                pairs.append((m, e1, e2, d1 + d2))
    Pm = pd.DataFrame(pairs, columns=["m", "e1", "e2", "off"])
    Pm["s"], Pm["t"] = vv[Pm.e1.values], uu[Pm.e2.values]
    Pm["dist"] = np.inf
    Pm.loc[Pm.e1 == Pm.e2, "dist"] = -olen[Pm.e1[Pm.e1 == Pm.e2].values] / 2   # same edge spans the node: best
    Pm.loc[(Pm.e1 != Pm.e2) & (Pm.s == Pm.t), "dist"] = 0.0
    todo = Pm[np.isinf(Pm.dist)]
    srcs = np.unique(todo.s.values)
    for c0 in range(0, len(srcs), 500):
        S = srcs[c0:c0 + 500]
        D = dijkstra(G, directed=True, indices=S, limit=a.reach)
        r = pd.Series(np.arange(len(S)), index=S)
        q = todo[todo.s.isin(S)]
        Pm.loc[q.index, "dist"] = D[r.reindex(q.s.values).values, q.t.values]
    Pm["cost"] = Pm.dist + Pm.off
    best = Pm[np.isfinite(Pm.dist)].sort_values("cost").drop_duplicates("m")
    how[np.setdiff1d(have, best.m.values)] = "fallback"
    # pass 2: path of the best pair, classified step by step
    bs = best[(best.e1 != best.e2) & (best.s != best.t)]
    seqs = {}
    for _, r in best[(best.e1 == best.e2)].iterrows():
        seqs[int(r.m)] = [int(r.e1)]
    for _, r in best[(best.e1 != best.e2) & (best.s == best.t)].iterrows():
        seqs[int(r.m)] = [int(r.e1), int(r.e2)]
    srcs = np.unique(bs.s.values)
    for c0 in range(0, len(srcs), 500):
        S = srcs[c0:c0 + 500]
        D, P = dijkstra(G, directed=True, indices=S, limit=a.reach, return_predecessors=True)
        rr = {s_: j for j, s_ in enumerate(S)}
        for _, r in bs[bs.s.isin(S)].iterrows():
            seqs[int(r.m)] = path_seq(int(r.e1), int(r.e2), D, P, rr[int(r.s)])
    for m, sq in seqs.items():
        L_, U_ = classify(sq)
        if A_[m] in inner:                                          # entering a repair connector
            L_ += inner[A_[m]][0]; U_ |= inner[A_[m]][1]
        turn[m], ut[m] = L_, U_
        how[m] = "same_edge" if len(sq) == 1 else ("direct" if len(sq) == 2 else "path")
    how = how.astype(str)

    # chord-bearing definition on the new network (what prepare_data would use without this file), for comparison
    Nl = gpd.read_file(a.net, layer="nodes")
    nlat = dict(zip(Nl.osmid.astype(np.int64), Nl.geometry.y)); nlon = dict(zip(Nl.osmid.astype(np.int64), Nl.geometry.x))
    nb = compass_bearing(np.array([nlat[x] for x in nu]), np.array([nlon[x] for x in nu]),
                         np.array([nlat[x] for x in nv]), np.array([nlon[x] for x in nv]))
    d = (nb[A_] - nb[K]) % 360.0
    turn_c = ((d >= 190) & (d <= 320)).astype(np.int8)
    ut_c = (((d > 170) & (d <= 190)) | newu).astype(np.int8)
    fb = how == "fallback"
    turn[fb], ut[fb] = turn_c[fb], ut_c[fb]
    eid = N.edge_id.values.astype(np.int64)
    outp = a.net.replace(".gpkg", "_turns.npz")
    np.savez_compressed(outp, k=eid[K], a=eid[A_], turn=turn, ut=ut, how=how)
    dec = ~fb & ~newu
    info = {"movements": int(len(K)), "how": dict(Counter(how)),
            "turn_counts": {int(x): int((turn == x).sum()) for x in np.unique(turn)},
            "ut": int(ut.sum()), "links": dict(kind),
            "left_chord": int(turn_c[dec].sum()), "left_orig": int((turn[dec] > 0).sum()),
            "changed_vs_chord": {"left_to_not": int(((turn_c == 1) & (turn == 0) & dec).sum()),
                                 "not_to_left": int(((turn_c == 0) & (turn > 0) & dec).sum()),
                                 "ut_changed": int(((ut_c != ut) & dec).sum())},
            "params": vars(a), "runtime_s": round(time.time() - t0)}
    json.dump(info, open(outp.replace(".npz", ".json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "params"}, indent=1))
    print("wrote", outp)


if __name__ == "__main__":
    main()

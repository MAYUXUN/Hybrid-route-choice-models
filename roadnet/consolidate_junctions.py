"""One node per junction: contract the short links INSIDE junctions of a rebuilt route-choice network.

A junction of a dual carriageway with a street (or of two dual carriageways) is drawn with one node per carriageway,
joined by the short piece of the cross street that runs through the median (a box of four nodes where two dual
carriageways cross). Such a junction is one decision point for a driver; here its nodes become one node:

  candidate link   length < --max-len m, both end nodes are junctions (>= 3 distinct neighbours), not a freeway /
                   ramp (motorway, motorway_link, trunk_link), not a bridge or tunnel (no merging across levels)
  clusters         union-find over the candidates, shortest first; two clusters join only if all their nodes stay
                   within --max-diam m of each other (no chaining along a row of short blocks) AND the merged junction
                   allows no movement it did not allow before: every pair (link entering the cluster, link leaving it)
                   must already be connected through the links inside the cluster, U-turns included, and every link
                   inside the cluster must be shorter than --max-len (a cluster that would swallow a longer link joins
                   two junctions, e.g. two side streets 35 m apart on a frontage road of Geary Blvd) (merging the two
                   nodes of a median opening that is one-way, or of a one-way piece between two junctions, would
                   otherwise create turns that do not exist; movements are never lost by merging)
  new node         centroid of the cluster; links inside the cluster are removed, the others keep their geometry
                   EXACTLY (--geometry keep): a link's end may lie a few m from its node, but its length is the true
                   length. (Moving the ends to the new node - fix3c - made the two carriageways of a dual road overlap
                   along the whole block; adding a piece to the new node - --geometry stub - lengthened every link of a
                   merged junction by up to 20 m at each end; both biased map matching.)
Where a median has NO opening, the cross street meets each carriageway at its own T-junction with no link between
them, so the two T-junctions stay apart (merging them would create left turns across the median).

--ban-moves (fix5e): merge regardless of movements (only the diameter and long-inner-link rules) and ban instead:
<out>_movements.npz lists the movements allowed at every node (those of the input network, plus U-turns back to where
the link came from, allowed as at every other node), <out>_banned.csv the banned ones (for prepare_data.py --movements).

Turn types at the new nodes come from the original network (roadnet/movement_turns.py): the path through the removed
inner links is found on the original network, so going straight through a merged junction stays straight.

Output: --out gpkg (layers nodes, edges; same columns as the input, edge_id 0..n-1, largest strongly connected
component) and <out>_consolidate.json.
Run:  python roadnet/consolidate_junctions.py --net roadnet/data/sf_drive_car_neatfix3.gpkg --out roadnet/data/sf_drive_car_neatfix3c.gpkg
"""
import argparse, json, os, time
import numpy as np, pandas as pd, geopandas as gpd, shapely
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

UTM = 32610
FIXED = ("motorway", "motorway_link", "trunk_link")


def flag(x):
    return str(x) not in ("None", "nan", "", "False", "0", "no")


def contract_passthrough(E, drop_uturn_only=False, cont=None):
    """cont(last input edge of i, first input edge of j) -> bool: join i and j only if it is True (--ban-moves: the
    two pieces must meet at the same input node, so a joined link never jumps through a merged junction).
    Join the two links through every node that offers no choice: exactly two neighbours A, B, the same
    direction pattern on both sides (A->n, n->B only; or both directions on both sides) and the same street (road
    class and name) on all links there: a freeway is never joined with its ramp (e.g. where the network is cut at the
    Bay Bridge) and two streets meeting at a corner stay two links. Repeated until none is left.
    Where the pattern changes (two-way A - n, one-way n -> B, or the reverse) the node is KEPT by default: the piece
    n -> A (resp. B -> n) can then only be used with a U-turn at n or by trips starting / ending on it. In 62 of 83
    such places on fix3 the original network has the same pattern (real), in 21 the one-way side is two-way in the
    original (a lost direction to fix in stage 2). --drop-uturn-only drops that piece and joins A -> n -> B."""
    E = E.copy()
    E["_coords"] = [shapely.get_coordinates(g) for g in E.geometry.values]
    E["orig_edges"] = E.orig_edges.fillna("").astype(str)
    E["_ids"] = [[int(y) for y in str(x).split()] for x in E.in_ids]   # input edge_ids a link is made of
    rows = {i: r for i, r in enumerate(E.drop(columns="geometry").to_dict("records"))}
    out_, in_ = {}, {}
    for i, r in rows.items():
        out_.setdefault(r["u"], set()).add(i); in_.setdefault(r["v"], set()).add(i)
    nxt = max(rows) + 1
    removed = stubs = 0
    gap_kept = set()                                   # (last input edge of i, first input edge of j) refused
    dropped_ids = []

    def can(i, j):
        r = cont is None or cont(rows[i]["_ids"][-1], rows[j]["_ids"][0])
        if not r:
            gap_kept.add((rows[i]["_ids"][-1], rows[j]["_ids"][0]))
        return r

    def drop(x):
        dropped_ids.extend(rows[x]["_ids"])
        out_[rows[x]["u"]].discard(x); in_[rows[x]["v"]].discard(x); del rows[x]

    def join(i, j):
        """link i (A->n) + link j (n->B) -> new link A->B."""
        nonlocal nxt
        ri, rj = rows[i], rows[j]
        big = ri if ri["length"] >= rj["length"] else rj
        r = dict(big)
        r.update(u=ri["u"], v=rj["v"], length=ri["length"] + rj["length"],
                 travel_time=float(ri["travel_time"]) + float(rj["travel_time"]), src="passthrough", line=-1,
                 bridge=ri["bridge"] if str(ri["bridge"]) not in ("None", "nan", "") else rj["bridge"],
                 tunnel=ri["tunnel"] if str(ri["tunnel"]) not in ("None", "nan", "") else rj["tunnel"],
                 orig_edges=" ".join(sorted(set(ri["orig_edges"].split()) | set(rj["orig_edges"].split()), key=int)),
                 _coords=np.vstack([ri["_coords"], rj["_coords"][1:] if np.allclose(ri["_coords"][-1], rj["_coords"][0])
                                    else rj["_coords"]]), _ids=ri["_ids"] + rj["_ids"])
        r["speed_kph"] = r["length"] / max(r["travel_time"], 1e-6) * 3.6
        for x in (i, j):
            out_[rows[x]["u"]].discard(x); in_[rows[x]["v"]].discard(x); del rows[x]
        k = nxt; nxt += 1
        rows[k] = r; out_.setdefault(r["u"], set()).add(k); in_.setdefault(r["v"], set()).add(k)

    changed = True
    while changed:
        changed = False
        for n in list(set(out_) | set(in_)):
            I, O = in_.get(n, set()), out_.get(n, set())
            if not I or not O:
                continue
            nb = {rows[x]["u"] for x in I} | {rows[x]["v"] for x in O}
            if len(nb) != 2 or n in nb:
                continue
            A, B = sorted(nb)
            ins = {rows[x]["u"]: x for x in I}; outs = {rows[x]["v"]: x for x in O}
            if len(ins) != len(I) or len(outs) != len(O):         # parallel links: keep the node
                continue
            if len({(str(rows[x]["highway"]), str(rows[x]["name"])) for x in I | O}) > 1:
                continue                                           # different road class or street: keep the node
            if set(ins) == {A, B} and set(outs) == {A, B}:          # two-way on both sides
                if can(ins[A], outs[B]) and can(ins[B], outs[A]):
                    join(ins[A], outs[B]); join(ins[B], outs[A]); removed += 1; changed = True
            elif len(I) == 1 and len(O) == 1 and set(ins) != set(outs):   # one-way chain A -> n -> B
                if can(next(iter(I)), next(iter(O))):
                    join(next(iter(I)), next(iter(O))); removed += 1; changed = True
            elif drop_uturn_only and len(ins) == 1 and len(outs) == 2:
                # two-way A - n, one-way n -> B: n -> A can only be entered by a U-turn at n -> drop it, join A -> B
                (src_,) = ins
                if can(ins[src_], outs[({A, B} - {src_}).pop()]):
                    drop(outs[src_]); join(ins[src_], outs[({A, B} - {src_}).pop()])
                    removed += 1; stubs += 1; changed = True
            elif drop_uturn_only and len(ins) == 2 and len(outs) == 1:
                # one-way A -> n, two-way n - B: B -> n can only continue by a U-turn at n -> drop it, join A -> B
                (dst,) = outs
                if can(ins[({A, B} - {dst}).pop()], outs[dst]):
                    drop(ins[dst]); join(ins[({A, B} - {dst}).pop()], outs[dst])
                    removed += 1; stubs += 1; changed = True
    R = pd.DataFrame.from_dict(rows, orient="index")
    geo = [shapely.LineString(c) for c in R.pop("_coords")]
    R["in_ids"] = [" ".join(map(str, x)) for x in R.pop("_ids")]
    R = gpd.GeoDataFrame(R, geometry=geo, crs=E.crs).reset_index(drop=True)
    R["len"] = R.geometry.length
    print(f"  of which direction-change nodes (U-turn-only piece dropped): {stubs:,}", flush=True)
    if cont is not None:
        print(f"  joins refused because the pieces do not meet at one input node: {len(gap_kept):,}", flush=True)
    return R, removed, dropped_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=float, default=25.0)
    ap.add_argument("--max-diam", type=float, default=40.0)
    ap.add_argument("--geometry", default="keep", choices=["keep", "stub"],
                    help="keep: every link keeps its geometry exactly (its end may lie up to --max-diam / 2 m from the "
                         "merged node; lengths stay true). stub: add a straight piece from the old end to the merged node "
                         "(adds up to 2 x 20 m to every link of a merged junction, which biased map matching against "
                         "routes through many merged junctions: 10.2 %% of trips deviated)")
    ap.add_argument("--no-passthrough", dest="passthrough", action="store_false",
                    help="keep nodes that offer no choice (default: join the links through them)")
    ap.add_argument("--drop-uturn-only", action="store_true",
                    help="also join through direction-change nodes, dropping the piece only a U-turn can enter")
    ap.add_argument("--group-merge", action="store_true",
                    help="after the pairwise pass, merge connected SETS of clusters along candidate links at once "
                         "(largest passing set first, same no-new-movement rule): the four nodes of a box where two "
                         "dual carriageways cross are joined by one-way links in a loop, so every pair of them would "
                         "add a movement and is refused, while the whole box adds none")
    ap.add_argument("--group-max-diam", type=float, default=None, help="diameter limit of a group (default --max-diam)")
    ap.add_argument("--group-max-size", type=int, default=8, help="most clusters in one group")
    ap.add_argument("--box-merge", action="store_true",
                    help="after the pairwise pass, merge every directed 3- / 4-cycle of short links (a box where two dual "
                         "carriageways cross, or a one-way loop) as a whole with the clusters of its nodes, if the whole "
                         "adds no movement (same strict rule) and stays within --max-diam. Cycle links: < --box-max-side m, "
                         "not freeway / ramp / bridge / tunnel; their nodes may touch a freeway / ramp / bridge link (the "
                         "cycle itself is at grade). Only cycles: nothing else changes against the pairwise result")
    ap.add_argument("--box-max-side", type=float, default=30.0)
    ap.add_argument("--ban-moves", action="store_true",
                    help="merge also where merging would add movements (only --max-diam and the long-inner-link rule "
                         "apply) and write <out>_movements.npz: the movements k -> a allowed at every node = those the "
                         "input network allows (the end of k's last input piece reaches the start of a's first input "
                         "piece through the input links inside the junction) plus U-turns back to where k came from (a "
                         "two-way street can be turned on); the others are banned (prepare_data.py --movements). "
                         "Pass-through joins only where both pieces meet at one input node.")
    a = ap.parse_args()
    t0 = time.time()
    E = gpd.read_file(a.net, layer="edges").to_crs(UTM).sort_values("edge_id").reset_index(drop=True)
    N = gpd.read_file(a.net, layer="nodes").to_crs(UTM)
    nid = N.osmid.astype(np.int64).values
    pos = dict(zip(nid, zip(N.geometry.x, N.geometry.y)))
    E["len"] = E.geometry.length
    hw = E.highway.astype(str)
    fixed = np.array([any(f in h for f in FIXED) for h in hw])
    level = np.array([flag(b) or flag(t) for b, t in zip(E.bridge, E.tunnel)])
    und = pd.DataFrame({"a": np.r_[E.u, E.v], "b": np.r_[E.v, E.u]})
    deg = und[und.a != und.b].drop_duplicates().groupby("a").size()
    du, dv = deg.reindex(E.u).fillna(0).values, deg.reindex(E.v).fillna(0).values
    # nodes touched by freeway / bridge / tunnel links are not merged (interchanges, grade separations)
    keep_node = set(E.u[fixed | level]) | set(E.v[fixed | level])
    cand = np.flatnonzero((E.len.values < a.max_len) & (du >= 3) & (dv >= 3) & ~fixed & ~level
                          & ~E.u.isin(keep_node).values & ~E.v.isin(keep_node).values & (E.u.values != E.v.values))
    cand = cand[np.argsort(E.len.values[cand])]
    parent = {}
    members = {}
    out_of = E.groupby("u").groups; in_of = E.groupby("v").groups
    Eu, Ev = E.u.values.astype(np.int64), E.v.values.astype(np.int64)

    def adds_moves(m, moves=True, max_inner=None):
        """True if merging the nodes m into one node would allow a movement (entering link -> leaving link) that the
        links inside m do not already connect. moves=False: only the long-inner-link rule (--ban-moves).
        max_inner: longest allowed link inside m (default --max-len; --box-max-side for --box-merge)."""
        lim = a.max_len if max_inner is None else max_inner
        m = set(m)
        adj = {}
        for x in m:
            for i in out_of.get(x, []):
                if Ev[i] in m:
                    if E.len.values[i] >= lim:
                        return dict(k=int(E.edge_id[i]), a=-1, move=f"long inner link {E.name[i]} ({E.len.values[i]:.0f} m)",
                                    uturn=False, x=round(float(pos[x][0]), 1), y=round(float(pos[x][1]), 1))
                    adj.setdefault(x, []).append(Ev[i])
        if not moves:
            return None
        ins = [i for x in m for i in in_of.get(x, []) if Eu[i] not in m]           # links entering m
        outs = [i for x in m for i in out_of.get(x, []) if Ev[i] not in m]         # links leaving m
        for h in {Ev[i] for i in ins}:
            seen, st = {h}, [h]
            while st:
                y = st.pop()
                for z in adj.get(y, []):
                    if z not in seen:
                        seen.add(z); st.append(z)
            miss = [o for o in outs if Eu[o] not in seen]
            if miss:
                k = next(i for i in ins if Ev[i] == h); o = miss[0]
                return dict(k=int(E.edge_id[k]), a=int(E.edge_id[o]), move=f"{E.name[k]} -> {E.name[o]}",
                            uturn=bool(Ev[o] == Eu[k]), x=round(float(pos[h][0]), 1), y=round(float(pos[h][1]), 1))
        return None
    refused_moves = 0
    refused_list = []

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x]); x = parent[x]
        return x
    rejected = 0
    for i in cand:
        ru, rv = find(int(E.u[i])), find(int(E.v[i]))
        if ru == rv:
            continue
        mu, mv = members.get(ru, [ru]), members.get(rv, [rv])
        P = np.array([pos[x] for x in mu + mv])
        if np.max(np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1))) > a.max_diam:
            rejected += 1; continue
        why = adds_moves(mu + mv, not a.ban_moves)
        if why:
            refused_moves += 1; refused_list.append(why); continue
        parent[rv] = ru; members[ru] = mu + mv; members.pop(rv, None)
    n_pair_clusters = sum(1 for m in members.values() if len(m) > 1)

    def diam(nodes):
        P = np.array([pos[x] for x in nodes])
        return float(np.max(np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1)))) if len(P) > 1 else 0.0
    box_list, box_refused = [], []
    if a.box_merge:
        okl = ~fixed & ~level & (Eu != Ev) & (E.len.values < a.box_max_side)
        outn = {}
        for i in np.flatnonzero(okl):
            outn.setdefault(int(Eu[i]), set()).add(int(Ev[i]))
        cyc = {}
        for x0 in outn:
            for b in outn[x0]:
                for c in outn.get(b, ()):
                    if c in (x0, b):
                        continue
                    if x0 in outn.get(c, ()):
                        cyc.setdefault(frozenset((x0, b, c)), 3)
                    for d in outn.get(c, ()):
                        if d not in (x0, b, c) and x0 in outn.get(d, ()):
                            cyc.setdefault(frozenset((x0, b, c, d)), 4)
        tri = [k for k, n in cyc.items() if n == 3]
        cycles = sorted([k for k, n in cyc.items() if n == 3 or not any(t <= k for t in tri)], key=lambda k: (len(k), sorted(k)))
        print(f"box merge: {len(cycles)} cycles ({sum(len(k) == 4 for k in cycles)} of 4 nodes)", flush=True)
        changed = True
        while changed:                             # a merge can let a neighbouring cycle pass: repeat
            changed = False
            for cy in cycles:
                roots = sorted({find(x) for x in cy})
                if len(roots) == 1:
                    continue
                nodes = [x for r in roots for x in members.get(r, [r])]
                d = diam(nodes)
                w = None if d > a.max_diam else adds_moves(nodes, True, a.box_max_side)
                if d > a.max_diam or w:
                    continue
                r0 = roots[0]
                for r in roots[1:]:
                    parent[r] = r0; members.pop(r, None)
                members[r0] = nodes
                c0 = np.mean([pos[x] for x in cy], axis=0)
                box_list.append(dict(k=len(cy), nodes=len(nodes), diam=round(d, 1), x=round(float(c0[0]), 1), y=round(float(c0[1]), 1)))
                changed = True
        for cy in cycles:                          # cycles left: why
            roots = sorted({find(x) for x in cy})
            if len(roots) == 1:
                continue
            nodes = [x for r in roots for x in members.get(r, [r])]
            d = diam(nodes)
            w = adds_moves(nodes, True, a.box_max_side) if d <= a.max_diam else None
            c0 = np.mean([pos[x] for x in cy], axis=0)
            box_refused.append(dict(k=len(cy), diam=round(d, 1), x=round(float(c0[0]), 1), y=round(float(c0[1]), 1),
                                    why=f"diameter {d:.0f} m" if d > a.max_diam else (
                                        "long inner link" if w and w["a"] == -1 else ("adds movement " + w["move"]) if w else "?")))
        print(f"box merge: {len(box_list)} merged, {len(box_refused)} left", flush=True)
    group_list = []
    GD = a.group_max_diam or a.max_diam
    if a.group_merge:
        def mem(r):
            return members.get(r, [r])
        while True:                                # rounds: a merge changes the clusters, so search again
            nbr = {}
            for i in cand:
                ru, rv = find(int(E.u[i])), find(int(E.v[i]))
                if ru != rv:
                    nbr.setdefault(ru, set()).add(rv); nbr.setdefault(rv, set()).add(ru)
            found = []                             # (n nodes, -diameter, set of roots)
            seen_sets = set()
            frontier = [frozenset([r]) for r in nbr]
            for k in range(2, a.group_max_size + 1):
                nf = set()
                for S in frontier:
                    for z in set().union(*(nbr[r] for r in S)) - S:
                        T = S | {z}
                        if T in seen_sets or T in nf:
                            continue
                        nodes = [x for r in T for x in mem(r)]
                        d = diam(nodes)
                        if d > GD:                 # the diameter only grows when clusters are added: prune
                            continue
                        nf.add(T)
                        if adds_moves(nodes, not a.ban_moves) is None:
                            found.append((len(nodes), -d, T))
                seen_sets |= nf
                frontier = nf
                if not nf:
                    break
            if not found:
                break
            found.sort(key=lambda t: (t[0], t[1]), reverse=True)
            used, merged_now = set(), 0
            for n_nodes, negd, T in found:
                if T & used:
                    continue
                used |= T
                roots = sorted(T)
                r0 = roots[0]
                allm = [x for r in roots for x in mem(r)]
                for r in roots[1:]:
                    parent[r] = r0; members.pop(r, None)
                members[r0] = allm
                cxy0 = np.mean([pos[x] for x in allm], axis=0)
                group_list.append(dict(clusters=len(roots), nodes=len(allm), diam=round(-negd, 1),
                                       x=round(float(cxy0[0]), 1), y=round(float(cxy0[1]), 1)))
                merged_now += 1
            print(f"group merge round: {merged_now} groups", flush=True)
    # every candidate link still between two junctions: why it was not merged (for the report / map)
    residual = []
    for i in cand:
        ru, rv = find(int(E.u[i])), find(int(E.v[i]))
        if ru == rv:
            continue
        nodes = members.get(ru, [ru]) + members.get(rv, [rv])
        d = diam(nodes)
        if d > max(a.max_diam, GD if a.group_merge else 0):
            why = f"diameter {d:.0f} m"
        else:
            w = adds_moves(nodes, not a.ban_moves)
            why = ("long inner link" if w["a"] == -1 else "adds movement " + w["move"]
                   + (" (U-turn)" if w["uturn"] else "")) if w else "pair would pass (order)"
        residual.append(dict(edge_id=int(E.edge_id[i]), u=int(E.u[i]), v=int(E.v[i]), length=round(float(E.len.values[i]), 1),
                             name=str(E.name[i]), highway=str(E.highway[i]), reason=why))
    pd.DataFrame(residual).to_csv(a.out.replace(".gpkg", "_residual.csv"), index=False)
    rep = {x: find(x) for x in nid}
    pd.DataFrame({"src_node": list(rep), "junction": list(rep.values())}).to_csv(
        a.out.replace(".gpkg", "_nodemap.csv"), index=False)              # for verify_merge.py
    clusters = {r: m for r, m in members.items() if len(m) > 1}
    cxy = {r: tuple(np.mean([pos[x] for x in m], axis=0)) for r, m in clusters.items()}
    print(f"candidates {len(cand):,}; clusters {len(clusters):,} merging {sum(len(m) for m in clusters.values()):,} nodes "
          f"(size {pd.Series([len(m) for m in clusters.values()]).value_counts().sort_index().to_dict()}); "
          f"joins refused by --max-diam {rejected}, refused because they would add movements {refused_moves}", flush=True)
    # rebuild links
    U = np.array([rep[int(x)] for x in E.u]); V = np.array([rep[int(x)] for x in E.v])
    inner = U == V
    geoms = []
    for i in range(len(E)):
        c = shapely.get_coordinates(E.geometry.values[i])
        if a.geometry == "stub":
            if U[i] in cxy and np.hypot(*(c[0] - cxy[U[i]])) > 0.01:
                c = np.vstack([cxy[U[i]], c])
            if V[i] in cxy and np.hypot(*(c[-1] - cxy[V[i]])) > 0.01:
                c = np.vstack([c, cxy[V[i]]])
        geoms.append(shapely.LineString(c))
    E2 = E.copy()
    E2["u"], E2["v"] = U, V
    E2 = gpd.GeoDataFrame(E2.drop(columns="geometry"), geometry=geoms, crs=UTM)
    E2 = E2[~inner].reset_index(drop=True)
    E2["in_ids"] = E2.edge_id.astype(str)                      # input edge_ids a link is made of (verify_merge.py)
    npass, dropped_ids = 0, []
    if a.passthrough:
        src_u = dict(zip(E.edge_id.astype(int), Eu)); src_v = dict(zip(E.edge_id.astype(int), Ev))
        E2, npass, dropped_ids = contract_passthrough(
            E2, a.drop_uturn_only, (lambda p, q: src_v[p] == src_u[q]) if a.ban_moves else None)
        print(f"pass-through nodes removed: {npass:,} -> links {len(E2):,}", flush=True)
    # largest strongly connected component
    nodes = np.unique(np.r_[E2.u, E2.v]); ix = {n: k for k, n in enumerate(nodes)}
    A = sp.csr_matrix((np.ones(len(E2)), ([ix[x] for x in E2.u], [ix[x] for x in E2.v])), shape=(len(nodes), len(nodes)))
    _, lab = connected_components(A, directed=True, connection="strong")
    big = np.bincount(lab).argmax()
    ok = (lab[[ix[x] for x in E2.u]] == big) & (lab[[ix[x] for x in E2.v]] == big)
    dropped = int((~ok).sum())
    E2 = E2[ok].sort_values(["u", "v"]).reset_index(drop=True)
    used = np.unique(np.r_[E2.u, E2.v]); newid = {n: k for k, n in enumerate(used)}
    E2["u"], E2["v"] = E2.u.map(newid), E2.v.map(newid)
    E2["key"] = E2.groupby(["u", "v"]).cumcount()
    E2["edge_id"] = np.arange(len(E2))
    E2["length"] = E2.geometry.length
    E2["travel_time"] = E2.length / (pd.to_numeric(E2.speed_kph, errors="coerce").fillna(40) / 3.6)
    E2 = E2.drop(columns="len")
    nxy = np.array([cxy.get(n, pos.get(n)) for n in used])
    ng = gpd.GeoSeries(gpd.points_from_xy(nxy[:, 0], nxy[:, 1]), crs=UTM).to_crs(4326)
    dg = pd.Series(np.r_[E2.u.values, E2.v.values]).value_counts()
    N2 = gpd.GeoDataFrame({"osmid": np.arange(len(used)), "x": ng.x.values, "y": ng.y.values,
                           "street_count": dg.reindex(np.arange(len(used)), fill_value=0).values,
                           "in_nodes": [" ".join(map(str, sorted(clusters.get(n, [n])))) for n in used]}, geometry=ng.values)
    if os.path.exists(a.out):
        os.remove(a.out)
    N2.to_file(a.out, layer="nodes", driver="GPKG")
    E2.to_crs(4326).to_file(a.out, layer="edges", driver="GPKG")
    mvinfo = None
    if a.ban_moves:
        # allowed movements k -> a at every node (same definition as verify_merge.py): the input network connects the
        # end of k's last input piece to the start of a's first input piece through input links inside the junction,
        # or a goes back to where k came from (U-turn on a two-way street: allowed as at every other node)
        su_ = dict(zip(E.edge_id.astype(int), Eu)); sv_ = dict(zip(E.edge_id.astype(int), Ev))
        adjm = {}
        for i in np.flatnonzero(inner):
            adjm.setdefault(int(Eu[i]), []).append(int(Ev[i]))
        rc = {}

        def reach(x):
            if x not in rc:
                seen, st = {x}, [x]
                while st:
                    y = st.pop()
                    for z in adjm.get(y, []):
                        if z not in seen:
                            seen.add(z); st.append(z)
                rc[x] = seen
            return rc[x]
        comps = [[int(y) for y in str(s).split()] for s in E2.in_ids]
        u2, v2, eid2 = E2.u.values, E2.v.values, E2.edge_id.values
        by_u2 = {}
        for j, x in enumerate(u2):
            by_u2.setdefault(x, []).append(j)
        Km, Am, cnt, ban = [], [], dict(total=0, input=0, uturn_added=0, banned=0), []
        for k in range(len(E2)):
            x = int(sv_[comps[k][-1]])
            for j in by_u2.get(v2[k], []):
                if j == k:
                    continue
                cnt["total"] += 1
                if int(su_[comps[j][0]]) in reach(x):
                    cnt["input"] += 1
                elif v2[j] == u2[k]:
                    cnt["uturn_added"] += 1
                else:
                    cnt["banned"] += 1
                    n = int(v2[k])
                    ban.append(dict(node=n, lon=float(N2.x[n]), lat=float(N2.y[n]), k=int(eid2[k]), a=int(eid2[j]),
                                    move=f"{E2.name.values[k]} -> {E2.name.values[j]}"))
                    continue
                Km.append(int(eid2[k])); Am.append(int(eid2[j]))
        np.savez_compressed(a.out.replace(".gpkg", "_movements.npz"), k=np.array(Km, np.int64), a=np.array(Am, np.int64))
        pd.DataFrame(ban, columns=["node", "lon", "lat", "k", "a", "move"]).to_csv(
            a.out.replace(".gpkg", "_banned.csv"), index=False)
        mvinfo = dict(cnt, allowed=len(Km), nodes_with_bans=len({b["node"] for b in ban}))
        print("movements:", mvinfo, flush=True)
    info = {"params": vars(a), "input_edges": int(len(E)), "candidates": int(len(cand)), "clusters": len(clusters),
            "nodes_merged": int(sum(len(m) for m in clusters.values())), "inner_links_removed": int(inner.sum()),
            "passthrough_nodes_removed": npass, "uturn_only_links_dropped": dropped_ids,
            "joins_refused_diam": rejected, "joins_refused_moves": refused_moves, "refused_examples": refused_list,
            "clusters_after_pairwise": n_pair_clusters, "group_merges": len(group_list), "groups": group_list,
            **({"box_merges": len(box_list), "boxes": box_list, "boxes_left": box_refused} if a.box_merge else {}),
            "residual_candidates": len(residual),
            "residual_reasons": {k: int(v) for k, v in pd.Series([r["reason"].split(" ")[0] for r in residual], dtype=str).value_counts().items()},
            "scc_links_dropped": dropped, "edges": int(len(E2)), "nodes": int(len(N2)),
            **({"movements": mvinfo} if mvinfo is not None else {}),
            "runtime_s": round(time.time() - t0)}
    json.dump(info, open(a.out.replace(".gpkg", "_consolidate.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "params"}))


if __name__ == "__main__":
    main()

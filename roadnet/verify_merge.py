"""Exact check of consolidate_junctions.py: is the merged network (--net) topologically the network it was made from
(--src), with only (a) the nodes of each junction merged and (b) pass-through nodes removed?

Uses the bookkeeping the merge writes: edges.in_ids (the --src links a link is made of, in driving order) and
nodes.in_nodes (the --src nodes a node stands for). Counts
  lost_links        --src links neither in some link's in_ids nor inside a merged junction (both ends in it)
  chain_errors      a link whose in_ids do not form a path from its u to its v
  added             movements k -> a at a node of --net that --src does not allow: the end node of k's last piece
                    cannot reach the start node of a's first piece through --src links inside the junction
                    (separately: U-turns, a back to where k came from)
  lost_moves        movements of --src through a removed pass-through node other than straight on. Expected: only
                    U-turns where nothing else meets - back to where k came from, or into the median opening of a dual
                    carriageway whose two junction nodes were merged and then had only the road ahead and behind
                    (counted as uturns_at_removed_passthrough_nodes); anything else is reported
Uses <net>_nodemap.csv (every --src node -> its junction) for links inside junctions that were then removed as
pass-through nodes.
Position-free: unlike validate_neat.py it does not depend on where geometries run near a merged junction.
Run:  python roadnet/verify_merge.py --src roadnet/data/sf_drive_car_neatfix4.gpkg --net roadnet/data/sf_drive_car_neatfix4c.gpkg
"""
import argparse, json, os
from collections import defaultdict
import numpy as np, pandas as pd, geopandas as gpd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--net", required=True)
    a = ap.parse_args()
    S = gpd.read_file(a.src, layer="edges", ignore_geometry=True)
    N = gpd.read_file(a.net, layer="edges", ignore_geometry=True)
    Nn = gpd.read_file(a.net, layer="nodes", ignore_geometry=True)
    su = dict(zip(S.edge_id.astype(int), S.u.astype(int))); sv = dict(zip(S.edge_id.astype(int), S.v.astype(int)))
    cl = {}
    for nid, ins in zip(Nn.osmid.astype(int), Nn.in_nodes.astype(str)):
        for x in ins.split():
            cl[int(x)] = nid
    members = defaultdict(set)
    for x, n in cl.items():
        members[n].add(x)
    comps = [[int(y) for y in str(s).split()] for s in N.in_ids]
    covered = {e for c in comps for e in c}
    nm = pd.read_csv(a.net.replace(".gpkg", "_nodemap.csv"))
    jn = dict(zip(nm.src_node.astype(int), nm.junction.astype(int)))
    inner = {e for e in su if jn.get(su[e], su[e]) == jn.get(sv[e], sv[e])}
    lost_links = sorted(set(su) - covered - inner)
    chain_err = []
    for i, (c, u, v) in enumerate(zip(comps, N.u.astype(int), N.v.astype(int))):
        ok = cl.get(su[c[0]]) == u and cl.get(sv[c[-1]]) == v and all(sv[c[j]] == su[c[j + 1]] for j in range(len(c) - 1))
        if not ok:
            chain_err.append(int(N.edge_id[i]))
    # movements at every node of the merged network
    adj = defaultdict(list)
    for e in inner:
        adj[su[e]].append(sv[e])
    reach_cache = {}

    def reach(x):
        if x not in reach_cache:
            seen, st = {x}, [x]
            while st:
                y = st.pop()
                for z in adj.get(y, []):
                    if z not in seen:
                        seen.add(z); st.append(z)
            reach_cache[x] = seen
        return reach_cache[x]
    by_v, by_u = defaultdict(list), defaultdict(list)
    for i, (u, v) in enumerate(zip(N.u.astype(int), N.v.astype(int))):
        by_v[v].append(i); by_u[u].append(i)
    added, added_ut, nmov = [], 0, 0
    Nu, Nv = N.u.astype(int).values, N.v.astype(int).values
    for n in set(by_v) & set(by_u):
        for k in by_v[n]:
            x = sv[comps[k][-1]]
            for j in by_u[n]:
                if j == k:
                    continue
                nmov += 1
                y = su[comps[j][0]]
                if y in reach(x):
                    continue
                if Nv[j] == Nu[k]:
                    added_ut += 1
                else:
                    added.append(dict(node=int(n), k=int(N.edge_id[k]), a=int(N.edge_id[j]), move=f"{N.name[k]} -> {N.name[j]}"))
    # movements of --src at removed pass-through nodes (interior nodes of a chain)
    s_out = S.groupby("u").edge_id.apply(lambda s: list(s.astype(int))).to_dict()
    lost_moves, lost_ut = [], 0
    for c in comps:
        for j in range(len(c) - 1):
            n = sv[c[j]]
            for e in s_out.get(n, []):
                if e == c[j + 1]:
                    continue
                if e in inner or jn.get(sv[e], sv[e]) == jn.get(su[c[j]], su[c[j]]):
                    lost_ut += 1
                else:
                    lost_moves.append(dict(node=int(n), k=c[j], a=e))
    res = {"src": a.src, "net": a.net, "src_links": len(su), "net_links": len(N), "inner_links": len(inner),
           "lost_links": len(lost_links), "chain_errors": len(chain_err), "movements_checked": nmov,
           "added": len(added), "added_uturns": added_ut, "lost_moves": len(lost_moves),
           "uturns_at_removed_passthrough_nodes": lost_ut,
           "examples": {"lost_links": lost_links[:20], "chain_errors": chain_err[:20], "added": added[:20], "lost_moves": lost_moves[:20]}}
    json.dump(res, open(a.net.replace(".gpkg", "_verify_merge.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}))
    for k, v in res["examples"].items():
        if v:
            print(k, v[:10])


if __name__ == "__main__":
    main()

"""Stage 3: restore original movements that the simplified network lost (run after neat_stage2.py).

For every original movement k -> a (directly or through short links, <= 60 m: validate_neat.old_moves), U-turns
excluded, that the new network
cannot make within old + --slack m (validate_neat.py test 2), the best pair of new directed edges is found: ea
(heading like k, within --proj m of the point 10 m before the end of k) and eb (heading like a, near the point 10 m
after the start of a), minimising projection distances + gap. If head(ea) != tail(eb) and the two nodes are at most
--max-gap m apart, a straight connector link head(ea) -> tail(eb) is added (deduplicated). Movements into the
connector (from every link ending at its tail node, U-turns excluded) and out of it are added to the allowed
movements. Iterates --rounds times (a repair can expose the next missing step).

Overwrites --net (default roadnet/data/sf_drive_car_neat.gpkg) and its _movements.npz (copies of the input kept in
<--work>/pre_repair/).
Run:  python roadnet/neat_repair.py
"""
import argparse, json, os, shutil, sys
import numpy as np, pandas as pd, geopandas as gpd, shapely

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from validate_neat import load, Router, old_moves  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slack", type=float, default=60.0)
    ap.add_argument("--proj", type=float, default=25.0)
    ap.add_argument("--max-gap", type=float, default=50.0)
    ap.add_argument("--short", type=float, default=40.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--net", default=os.path.join(HERE, "data", "sf_drive_car_neat.gpkg"), help="network to repair (in place)")
    ap.add_argument("--work", default=os.path.join(HERE, "data", "neat"), help="folder for pre_repair/ and repair.json")
    a = ap.parse_args()
    gp = a.net
    mp = gp.replace(".gpkg", "_movements.npz")
    bk = os.path.join(a.work, "pre_repair"); os.makedirs(bk, exist_ok=True)
    shutil.copy(gp, bk); shutil.copy(mp, bk)
    e0, A0, X0, f0, s0 = load(os.path.join(HERE, "data", "sf_drive_car_merged.gpkg"))
    city = X0[:, 1] > 4.1735e6
    S, T = old_moves(e0, f0, city, a.short)
    info = {"turns_tested": int(len(T)), "rounds": []}
    for rnd in range(a.rounds):
        e1, A1, X1, f1, s1 = load(gp)
        R = Router(e1, A1, a.proj)
        gk, ga = S.geometry.values[T.k.values], S.geometry.values[T.a.values]
        d = R.dist(gk, T.atk.values, ga, T.ata.values, T.old.max() + a.slack + 50)
        fail = np.flatnonzero(d > T.old.values + a.slack)
        Ca = R.cands(gk[fail], T.atk.values[fail]); Cb = R.cands(ga[fail], T.ata.values[fail])
        # projection distance of each candidate
        pa = shapely.line_interpolate_point(gk[fail][Ca.q.values], T.atk.values[fail][Ca.q.values])
        pb = shapely.line_interpolate_point(ga[fail][Cb.q.values], T.ata.values[fail][Cb.q.values])
        Ca["pd"] = shapely.distance(pa, R.G[Ca.e.values]); Cb["pd"] = shapely.distance(pb, R.G[Cb.e.values])
        add = {}
        for q, g1 in Ca.groupby("q"):
            g2 = Cb[Cb.q == q]
            if g2.empty:
                continue
            best = None
            for ea, pda in zip(g1.e.values, g1.pd.values):
                h = R.ev[ea]
                for eb, pdb in zip(g2.e.values, g2.pd.values):
                    t = R.eu[eb]
                    if h == t:
                        continue
                    gap = float(np.hypot(*(X1[h] - X1[t])))
                    score = pda + pdb + gap
                    if gap <= a.max_gap and (best is None or score < best[0]):
                        best = (score, h, t, ea, eb, gap)
            if best is not None:
                _, h, t, ea, eb, gap = best
                if (h, t) not in add:
                    add[(h, t)] = (ea, eb, gap, int(fail[q]))
        if not add:
            info["rounds"].append({"failing": int(len(fail)), "connectors": 0}); break
        # append connector links
        E = gpd.read_file(gp, layer="edges"); N = gpd.read_file(gp, layer="nodes")
        nid = N.osmid.values
        have = set(zip(E.u.values, E.v.values))
        add = {k: v for k, v in add.items() if (nid[k[0]], nid[k[1]]) not in have}   # a link there already: no fix
        if not add:
            info["rounds"].append({"failing": int(len(fail)), "connectors": 0}); break
        new = []
        for (h, t), (ea, eb, gap, ti) in add.items():
            g = shapely.LineString([X1[h], X1[t]])
            r = T.iloc[ti]
            new.append(dict(u=nid[h], v=nid[t], oneway=True, name=E.name.values[eb], highway=E.highway.values[eb],
                            length=float(g.length), speed_kph=float(min(E.speed_kph.values[ea], E.speed_kph.values[eb])),
                            bridge=False, tunnel=False, src="repair", line=-1,
                            orig_edges=" ".join(str(int(S.edge_id.values[i])) for i in (int(r.k), int(r.a))),
                            geometry=g))
        C = gpd.GeoDataFrame(new, geometry="geometry", crs=32610).to_crs(4326)
        C["travel_time"] = C.length / (C.speed_kph / 3.6)
        start = int(E.edge_id.max()) + 1
        C["edge_id"] = np.arange(start, start + len(C))
        E2 = pd.concat([E, C], ignore_index=True)
        E2["key"] = E2.groupby(["u", "v"]).cumcount()
        E2 = gpd.GeoDataFrame(E2, geometry="geometry", crs=E.crs)
        os.remove(gp)
        N.to_file(gp, layer="nodes", driver="GPKG"); E2.to_file(gp, layer="edges", driver="GPKG")
        # movements: into the connector from every link ending at its tail, out of it to every link leaving its head
        mv = dict(np.load(mp, allow_pickle=True))
        ks, as_, st = list(mv["k"]), list(mv["a"]), list(mv["status"])
        for c, u, v in zip(C.edge_id.values, C.u.values, C.v.values):
            for k in E2.edge_id[(E2.v == u) & (E2.u != v)].values:
                ks.append(int(k)); as_.append(int(c)); st.append("repair")
            for j in E2.edge_id[(E2.u == v) & (E2.v != u)].values:
                ks.append(int(c)); as_.append(int(j)); st.append("repair")
        np.savez_compressed(mp, k=np.array(ks, np.int64), a=np.array(as_, np.int64), blocked_k=mv["blocked_k"],
                            blocked_a=mv["blocked_a"], status=np.array(st))
        gaps = [v[2] for v in add.values()]
        info["rounds"].append({"failing": int(len(fail)), "connectors": len(add), "gap_m_median": round(float(np.median(gaps)), 1),
                               "gap_m_max": round(float(np.max(gaps)), 1)})
        print(f"round {rnd + 1}: failing turns {len(fail):,}; connectors added {len(add)} "
              f"(gap median {np.median(gaps):.1f} m, max {np.max(gaps):.1f} m)", flush=True)
    json.dump(info, open(os.path.join(a.work, "repair.json"), "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main()

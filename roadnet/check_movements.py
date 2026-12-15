"""Junction checks of a rebuilt route-choice network against OSM (sf_drive_car_merged), complementing validate_neat.py
(which tests that every OSM movement still exists = LOST movements):

1. ADDED movements: every movement k -> a of the new network (k ends where a starts) must exist in OSM. A point
   min(25 m, half) before the end of k and a point min(25 m, half) after the start of a are projected on OSM edges
   heading the same way (within 60 deg, <= --proj m, as validate_neat.py does) and the OSM distance between them is
   compared with the new one; added = OSM distance > new + --slack (e.g. a left turn that OSM only allows by going
   round a block, or none at all). U-turns are skipped here (a ends where k starts, or the direction reverses by
   > 150 deg). Street links only (no freeways / freeway ramps / trunk ramps), inside the city (> 37.708 N).
2. TWO-STREET links: a link that follows one OSM street and then turns into another (e.g. neatnet's 427 m
   "Noe Street" = Market St Castro -> 16th + Noe St 16th -> 17th). Samples every 5 m (not the first / last 30 m) take
   the name of the nearest OSM edge within 8 m running along them; flagged if two names each cover >= 30 m, their
   mean directions differ by > 30 deg (a street that only changes its name keeps its direction) AND an OSM junction
   (node with >= 3 neighbours) lies within 12 m of the link where it passes from one street to the other (an OSM road
   that bends round a corner and changes its name there without a junction, e.g. April Ave / Southcliff Ave, is real).
Outputs (--out dir): movecheck.json, movecheck_added.gpkg (points at the junction), movecheck_twostreet.gpkg (links).
Run:  python roadnet/check_movements.py --net roadnet/data/sf_drive_car_neatfix4.gpkg --out roadnet/data/neat_fix4
"""
import argparse, ast, json, os, time
import numpy as np, pandas as pd, geopandas as gpd, shapely

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from validate_neat import load, Router


def first(x):
    s = str(x)
    if s.startswith("["):
        try:
            return str(ast.literal_eval(s)[0])
        except Exception:
            return s
    return s


def added_moves(e0, A0, e1, f1, X1, a):
    city1 = X1[:, 1] > 4.1735e6
    S = e1[~f1 & city1[e1.ui.values] & city1[e1.vi.values]].reset_index(drop=True)
    L = S.geometry.length.values
    by_u = S.groupby("ui").groups
    K, Aa = [], []
    for k in range(len(S)):
        for j in by_u.get(S.vi[k], []):
            if j != k and S.vi[j] != S.ui[k]:
                K.append(k); Aa.append(j)
    K, Aa = np.array(K), np.array(Aa)
    atk = L[K] - np.minimum(25.0, L[K] / 2); ata = np.minimum(25.0, L[Aa] / 2)
    pk = shapely.get_coordinates(shapely.line_interpolate_point(S.geometry.values[K], atk))
    pa = shapely.get_coordinates(shapely.line_interpolate_point(S.geometry.values[Aa], ata))
    node = shapely.get_coordinates(shapely.get_point(S.geometry.values[K], -1))
    v1, v2 = node - pk, pa - node
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    keep = cos > np.cos(np.radians(150))
    K, Aa, atk, ata = K[keep], Aa[keep], atk[keep], ata[keep]
    new = (L[K] - atk) + ata
    R = Router(e0, A0, a.proj)
    t0 = time.time()
    d = R.dist(S.geometry.values[K], atk, S.geometry.values[Aa], ata, float(new.max() + a.slack + 50))
    fail = d > new + a.slack
    print(f"added: {len(K):,} movements of the new network (U-turns skipped); not in OSM: {int(fail.sum()):,} "
          f"(OSM distance infinite {int((fail & np.isinf(d)).sum())}) [{time.time() - t0:.0f} s]", flush=True)
    F = pd.DataFrame({"k": S.edge_id.values[K[fail]], "a": S.edge_id.values[Aa[fail]],
                      "move": [f"{S.name.values[x]} -> {S.name.values[y]}" for x, y in zip(K[fail], Aa[fail])],
                      "k_src": S.src.values[K[fail]] if "src" in S else "", "a_src": S.src.values[Aa[fail]] if "src" in S else "",
                      "new": new[fail], "osm": d[fail]})
    g = gpd.GeoDataFrame(F, geometry=shapely.points(node[keep][fail]), crs=32610)
    return g, int(len(K))


def two_street(e0, X0, e1, f1, a):
    und = pd.DataFrame({"a": np.r_[e0.ui.values, e0.vi.values], "b": np.r_[e0.vi.values, e0.ui.values]})
    deg = und[und.a != und.b].drop_duplicates().groupby("a").size()
    J = deg.index.values[deg.values >= 3]
    jpts = shapely.points(X0[J]); jtree = shapely.STRtree(jpts)
    O = e0[e0.geometry.length > 0].reset_index(drop=True)
    og = O.geometry.values; tree = shapely.STRtree(og)
    oname = np.array([first(x) for x in O.name.values])
    S = e1[~f1 & (e1.geometry.length > 60 + 2 * 30)].reset_index(drop=True)
    rows = []
    for i, g in enumerate(S.geometry.values):
        Lg = g.length
        at = np.arange(30.0, Lg - 30.0, 5.0)
        p = shapely.line_interpolate_point(g, at)
        t = shapely.get_coordinates(shapely.line_interpolate_point(g, at + 1)) - shapely.get_coordinates(shapely.line_interpolate_point(g, at - 1))
        qi, oj = tree.query(p, predicate="dwithin", distance=8.0)
        if len(qi) == 0:
            continue
        s = shapely.line_locate_point(og[oj], p[qi])
        ot = shapely.get_coordinates(shapely.line_interpolate_point(og[oj], s + 1)) - shapely.get_coordinates(shapely.line_interpolate_point(og[oj], s - 1))
        c = np.abs((ot * t[qi]).sum(1)) / (np.linalg.norm(ot, axis=1) * np.linalg.norm(t[qi], axis=1) + 1e-9)
        dd = shapely.distance(p[qi], og[oj])
        D = pd.DataFrame({"q": qi, "o": oj, "d": dd, "ok": c > 0.7})
        D = D[D.ok].sort_values("d").drop_duplicates("q")
        nm = oname[D.o.values]
        good = ~pd.Series(nm).isin(["None", "nan", ""]).values
        D, nm = D[good], nm[good]
        if len(D) == 0:
            continue
        cnt = pd.Series(nm).value_counts() * 5.0
        big = cnt[cnt >= 30.0].index.tolist()
        if len(big) < 2:
            continue
        dirs = {}
        for b in big:
            q = D.q.values[nm == b]
            v = t[q] / (np.linalg.norm(t[q], axis=1, keepdims=True) + 1e-9)
            m = v.mean(0); dirs[b] = m / (np.linalg.norm(m) + 1e-9)
        bad = [(x, y) for ii, x in enumerate(big) for y in big[ii + 1:] if dirs[x] @ dirs[y] < np.cos(np.radians(30))]
        if bad:
            x, y = bad[0]
            qx, qy = D.q.values[nm == x], D.q.values[nm == y]
            # where it passes from one street to the other: between the last sample of one name and the first of the other
            lo, hi = (at[qx].max(), at[qy].min()) if at[qx].mean() < at[qy].mean() else (at[qy].max(), at[qx].min())
            lo, hi = min(lo, hi) - 10, max(lo, hi) + 10
            jj = jtree.query(g, predicate="dwithin", distance=12.0)
            sj = shapely.line_locate_point(g, jpts[jj]) if len(jj) else np.array([])
            hit = jj[(sj >= max(lo, 20.0)) & (sj <= min(hi, Lg - 20.0))] if len(jj) else jj
            if len(hit) == 0:
                continue
            jp = jpts[hit[0]]
            rows.append(dict(edge_id=int(S.edge_id[i]), name=str(S.name[i]), src=str(S.src[i]) if "src" in S else "",
                             streets=f"{x} ({cnt[x]:.0f} m) + {y} ({cnt[y]:.0f} m)", length=round(Lg, 1),
                             turn_x=float(jp.x), turn_y=float(jp.y), geometry=g))
    G = gpd.GeoDataFrame(rows, geometry="geometry", crs=32610) if rows else gpd.GeoDataFrame(
        {"edge_id": [], "name": [], "src": [], "streets": [], "length": [], "turn_x": [], "turn_y": []}, geometry=[], crs=32610)
    print(f"two-street links: {len(G)} of {len(S):,} street links > 120 m", flush=True)
    if len(G):
        print(G.drop(columns="geometry").head(20).to_string(index=False), flush=True)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--orig", default=os.path.join(HERE, "data", "sf_drive_car_merged.gpkg"))
    ap.add_argument("--slack", type=float, default=60.0)
    ap.add_argument("--proj", type=float, default=25.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    e0, A0, X0, f0, s0 = load(a.orig)
    e1, A1, X1, f1, s1 = load(a.net)
    ADD, nmov = added_moves(e0, A0, e1, f1, X1, a)
    ADD.to_crs(4326).to_file(os.path.join(a.out, "movecheck_added.gpkg"), driver="GPKG")
    if len(ADD):
        print("  most common:", ADD.move.value_counts().head(10).to_dict(), flush=True)
    TW = two_street(e0, X0, e1, f1, a)
    TW.to_crs(4326).to_file(os.path.join(a.out, "movecheck_twostreet.gpkg"), driver="GPKG")
    res = {"net": a.net, "movements_tested": nmov, "added": int(len(ADD)), "added_osm_inf": int(np.isinf(ADD.osm).sum()) if len(ADD) else 0,
           "two_street_links": int(len(TW)), "two_street": TW.drop(columns="geometry").to_dict("records") if len(TW) else []}
    json.dump(res, open(os.path.join(a.out, "movecheck.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()

"""Does a rebuilt route-choice network represent the SAME trips the way the original network does?

Compares a candidate dataset (attrl/data_city_<tag>, map matched on the candidate network) with attrl/data_city
(original network sf_drive_car_merged) on the trips both contain (same cab, trip id):

  1. turn semantics   left turns per trip (turn feature of prepare_data: u->v chord bearing change 190-320 deg);
                      places where the candidate path turns left but the original path of the same trip has no left
                      turn within --near m ("extra"), and the reverse ("missing").
  2. path geometry    both paths sampled every --step m (link geometries); a sample further than --dev m from the
                      other path is a deviation (the candidate routes the trip along a different street). The first and
                      last --trim m of each path are ignored (trip ends are cut differently on the two networks).
  3. path length      candidate / original matched path length.
Hotspots: deviations and extra / missing left turns are counted per --cell m grid cell (distinct trips), with the
street names of the transitions there.

Outputs in --out (default attrl/results/netcheck/<tag>/): summary.json, trips.csv (per trip), hot_left_extra.csv,
hot_left_missing.csv, hot_dev_new.csv (candidate path away from the original), hot_dev_old.csv (original path away
from the candidate), dev_points.gpkg (all deviation samples, for QGIS).
Run:  python roadnet/compare_paths.py --tag neatfix2 [--sample 0]
"""
import argparse, json, os, sqlite3, time
from collections import Counter, defaultdict
import numpy as np, pandas as pd, geopandas as gpd, shapely

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
UTM = 32610


def load(tag):
    dd = os.path.join(PROJ, "attrl", "data_city" if tag == "old" else f"data_city_{tag}")
    info = json.load(open(os.path.join(dd, "prep_info.json")))
    gpkg = os.path.join(PROJ, info["params"]["network"])
    L = pd.read_csv(os.path.join(dd, "links.csv"))
    n = np.load(os.path.join(dd, "net.npz"), allow_pickle=True)
    z = dict(np.load(os.path.join(dd, "trajs.npz"), allow_pickle=True))
    E = gpd.read_file(gpkg, layer="edges").to_crs(UTM).set_index("edge_id")
    geo = E.geometry.reindex(L.edge_id.values).values
    NL = len(L)
    turn = dict(zip(n["k"].astype(np.int64) * NL + n["a"].astype(np.int64), n["turn"]))
    key = {(str(c), int(t)): i for i, (c, t) in enumerate(zip(z["cab"], z["trip"]))}
    return dict(L=L, geo=geo, turn=turn, z=z, key=key, NL=NL, name=L["name"].fillna("").astype(str).values)


def path(D, i):
    z = D["z"]
    return z["seq"][z["off"][i]:z["off"][i + 1]].astype(np.int64)


def polyline(D, s):
    cs = [shapely.get_coordinates(D["geo"][l]) for l in s]
    return np.vstack([cs[0]] + [c[1:] for c in cs[1:]])


def lefts(D, s):
    """(x, y, 'k name -> a name') of every left turn on path s (at the head of k)."""
    NL, out = D["NL"], []
    for j in range(len(s) - 1):
        if D["turn"].get(int(s[j] * NL + s[j + 1]), 0):
            c = shapely.get_coordinates(D["geo"][s[j]])[-1]
            out.append((c[0], c[1], f"{D['name'][s[j]]} -> {D['name'][s[j + 1]]}"))
    return out


def samples(xy, step, trim):
    line = shapely.LineString(xy)
    Lg = line.length
    if Lg <= 2 * trim + step:
        return np.zeros((0, 2)), Lg
    d = np.arange(trim, Lg - trim, step)
    return shapely.get_coordinates(shapely.line_interpolate_point(line, d)), Lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="candidate: attrl/data_city_<tag>")
    ap.add_argument("--base", default="old")
    ap.add_argument("--sample", type=int, default=0, help="random common trips to check (0 = all)")
    ap.add_argument("--step", type=float, default=10.0)
    ap.add_argument("--dev", type=float, default=35.0)
    ap.add_argument("--trim", type=float, default=150.0)
    ap.add_argument("--near", type=float, default=60.0)
    ap.add_argument("--cell", type=float, default=50.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(PROJ, "attrl", "results", "netcheck", a.tag)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    O, N = load(a.base), load(a.tag)
    common = sorted(set(O["key"]) & set(N["key"]))
    if a.sample and a.sample < len(common):
        rng = np.random.default_rng(0)
        common = [common[i] for i in sorted(rng.choice(len(common), a.sample, replace=False))]
    print(f"common trips {len(common):,} (base {len(O['key']):,}, candidate {len(N['key']):,})", flush=True)
    rows = []
    hot = {k: defaultdict(set) for k in ("left_extra", "left_missing", "dev_new", "dev_old")}
    label = {k: defaultdict(Counter) for k in hot}
    devpts = []
    cell = lambda x, y: (int(x // a.cell), int(y // a.cell))
    for it, k in enumerate(common):
        so, sn = path(O, O["key"][k]), path(N, N["key"][k])
        xo, xn = polyline(O, so), polyline(N, sn)
        lo, ln_ = lefts(O, so), lefts(N, sn)
        # 1. left turns without a counterpart within --near m on the other path
        for A, B, tagk in ((ln_, lo, "left_extra"), (lo, ln_, "left_missing")):
            Bxy = np.array([(x, y) for x, y, _ in B]).reshape(-1, 2)
            for x, y, nm in A:
                if len(Bxy) == 0 or np.hypot(Bxy[:, 0] - x, Bxy[:, 1] - y).min() > a.near:
                    c = cell(x, y); hot[tagk][c].add(it); label[tagk][c][nm] += 1
        # 2. geometric deviation (both directions)
        po, Lo_ = samples(xo, a.step, a.trim)
        pn, Ln_ = samples(xn, a.step, a.trim)
        dmax = {}
        for P_, other, tagk in ((pn, xn, "dev_new"), (po, xo, "dev_old")):
            oth = shapely.LineString(xo if tagk == "dev_new" else xn)
            if len(P_) == 0:
                dmax[tagk] = 0.0; continue
            d = shapely.distance(shapely.points(P_), oth)
            dmax[tagk] = float(d.max())
            bad = d > a.dev
            if bad.any():
                src = N if tagk == "dev_new" else O
                ss = sn if tagk == "dev_new" else so
                for (x, y), dd in zip(P_[bad], d[bad]):
                    c = cell(x, y)
                    if it not in hot[tagk][c]:
                        hot[tagk][c].add(it)
                        j = int(shapely.STRtree(src["geo"][ss]).query_nearest(shapely.Point(x, y))[0])
                        label[tagk][c][src["name"][ss[j]]] += 1
                    devpts.append((x, y, dd, tagk, it))
        rows.append(dict(cab=k[0], trip=k[1], links_old=len(so), links_new=len(sn), len_old=Lo_, len_new=Ln_,
                         left_old=len(lo), left_new=len(ln_), dev_new_max=dmax["dev_new"], dev_old_max=dmax["dev_old"]))
        if it % 20000 == 0:
            print(f"  {it:,} trips ({time.time() - t0:.0f} s)", flush=True)
    T = pd.DataFrame(rows)
    T["len_ratio"] = T.len_new / T.len_old
    T["dev"] = (T.dev_new_max > a.dev) | (T.dev_old_max > a.dev)
    T.to_csv(os.path.join(out, "trips.csv"), index=False)
    to_ll = lambda c: gpd.GeoSeries(gpd.points_from_xy([(c[0] + .5) * a.cell], [(c[1] + .5) * a.cell]), crs=UTM).to_crs(4326).iloc[0]
    S = {"tag": a.tag, "trips": len(T),
         "left_per_trip": {"old": round(T.left_old.mean(), 4), "new": round(T.left_new.mean(), 4)},
         "left_diff_dist": T.eval("left_new - left_old").value_counts().sort_index().to_dict(),
         "trips_more_left": round(float((T.left_new > T.left_old).mean()), 4),
         "trips_fewer_left": round(float((T.left_new < T.left_old).mean()), 4),
         "links_per_trip": {"old": round(T.links_old.mean(), 2), "new": round(T.links_new.mean(), 2)},
         "len_ratio_p1_50_99": [round(float(x), 4) for x in T.len_ratio.quantile([.01, .5, .99])],
         "trips_with_deviation": round(float(T.dev.mean()), 4),
         "trips_dev_new_gt": round(float((T.dev_new_max > a.dev).mean()), 4),
         "trips_dev_old_gt": round(float((T.dev_old_max > a.dev).mean()), 4),
         "params": vars(a)}
    for tagk in hot:
        H = sorted(((len(v), c) for c, v in hot[tagk].items()), reverse=True)
        recs = []
        for n_, c in H:
            p = to_ll(c) if len(recs) < 300 else None
            recs.append(dict(trips=n_, lat=round(p.y, 5) if p is not None else None,
                             lon=round(p.x, 5) if p is not None else None, cx=c[0], cy=c[1],
                             what="; ".join(f"{m} ({q})" for m, q in label[tagk][c].most_common(3))))
        pd.DataFrame(recs).to_csv(os.path.join(out, f"hot_{tagk}.csv"), index=False)
        tot = sum(len(v) for v in hot[tagk].values())
        S[f"{tagk}_events"] = tot
        S[f"{tagk}_cells"] = len(H)
        S[f"{tagk}_top10_share"] = round(sum(n_ for n_, _ in H[:10]) / max(tot, 1), 3)
        S[f"{tagk}_cells_ge_100_trips"] = sum(n_ >= 100 for n_, _ in H)
    if devpts:
        D = pd.DataFrame(devpts, columns=["x", "y", "d", "kind", "trip"])
        gpd.GeoDataFrame(D, geometry=gpd.points_from_xy(D.x, D.y), crs=UTM).to_crs(4326).to_file(
            os.path.join(out, "dev_points.gpkg"), driver="GPKG")
    json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in S.items() if k not in ("left_diff_dist", "params")}, indent=1, default=str))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

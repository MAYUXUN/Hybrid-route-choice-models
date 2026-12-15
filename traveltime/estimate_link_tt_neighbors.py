"""Link travel time by calendar date x local hour with neighbour filling of the DELAY RATIO, after Wan & Dodge (2025),
"Revealing drivers' route choice preferences through traffic-aware characterization and evaluation", Journal of
Location Based Services, Sec. 3.2 / 4.2 - a simpler alternative to the shrinkage estimate of
estimate_link_tt_by_date.py.

Observations: as estimate_link_tt_by_date.py (two consecutive matched fixes of an occupied trip, the gap split over
the covered links in proportion to the metres covered): per cab fold, date, link, local hour, S (s) and D (m).
Observed speed of a cell s = D / S (space-mean). A cell is OBSERVED when D > 0 and D / length >= --min-cover.
As in the paper, gaps are filled on the delay ratio  d = (v_lim - s) / v_lim  (v_lim = the link's OSM speed,
speed_kph, which osmnx fills by road class where maxspeed is missing), not on the speed itself, because the speed of
one road does not carry over to a road with a different limit. Each (date, link, hour) takes the first rule that
applies:

  1 own        observed: s
  2 similar    mean d of the links SIMILAR to it that are observed in this date and hour; s = v_lim (1 - d).
               Similar (user's choice; the paper uses 1 km and bearing < 60 deg, no class / length condition):
               same road class (OSM highway), midpoints within --radius m, length ratio <= --len-ratio, u->v bearing
               within --angle deg
  3 own days   the link itself, the same hour on the OTHER dates of the same day type (weekday / weekend+holiday),
               pooled (s = sum D / sum S); pooled coverage >= --min-cover
  4 sim days   mean d of similar links over the other dates of the same day type, same hour
  5 class      mean d of all observed cells of the road class, day type and hour (the paper: hourly mean of all
               edges)
  6 all        mean d of all observed cells, day type and hour;   7: free flow (d = 0)
--average time (default since 2026-12-04): rules 2, 4, 5, 6 average the TIME RATIO instead of the delay ratio:
tau = observed time / time at v_lim over the metres covered, pooled over the cells used (sum S / sum (D / v_lim)), and
s = v_lim / tau. The mean of speed-type ratios over-weights fast cells and under-predicts travel time (trip check on
neatfix3c: predicted / observed duration 0.954); the pooled time ratio is the travel-time-consistent average and a
cell covering a few metres weighs little. --average delay = the paper's mean delay ratio.
Differences to the paper: no sequential propagation (filled cells are not used as neighbours: the result would depend
on the order); several days, so rules 3-4 and the day type; space-mean speed instead of the mean of point speeds.
Cross-fitting as estimate_link_tt_by_date.py (same cab folds with --seed 0): tt_s[f] uses only cabs NOT in fold f.

Check: predicted vs observed duration of every connected weekday occupied trip (its cab's fold features, departure
date and hour, partial first / last link), also for --compare DIR (an existing link_tt_date_hour.npz).
Output: <out>/link_tt_date_hour.npz (keys prepare_data.py reads: dates, cabs, cab_fold, tt_s [F, nd, NL, 24];
k_cell = nan, rho = [] placeholders; level [F, nd, NL, 24] int8 = rule used - 1) and <out>/neighbors_info.json.
Run:  python traveltime/estimate_link_tt_neighbors.py --network G.gpkg --mapmatch DIR --out DIR [--compare DIR]
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd, geopandas as gpd, shapely
import scipy.sparse as sp
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
import estimate_link_tt as base
from estimate_link_tt_by_date import accumulate

LEVELS = ["own", "similar", "own_days", "sim_days", "class", "all", "freeflow"]


def similar_matrix(gpkg, L, hw, radius, len_ratio, angle, chunk=1500):
    e = gpd.read_file(gpkg, layer="edges").sort_values("edge_id").to_crs(32610)
    g = e.geometry.values
    mid = shapely.get_coordinates(shapely.line_interpolate_point(g, 0.5, normalized=True))
    d = shapely.get_coordinates(shapely.get_point(g, -1)) - shapely.get_coordinates(shapely.get_point(g, 0))
    brg = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360.0
    rows, cols = [], []
    for c in np.unique(hw):
        idx = np.flatnonzero(hw == c)
        if len(idx) < 2:
            continue
        tree = cKDTree(mid[idx])
        for s in range(0, len(idx), chunk):
            q = idx[s:s + chunk]
            for i, js in zip(q, tree.query_ball_point(mid[q], radius)):
                j = idx[np.array(js, dtype=np.int64)]
                j = j[j != i]
                if not len(j):
                    continue
                r = np.maximum(L[j], L[i]) / np.maximum(np.minimum(L[j], L[i]), 1e-6)
                da = np.abs((brg[j] - brg[i] + 180.0) % 360.0 - 180.0)
                j = j[(r <= len_ratio) & (da <= angle)]
                rows.append(np.full(len(j), i)); cols.append(j)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(L), len(L)))


def fill(Sx, Dx, L, vlim, M, wkend, cls, G, min_cover, average="time"):
    """Sx, Dx [nd, NL, 24] -> speed [nd, NL, 24] float32 (m/s), level [nd, NL, 24] int8. One hour at a time."""
    nd, NL, H = Sx.shape
    spd = np.empty((nd, NL, H), np.float32); lev = np.empty((nd, NL, H), np.int8)
    for h in range(H):
        S_, D_ = Sx[:, :, h].astype(np.float64), Dx[:, :, h].astype(np.float64)
        s = np.full((nd, NL), np.nan); lv = np.full((nd, NL), -1, np.int8)

        def put(val, k, s=s, lv=lv):
            m = np.isnan(s) & np.isfinite(val) & (val > 0)
            s[m] = val[m]; lv[m] = k
        with np.errstate(invalid="ignore", divide="ignore"):
            obs = (D_ > 0) & (S_ > 0) & (D_ / L >= min_cover)
            r = np.where(obs, (D_ / S_) / vlim, 0.0)                      # speed ratio = 1 - delay ratio
            put(np.where(obs, D_ / S_, np.nan), 0)
            if average == "time":
                So_, Fo_ = np.where(obs, S_, 0.0), np.where(obs, D_ / vlim, 0.0)       # observed s, free-flow s
                num = (M @ So_.T).T; den = (M @ Fo_.T).T
                put(np.where(den > 0, vlim * den / np.maximum(num, 1e-9), np.nan), 1)
            else:
                num = (M @ r.T).T; cnt = (M @ obs.T.astype(np.float64)).T
                put(np.where(cnt > 0, num / cnt * vlim, np.nan), 1)
            for wk in (False, True):
                dd = np.flatnonzero(wkend == wk)
                if not len(dd):
                    continue
                So, Do = S_[dd].sum(0)[None] - S_[dd], D_[dd].sum(0)[None] - D_[dd]    # other dates
                ok3 = (Do > 0) & (So > 0)
                s3 = np.where(ok3 & (Do / L >= min_cover), Do / So, np.nan)
                sub_s, sub_l = s[dd], lv[dd]
                m = np.isnan(sub_s) & np.isfinite(s3); sub_s[m] = s3[m]; sub_l[m] = 2
                if average == "time":
                    n4 = (M @ np.where(ok3, So, 0.0).T).T; d4 = (M @ np.where(ok3, Do / vlim, 0.0).T).T
                    v4 = np.where(d4 > 0, vlim * d4 / np.maximum(n4, 1e-9), np.nan)
                else:
                    ro = np.where(ok3, (Do / So) / vlim, 0.0)
                    n4 = (M @ ro.T).T; c4 = (M @ ok3.T.astype(np.float64)).T
                    v4 = np.where(c4 > 0, n4 / c4 * vlim, np.nan)
                m = np.isnan(sub_s) & np.isfinite(v4); sub_s[m] = v4[m]; sub_l[m] = 3
                # class / all: mean ratio of observed cells of this day type and hour
                ob = obs[dd]; rr = r[dd]
                cb = np.broadcast_to(cls, ob.shape)[ob]
                if average == "time":                                       # pooled: free-flow s / observed s
                    fs = np.bincount(cb, (D_[dd] / vlim)[ob], minlength=G); os_ = np.bincount(cb, S_[dd][ob], minlength=G)
                    rc = np.where(os_ > 0, fs / np.maximum(os_, 1e-9), np.nan)
                else:
                    cs = np.bincount(cb, rr[ob], minlength=G); cc = np.bincount(cb, minlength=G)
                    rc = np.where(cc > 0, cs / np.maximum(cc, 1), np.nan)
                v5 = np.broadcast_to(rc[cls] * vlim, sub_s.shape)
                m = np.isnan(sub_s) & np.isfinite(v5); sub_s[m] = v5[m]; sub_l[m] = 4
                if average == "time":
                    ra = (D_[dd] / vlim)[ob].sum() / S_[dd][ob].sum() if ob.any() else np.nan
                else:
                    ra = rr[ob].mean() if ob.any() else np.nan
                v6 = np.broadcast_to(ra * vlim, sub_s.shape)
                m = np.isnan(sub_s) & np.isfinite(v6); sub_s[m] = v6[m]; sub_l[m] = 5
                s[dd], lv[dd] = sub_s, sub_l
        m = np.isnan(s)
        s[m] = np.broadcast_to(vlim, s.shape)[m]; lv[m] = 6
        spd[:, :, h], lev[:, :, h] = s, lv
    return spd, lev


def trip_check(mapmatch, fold_of, L, days, wkend, pace_fn):
    """median APE of predicted vs observed duration, connected weekday occupied trips (>= 120 s, >= 3 links)."""
    t = pd.read_csv(os.path.join(mapmatch, "trips_occupied.csv.gz"),
                    usecols=["cab", "t_start", "duration_s", "connected", "n_edges", "cpath", "start_offset_m", "end_offset_m"])
    t = t[t.connected & (t.n_edges >= 3) & (t.duration_s >= 120)].reset_index(drop=True)
    dn = (t.t_start.values - base.TZ) // 86400
    di = np.searchsorted(days, dn)
    ok = (di < len(days)) & (days[np.minimum(di, len(days) - 1)] == dn)
    t, di = t[ok].reset_index(drop=True), di[ok]
    keep = ~wkend[di]
    t, di = t[keep].reset_index(drop=True), di[keep]
    hr = ((t.t_start.values - base.TZ) % 86400) // 3600
    fo = np.array([fold_of.get(str(c), 0) for c in t.cab.astype(str)])
    paths = [np.array(cp.split(), dtype=np.int64) for cp in t.cpath.astype(str).values]
    res = {}
    for nm, fn in pace_fn.items():
        pred = np.empty(len(t))
        for i, p in enumerate(paths):
            pc = fn(fo[i], di[i], p, hr[i])
            tt = pc * L[p]
            tt[0] -= pc[0] * min(t.start_offset_m.values[i], L[p[0]])
            tt[-1] -= pc[-1] * max(L[p[-1]] - t.end_offset_m.values[i], 0.0)
            pred[i] = tt.sum()
        a = t.duration_s.values
        ape = np.abs(pred - a) / a
        res[nm] = {"trips": int(len(t)), "median_ape": round(float(np.median(ape)), 4), "mape": round(float(ape.mean()), 4),
                   "median_ratio": round(float(np.median(pred / a)), 4)}
        print(f"  trip check {nm}: {res[nm]}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mapmatch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None, help="folder with an existing link_tt_date_hour.npz to check against")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--radius", type=float, default=2000.0)
    ap.add_argument("--len-ratio", type=float, default=1.5)
    ap.add_argument("--angle", type=float, default=45.0)
    ap.add_argument("--min-cover", type=float, default=0.0, help="0 = any observation counts (as the paper)")
    ap.add_argument("--average", default="time", choices=["time", "delay"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    F = a.folds
    L, ff_tt, hw = base.load_links(a.network)
    vlim = L / ff_tt                                                     # m/s
    files = sorted(glob.glob(os.path.join(a.mapmatch, "points", "*.csv.gz")))
    cabs = np.array(sorted(os.path.basename(f)[:-7] for f in files))
    fold = np.empty(len(cabs), np.int8)
    fold[np.random.default_rng(a.seed).permutation(len(cabs))] = np.arange(len(cabs)) % F
    fold_of = {str(c): int(f) for c, f in zip(cabs, fold)}
    M = similar_matrix(a.network, L, hw, a.radius, a.len_ratio, a.angle)
    nsim = np.diff(M.indptr)
    print(f"similar links: median {np.median(nsim):.0f} per link, none for {np.mean(nsim == 0):.1%} "
          f"({time.time() - t0:.0f} s)", flush=True)
    S, D, N, days = accumulate(a, L, fold_of, F)
    nd = len(days)
    wkend = (((days + 3) % 7) >= 5) | np.isin(days, base.HOLIDAYS)
    cn, cls = np.unique(hw, return_inverse=True)
    tt = np.empty((F, nd, len(L), 24), np.float32); lev = np.empty((F, nd, len(L), 24), np.int8)
    for f in range(F):
        oth = [g for g in range(F) if g != f]
        spd, lev[f] = fill(S[oth].sum(0), D[oth].sum(0), L, vlim, M, wkend, cls, len(cn), a.min_cover, a.average)
        tt[f] = L[None, :, None] / spd
        del spd
        print(f"  fold {f}: levels (weekday cells) "
              f"{ {LEVELS[k]: round(float(np.mean(lev[f][~wkend] == k)), 4) for k in range(7)} } ({time.time() - t0:.0f} s)",
              flush=True)
    del S, D
    dates = np.array([str((pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(x))).date()) for x in days])
    np.savez_compressed(os.path.join(a.out, "link_tt_date_hour.npz"), dates=dates, cabs=cabs, cab_fold=fold,
                        k_cell=np.nan, rho=np.array([]), tt_s=tt, level=lev, n_obs=N)
    fns = {"neighbors": lambda f, d, p, h: tt[f, d, p, h] / L[p]}
    if a.compare:
        z = np.load(os.path.join(a.compare, "link_tt_date_hour.npz"))
        tc = z["tt_s"]; assert tc.shape == tt.shape, (tc.shape, tt.shape)
        fns["compare"] = lambda f, d, p, h: tc[f, d, p, h] / L[p]
    chk = trip_check(a.mapmatch, fold_of, L, days, wkend, fns)
    info = {"params": vars(a), "similar_per_link_median": float(np.median(nsim)), "no_similar_share": float(np.mean(nsim == 0)),
            "levels_weekday_cells": {f"fold{f}": {LEVELS[k]: round(float(np.mean(lev[f][~wkend] == k)), 4) for k in range(7)}
                                     for f in range(F)},
            "trip_check": chk, "runtime_s": round(time.time() - t0)}
    json.dump(info, open(os.path.join(a.out, "neighbors_info.json"), "w"), indent=1)
    print(f"wrote {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

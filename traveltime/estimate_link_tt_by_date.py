"""
Link travel time by calendar date x local hour (time-varying route-choice features), cross-fitted.

Same observation model as estimate_link_tt.py (consecutive matched fixes of occupied trips, gap
split over the covered links in proportion to length). Sums S (s) and D (m) are kept per cab fold,
date, link and hour. A (date, link, hour) cell is estimated in log pace as

    log pace = log prior(day type, link, hour) + w * dev
    dev      = D-weighted mean deviation r = log(S/D) - log prior of the cell itself and of the same
               link's hours h-3..h+3 (continuous across midnight), hour h+-j weighted rho_j
    w        = E / (E + k),  E = weighted covered metres / link length (equivalent traversals)

prior = day-type x hour estimate (estimate_link_tt.estimate with k_link / k_cell from its run_info.json).
k and rho_j come from the data (method of moments on weekday cells, leave-one-date-out link-hour pace):
    Var(r | E) = tau2 + sigma2 / E   ->  k = sigma2 / tau2,    rho_j = Cov(r_h, r_h+j) / tau2.

Cross-fitting: cabs are split at random into --folds groups and tt_s[f] (its prior included) is
estimated only from cabs NOT in fold f, so a trip's features never contain its own data (nor its
cab's). tt_s_all uses every cab - for plots and description, not as a route-choice feature.

Output: <out>/link_tt_date_hour.npz
    dates [nd] 'YYYY-MM-DD' (local); cabs, cab_fold; k_cell, rho
    tt_s            [F, nd, NL, 24] float32 s   features for trips of cabs in fold f
    own_share       [F, nd, NL, 24] float16     w (0 = prior only)
    tt_s_all, own_share_all [nd, NL, 24]        all cabs
    n_obs           [nd, NL, 24] uint16         observation intervals touching the link (all cabs)
    obs_idx [n, 3], obs_S, obs_D                all cells with own observations in that exact hour
<out>/date_shrinkage.json                       k, rho and the variance-decomposition table
Usage:  python traveltime/estimate_link_tt_by_date.py --network ... --mapmatch ... --out ...
        (--out must already hold run_info.json from estimate_link_tt.py)
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

import estimate_link_tt as base

HERE = os.path.dirname(os.path.abspath(__file__))
TZ = base.TZ


def accumulate(a, L, cab_fold, F):
    """S, D [F, nd, NL, 24] float32, N [nd, NL, 24] uint16, calendar day numbers."""
    k_gap, max_kmh, max_trip_min, min_trip_kmh = 300, 150, 120, 3     # as estimate_link_tt.py defaults
    NL = len(L)
    segs = pd.read_csv(os.path.join(a.mapmatch, "segments.csv.gz"), usecols=["cab", "seg", "cpath"])
    paths = {}
    for cab, g in segs.groupby("cab", sort=False):
        arrs = [np.array(s.split(), dtype=np.int64) for s in g.cpath.astype(str)]
        off = np.zeros(g.seg.max() + 2, dtype=np.int64)
        off[g.seg.values + 1] = [len(x) for x in arrs]
        paths[cab] = (np.concatenate(arrs), np.cumsum(off)[:-1])
    del segs
    files = sorted(glob.glob(os.path.join(a.mapmatch, "points", "*.csv.gz")))
    tmin, tmax = 1 << 62, 0
    for f in files:
        tt = pd.read_csv(f, usecols=["t"]).t.values
        tmin, tmax = min(tmin, tt.min()), max(tmax, tt.max())
    d0, d1 = (tmin - TZ) // 86400, (tmax - TZ) // 86400
    nd = int(d1 - d0 + 1)
    S = np.zeros((F, nd, NL, 24), np.float32); D = np.zeros_like(S); N = np.zeros((nd, NL, 24), np.uint16)
    for ci, f in enumerate(files):
        cab = os.path.basename(f)[:-7]
        d = pd.read_csv(f, usecols=["t", "occ", "seg", "status", "edge_id", "offset_m", "cp_idx"])
        occ = d.occ.values == 1
        if not occ.any() or cab not in paths:
            continue
        trip = np.cumsum(occ & ~np.r_[False, occ[:-1]])
        ntrip = int(trip[-1]) + 1
        t = d.t.values.astype(np.int64)
        st = d.status.values
        tlo = np.full(ntrip, np.iinfo(np.int64).max); thi = np.zeros(ntrip, np.int64)
        np.minimum.at(tlo, trip[occ], t[occ]); np.maximum.at(thi, trip[occ], t[occ])
        t_leave = t.copy()
        stat = (st == "stationary") & occ
        for i in range(len(t) - 2, -1, -1):
            if stat[i + 1] and trip[i + 1] == trip[i]:
                t_leave[i] = t_leave[i + 1]
        m = np.flatnonzero(occ & (st == "matched"))
        if len(m) < 2:
            continue
        seg, cp, off = d.seg.values, d.cp_idx.values, d.offset_m.values
        pa, pb = m[:-1], m[1:]
        ok = (trip[pa] == trip[pb]) & (seg[pa] == seg[pb]) & (seg[pa] >= 0) & (cp[pb] >= cp[pa])
        pa, pb = pa[ok], pb[ok]
        if not len(pa):
            continue
        tr = trip[pa]
        first = np.r_[True, tr[1:] != tr[:-1]]
        t0 = np.where(first, t_leave[pa], t[pa])
        dt = (t[pb] - t0).astype(float)
        P, soff = paths[cab]
        n = cp[pb] - cp[pa] + 1
        pid = np.repeat(np.arange(len(pa)), n)
        pos = np.repeat(soff[seg[pa]] + cp[pa] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
        lk = P[pos]; Ll = L[lk]
        isf = np.r_[True, pid[1:] != pid[:-1]]; isl = np.r_[pid[1:] != pid[:-1], True]
        oa, ob = off[pa][pid], off[pb][pid]
        cov = np.clip(np.where(isf & isl, ob - oa, np.where(isf, Ll - oa, np.where(isl, ob, Ll))), 0, Ll)
        dist = np.bincount(pid, cov, minlength=len(pa))
        good = (dt > 0) & (dt <= k_gap) & (dist > 0) & (dist <= dt * max_kmh / 3.6)
        tdist = np.bincount(tr, dist * good, minlength=ntrip); ttime = np.bincount(tr, dt * good, minlength=ntrip)
        bad_trip = ((thi - tlo) > max_trip_min * 60) | (tdist < ttime * min_trip_kmh / 3.6)
        good &= ~bad_trip[tr]
        hr = ((t0 - TZ) % 86400) // 3600
        di = (t0 - TZ) // 86400 - d0
        e_ok = good[pid] & (cov > 0)
        p = pid[e_ok]
        idx = (di[p], lk[e_ok], hr[p])
        fo = cab_fold[cab]
        np.add.at(S[fo], idx, (dt[p] * cov[e_ok] / dist[p]).astype(np.float32))
        np.add.at(D[fo], idx, cov[e_ok].astype(np.float32))
        np.add.at(N, idx, 1)
        if ci % 100 == 0:
            print(f"  {ci}/{len(files)} cabs", flush=True)
    return S, D, N, np.arange(d0, d1 + 1)


def estimate_k_rho(S, D, L, wkend, lags=3, min_other=30):
    """Variance components of the date deviation (weekday cells, link-hours with >= min_other
    traversals on other weekdays, so the leave-one-date-out reference pace is precise)."""
    wd = np.flatnonzero(~wkend)
    oi = np.argwhere(D[wd] > 0)
    di, li, hi = wd[oi[:, 0]], oi[:, 1], oi[:, 2]
    del oi
    s, d = S[di, li, hi].astype(float), D[di, li, hi].astype(float)
    key = li * 24 + hi
    St, Dt = np.bincount(key, s, minlength=len(L) * 24), np.bincount(key, d, minlength=len(L) * 24)
    So, Do = St[key] - s, Dt[key] - d
    ok = (Do / L[li] >= min_other) & (s > 0) & (So > 0)
    r = np.log(s[ok] / d[ok]) - np.log(So[ok] / Do[ok])
    E = d[ok] / L[li[ok]]
    di, li, hi = di[ok], li[ok], hi[ok]
    bins = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2, 3, 5, 8, 13, 25, np.inf])
    b = np.digitize(E, bins) - 1
    rows = []
    for j in range(len(bins) - 1):
        x = r[b == j]
        if len(x) >= 200:
            rows.append((float(E[b == j].mean()), int(len(x)), float(np.clip(x, *np.quantile(x, [.005, .995])).var())))
    R = np.array(rows)
    W = np.sqrt(R[:, 1])
    tau2, sig2 = np.linalg.lstsq(np.c_[np.ones(len(R)), 1 / R[:, 0]] * W[:, None], R[:, 2] * W, rcond=None)[0]
    rw = np.clip(r, *np.quantile(r, [.005, .995]))
    g = E >= 1
    ser = pd.Series(rw[g], index=pd.MultiIndex.from_arrays([li[g], di[g] * 24 + hi[g]]))
    rho = []
    for j in range(1, lags + 1):
        o = ser.reindex(pd.MultiIndex.from_arrays([li[g], di[g] * 24 + hi[g] + j])).values
        m = ~np.isnan(o)
        x, y = rw[g][m], o[m]
        rho.append(float(np.clip((np.mean(x * y) - x.mean() * y.mean()) / tau2, 0, 1)))
    info = {"cells": int(len(r)), "links": int(len(np.unique(li))), "tau2": float(tau2), "sigma2": float(sig2),
            "k": float(sig2 / tau2), "rho": rho,
            "table_meanE_cells_var": [[round(e, 3), n, round(v, 4)] for e, n, v in rows]}
    return float(sig2 / tau2), rho, info


def prior_pace(Sx, Dx, wkend, L, cls, G, k_link, k_typ):
    """Day-type x hour pace [2, NL, 24] from these sums (estimate_link_tt.estimate)."""
    Sd = np.stack([Sx[wkend == t].sum(0, dtype=np.float64) for t in (False, True)])
    Dd = np.stack([Dx[wkend == t].sum(0, dtype=np.float64) for t in (False, True)])
    with np.errstate(divide="ignore", invalid="ignore"):
        pace, _, _, _ = base.estimate(Sd, Dd, L, cls, G, k_link, k_typ)
    return pace


def by_date(Sx, Dx, pace, L, wkend, k, rho, chunk=4000):
    """Cell estimates [nd, NL, 24] (seconds) and own-data weights, pooling deviations over time."""
    nd, NL, H = Sx.shape
    tt = np.empty((nd, NL, H), np.float32); own = np.empty((nd, NL, H), np.float16)
    dtype = wkend.astype(int)
    flat = lambda X: X.transpose(1, 0, 2).reshape(X.shape[1], nd * H)        # [links, continuous hour]
    back = lambda X: X.reshape(X.shape[0], nd, H).transpose(1, 0, 2)
    for s0 in range(0, NL, chunk):
        sl = slice(s0, min(s0 + chunk, NL))
        S_, D_ = Sx[:, sl].astype(np.float64), Dx[:, sl].astype(np.float64)
        lp = np.log(pace[:, sl])[dtype]                                      # [nd, chunk, 24]
        has = D_ > 0
        r = np.where(has, np.log(np.where(has, S_, 1.0) / np.where(has, D_, 1.0)) - lp, 0.0)
        dD, dR = flat(D_), flat(D_ * r)
        num, den = dR.copy(), dD.copy()
        for j, c in enumerate(rho, 1):
            num[:, j:] += c * dR[:, :-j]; num[:, :-j] += c * dR[:, j:]
            den[:, j:] += c * dD[:, :-j]; den[:, :-j] += c * dD[:, j:]
        E = den / L[sl, None]
        w = E / (E + k)
        dev = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
        tt[:, sl] = (np.exp(lp + back(w * dev)) * L[None, sl, None]).astype(np.float32)
        own[:, sl] = back(w).astype(np.float16)
    return tt, own


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default=os.path.join(base.PROJECT, "roadnet", "data", "sf_drive.gpkg"))
    ap.add_argument("--mapmatch", default=os.path.join(base.PROJECT, "mapmatch", "output"))
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    ap.add_argument("--folds", type=int, default=2, help="cab folds for cross-fitting")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-cell", type=float, default=None, help="fixed k (default: estimated)")
    ap.add_argument("--rho", type=float, nargs="+", default=None, help="fixed neighbour-hour weights (default: estimated)")
    a = ap.parse_args()
    F = a.folds
    L, _, hw = base.load_links(a.network)
    NL = len(L)
    files = sorted(glob.glob(os.path.join(a.mapmatch, "points", "*.csv.gz")))
    cabs = np.array(sorted(os.path.basename(f)[:-7] for f in files))
    fold = np.empty(len(cabs), np.int8)
    fold[np.random.default_rng(a.seed).permutation(len(cabs))] = np.arange(len(cabs)) % F
    S, D, N, days = accumulate(a, L, dict(zip(cabs, fold)), F)
    nd = len(days)
    wkend = (((days + 3) % 7) >= 5) | np.isin(days, base.HOLIDAYS)
    ri = json.load(open(os.path.join(a.out, "run_info.json")))
    k_link, k_typ, min_cover = ri["k_link"], ri["k_cell"], ri["params"]["min_class_cover"]

    S_all, D_all = S.sum(0), D.sum(0)
    cls, cnames = base.road_classes(hw, D_all.sum((0, 2), dtype=np.float64) / L, min_cover)
    G = len(cnames)
    k, rho, kinfo = estimate_k_rho(S_all, D_all, L, wkend)
    print(f"variance decomposition: tau2 {kinfo['tau2']:.4f} sigma2 {kinfo['sigma2']:.4f} -> k {k:.2f}; "
          f"rho {np.round(rho, 3).tolist()}  ({kinfo['cells']:,} cells, {kinfo['links']:,} links)", flush=True)
    if a.k_cell is not None:
        k = a.k_cell
    if a.rho is not None:
        rho = a.rho
    kinfo.update(k_used=k, rho_used=rho, folds=F, seed=a.seed, k_link=k_link, k_typ=k_typ,
                 cabs_per_fold=np.bincount(fold, minlength=F).tolist())

    tt_all, own_all = by_date(S_all, D_all, prior_pace(S_all, D_all, wkend, L, cls, G, k_link, k_typ),
                              L, wkend, k, rho)
    oi = np.argwhere(D_all > 0).astype(np.int32)
    obs_S, obs_D = S_all[oi[:, 0], oi[:, 1], oi[:, 2]], D_all[oi[:, 0], oi[:, 1], oi[:, 2]]
    del S_all, D_all
    tt = np.empty((F, nd, NL, 24), np.float32); own = np.empty((F, nd, NL, 24), np.float16)
    for f in range(F):
        oth = [g for g in range(F) if g != f]
        Sx, Dx = S[oth].sum(0), D[oth].sum(0)
        tt[f], own[f] = by_date(Sx, Dx, prior_pace(Sx, Dx, wkend, L, cls, G, k_link, k_typ), L, wkend, k, rho)
        del Sx, Dx
        print(f"  fold {f}: features from {int((fold != f).sum())} cabs", flush=True)
    dates = np.array([str((pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(x))).date()) for x in days])
    out = os.path.join(a.out, "link_tt_date_hour.npz")
    np.savez_compressed(out, dates=dates, cabs=cabs, cab_fold=fold, k_cell=k, rho=np.array(rho),
                        tt_s=tt, own_share=own, tt_s_all=tt_all, own_share_all=own_all, n_obs=N,
                        obs_idx=oi, obs_S=obs_S, obs_D=obs_D)
    wk = ~wkend
    kinfo["median_own_share_weekday_observed_cells_all"] = float(np.median(own_all[wk][N[wk] > 0]))
    kinfo["median_own_share_weekday_observed_cells_fold0"] = float(np.median(own[0][wk][N[wk] > 0]))
    with open(os.path.join(a.out, "date_shrinkage.json"), "w") as fh:
        json.dump(kinfo, fh, indent=1)
    print("saved", out, tt.shape, "|", {k_: kinfo[k_] for k_ in kinfo if k_.startswith("median")})


if __name__ == "__main__":
    main()

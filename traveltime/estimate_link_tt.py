"""
Link travel time by hour of day from occupied-taxi GPS fixes (length-proportional split).

Observation = two consecutive *matched* fixes of the same occupied trip on the same matched
segment (mapmatch.py output). The gap dt covers a known sub-path: the tail of link a, the
whole middle links, the head of link b. The cab is assumed to drive that sub-path at one
speed, so each link gets dt in proportion to the metres of it that were covered.

For every link, day type (weekday / weekend+holiday) and local hour (PDT) we sum covered
metres D and allocated seconds S. Pace = S / D (s/m), travel time = pace * link length.
Sparse cells borrow strength, in log pace:
  class profile  P_c(d,h) = sum S / sum D over all links of the road class
  link factor    a_l      = link's observed time / time its class profile predicts for the
                            same coverage; shrunk towards 1 with k_link equivalent traversals
  cell           log pace = (E log(S/D) + k_cell log(a_l P_c)) / (E + k_cell)
                 S, D, E pooled over hours h-1, h, h+1 with weights 0.5, 1, 0.5;
                 E = covered metres / link length (equivalent full traversals)
A random 10% of trips is held out first; k_link / k_cell are picked on it, and the final
table is re-estimated from all trips.

Outputs (traveltime/output):
  link_tt_hourly.csv.gz  edge_id, day (weekday|weekend), hour (0-23 local), tt_s, speed_kmh,
                         n_obs     observation intervals touching the link in that hour,
                         cover     equivalent full traversals observed in that hour,
                         own_share weight of the link's own data in the estimate (0 = prior only)
  class_profile.csv      road class x day x hour space-mean speed
  accumulators.npz       raw sums, so re-estimation (--reuse) skips the 11 M-point pass
  run_info.json          parameters, filters, hold-out accuracy

Usage:  python -I traveltime/estimate_link_tt.py [--reuse]
"""
import argparse, glob, json, os, zlib
import numpy as np, pandas as pd, geopandas as gpd, shapely

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
TZ = 7 * 3600                                    # May-June 2008 San Francisco = PDT
HOLIDAYS = [(pd.Timestamp("2008-05-26") - pd.Timestamp("1970-01-01")).days]  # Memorial Day
DAYS = ("weekday", "weekend")


def load_links(gpkg):
    e = gpd.read_file(gpkg, layer="edges").sort_values("edge_id")
    assert (e.edge_id.values == np.arange(len(e))).all()
    L = shapely.length(e.to_crs(32610).geometry.values)     # metric length the matcher used
    spd = pd.to_numeric(e["speed_kph"], errors="coerce").fillna(40).values
    hw = e["highway"].astype(str).str.strip("[]'").str.split("'").str[0].values
    return L, L / (spd / 3.6), hw


def collect(a, L):
    """One pass over all cabs: sums per [train/test, day, link, hour] + held-out trip details."""
    NL = len(L)
    shape = (2, 2, NL, 24)
    S, D, N = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    segs = pd.read_csv(os.path.join(a.mapmatch, "segments.csv.gz"), usecols=["cab", "seg", "cpath"])
    paths = {}
    for cab, g in segs.groupby("cab", sort=False):
        arrs = [np.array(s.split(), dtype=np.int64) for s in g.cpath.astype(str)]
        off = np.zeros(g.seg.max() + 2, dtype=np.int64)
        off[g.seg.values + 1] = [len(x) for x in arrs]
        paths[cab] = (np.concatenate(arrs), np.cumsum(off)[:-1])
    del segs
    test = {k: [] for k in ("pair_trip", "pair_dt", "pair_day", "pair_hr", "ent_pair", "ent_lk", "ent_m")}
    n_pair_test = 0
    flt = dict(pairs=0, gap=0, speed=0, trip=0, kept=0)
    files = sorted(glob.glob(os.path.join(a.mapmatch, "points", "*.csv.gz")))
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
        tmin = np.full(ntrip, np.iinfo(np.int64).max); tmax = np.zeros(ntrip, np.int64)
        np.minimum.at(tmin, trip[occ], t[occ]); np.maximum.at(tmax, trip[occ], t[occ])
        # when the cab left each fix: last stationary repeat right after it (same trip)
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
        t0 = np.where(first, t_leave[pa], t[pa])          # no boarding dwell in the first gap
        dt = (t[pb] - t0).astype(float)
        P, soff = paths[cab]
        n = cp[pb] - cp[pa] + 1
        pid = np.repeat(np.arange(len(pa)), n)
        pos = np.repeat(soff[seg[pa]] + cp[pa] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
        lk = P[pos]
        Ll = L[lk]
        isf = np.r_[True, pid[1:] != pid[:-1]]
        isl = np.r_[pid[1:] != pid[:-1], True]
        oa, ob = off[pa][pid], off[pb][pid]
        cov = np.clip(np.where(isf & isl, ob - oa, np.where(isf, Ll - oa, np.where(isl, ob, Ll))), 0, Ll)
        dist = np.bincount(pid, cov, minlength=len(pa))
        g_gap = (dt > 0) & (dt <= a.max_gap)
        g_spd = (dist > 0) & (dist <= dt * a.max_kmh / 3.6)
        good = g_gap & g_spd
        tdist = np.bincount(tr, dist * good, minlength=ntrip)
        ttime = np.bincount(tr, dt * good, minlength=ntrip)
        bad_trip = ((tmax - tmin) > a.max_trip_min * 60) | (tdist < ttime * a.min_trip_kmh / 3.6)
        flt["pairs"] += len(pa); flt["gap"] += int((~g_gap).sum())
        flt["speed"] += int((g_gap & ~g_spd).sum()); flt["trip"] += int((good & bad_trip[tr]).sum())
        good &= ~bad_trip[tr]
        flt["kept"] += int(good.sum())
        hr = ((t0 - TZ) % 86400) // 3600
        dnum = (t0 - TZ) // 86400
        day = ((((dnum + 3) % 7) >= 5) | np.isin(dnum, HOLIDAYS)).astype(int)   # 1970-01-01 = Thursday
        is_test = np.random.default_rng(zlib.crc32(cab.encode())).random(ntrip) < a.holdout
        tst = is_test[tr].astype(int)
        e_ok = good[pid] & (cov > 0)
        p = pid[e_ok]
        idx = (tst[p], day[p], lk[e_ok], hr[p])
        np.add.at(S, idx, dt[p] * cov[e_ok] / dist[p])
        np.add.at(D, idx, cov[e_ok])
        np.add.at(N, idx, 1)
        # keep held-out pairs for trip-level evaluation
        pt = good & is_test[tr]
        if pt.any():
            remap = np.full(len(pa), -1); remap[pt] = np.arange(pt.sum()) + n_pair_test
            et = e_ok & pt[pid]
            test["pair_trip"].append(ci * 100000 + tr[pt]); test["pair_dt"].append(dt[pt])
            test["pair_day"].append(day[pt]); test["pair_hr"].append(hr[pt])
            test["ent_pair"].append(remap[pid[et]]); test["ent_lk"].append(lk[et]); test["ent_m"].append(cov[et])
            n_pair_test += int(pt.sum())
        if ci % 100 == 0:
            print(f"  {ci}/{len(files)} cabs", flush=True)
    test = {k: np.concatenate(v) for k, v in test.items()}
    return S, D, N, test, flt


def road_classes(hw, cover, min_cover):
    """Road class per link; classes with too little data fold into a parent."""
    cls = hw.copy()
    for _ in range(2):
        tot = pd.Series(cover).groupby(cls).sum()
        sparse = set(tot[tot < min_cover].index)
        for c in sparse:
            base = c[:-5] if c.endswith("_link") else "residential"
            cls[cls == c] = base if base in tot.index and base not in sparse else "residential"
    names = sorted(set(cls))
    return np.array([names.index(c) for c in cls]), names


def estimate(S, D, L, cls, G, k_link, k_cell):
    """S, D: [day, link, hour] -> pace [day, link, hour] (s/m), own-data weight, class profile, static pace."""
    sm = lambda X: X + 0.5 * (np.roll(X, 1, axis=-1) + np.roll(X, -1, axis=-1))
    Ss, Ds = sm(S), sm(D)
    Sc = np.stack([Ss[:, cls == g].sum(1) for g in range(G)], 1)
    Dc = np.stack([Ds[:, cls == g].sum(1) for g in range(G)], 1)
    Pall = Ss.sum(1) / Ds.sum(1)
    Pc = np.where(Dc > 0, Sc / np.maximum(Dc, 1e-9), Pall[:, None, :])
    prof = Pc[:, cls, :]                                       # [day, link, hour]
    E_l = D.sum((0, 2)) / L
    a_obs = S.sum((0, 2)) / np.maximum((D * prof).sum((0, 2)), 1e-9)
    la = np.where(E_l > 0, E_l / (E_l + k_link) * np.log(np.maximum(a_obs, 1e-9)), 0.0)
    lprior = la[None, :, None] + np.log(prof)
    E = Ds / L[None, :, None]
    lobs = np.log(np.where(Ds > 0, Ss / np.maximum(Ds, 1e-9), 1.0))
    w = E / (E + k_cell)
    pace = np.exp(w * lobs + (1 - w) * lprior)
    Pbar = Sc.sum((0, 2)) / Dc.sum((0, 2))
    lstat = np.where(E_l > 0, (E_l * np.log(np.maximum(S.sum((0, 2)), 1e-9) / np.maximum(D.sum((0, 2)), 1e-9))
                               + k_link * np.log(Pbar[cls])) / (E_l + k_link), np.log(Pbar[cls]))
    return pace, w, Pc, np.exp(lstat)


def evaluate(test, pace_of):
    """Trip-level error of predicted vs observed time over the held-out trips' matched paths."""
    _, trip_ix = np.unique(test["pair_trip"], return_inverse=True)
    act = np.bincount(trip_ix, test["pair_dt"])
    npair = np.bincount(trip_ix)
    pr = test["ent_pair"]
    pred_pair = np.bincount(pr, test["ent_m"] * pace_of(test["pair_day"][pr], test["ent_lk"], test["pair_hr"][pr]),
                            minlength=len(test["pair_dt"]))
    pred = np.bincount(trip_ix, pred_pair)
    first = np.r_[True, trip_ix[1:] != trip_ix[:-1]]
    t_day = test["pair_day"][first]; t_hr = test["pair_hr"][first]
    sel = (act >= 120) & (npair >= 3)
    peak = sel & (t_day == 0) & (((t_hr >= 7) & (t_hr < 10)) | ((t_hr >= 16) & (t_hr < 19)))
    out = {}
    for nm, s in (("all", sel), ("weekday_peak", peak)):
        ape = np.abs(pred[s] - act[s]) / act[s]
        out[nm] = {"trips": int(s.sum()), "median_ape": round(float(np.median(ape)), 4),
                   "mape": round(float(ape.mean()), 4), "median_ratio": round(float(np.median(pred[s] / act[s])), 4)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", default=os.path.join(PROJECT, "roadnet", "data", "sf_drive.gpkg"))
    p.add_argument("--mapmatch", default=os.path.join(PROJECT, "mapmatch", "output"))
    p.add_argument("--out", default=os.path.join(HERE, "output"))
    p.add_argument("--holdout", type=float, default=0.1)
    p.add_argument("--max-gap", type=float, default=300, help="drop fix pairs further apart (s)")
    p.add_argument("--max-kmh", type=float, default=150)
    p.add_argument("--max-trip-min", type=float, default=120, help="drop trips longer than this")
    p.add_argument("--min-trip-kmh", type=float, default=3, help="drop trips slower than this (stuck meter)")
    p.add_argument("--min-class-cover", type=float, default=2000)
    p.add_argument("--reuse", action="store_true", help="reuse accumulators.npz from a previous run")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L, TT, hw = load_links(a.network)
    acc = os.path.join(a.out, "accumulators.npz")
    if a.reuse:
        z = np.load(acc)
        S, D, N = z["S"], z["D"], z["N"]
        test = {k[5:]: z[k] for k in z.files if k.startswith("test_")}
        flt = json.loads(str(z["filters"]))
    else:
        S, D, N, test, flt = collect(a, L)
        np.savez_compressed(acc, S=S, D=D, N=N, filters=json.dumps(flt), **{"test_" + k: v for k, v in test.items()})
    print("fix pairs:", flt)

    cls, cnames = road_classes(hw, (D.sum((0, 1, 3)) / L), a.min_class_cover)
    G = len(cnames)
    # ---- pick shrinkage strengths on the held-out trips
    grid = []
    for kl in (2, 5, 20):
        for kc in (2, 5, 10, 20, 50):
            pace, _, _, _ = estimate(S[0], D[0], L, cls, G, kl, kc)
            r = evaluate(test, lambda dd, ll, hh: pace[dd, ll, hh])
            grid.append((r["all"]["median_ape"], kl, kc))
    _, k_link, k_cell = min(grid)
    pace, w, Pc, stat = estimate(S[0], D[0], L, cls, G, k_link, k_cell)
    ff = TT / L
    models = {
        "osm_free_flow": lambda dd, ll, hh: ff[ll],
        "class_x_hour": lambda dd, ll, hh: Pc[dd, cls[ll], hh],
        "link_all_day": lambda dd, ll, hh: stat[ll],
        "link_x_hour": lambda dd, ll, hh: pace[dd, ll, hh],
    }
    holdout = {nm: evaluate(test, fn) for nm, fn in models.items()}
    for nm, r in holdout.items():
        print(f"  {nm:<14} all: medAPE {r['all']['median_ape']:.3f} MAPE {r['all']['mape']:.3f} "
              f"ratio {r['all']['median_ratio']:.3f} | wkday peak: medAPE {r['weekday_peak']['median_ape']:.3f} "
              f"ratio {r['weekday_peak']['median_ratio']:.3f}  (trips {r['all']['trips']:,})")

    # ---- final estimate from all trips
    S_all, D_all, N_all = S.sum(0), D.sum(0), N.sum(0)
    pace, w, Pc, _ = estimate(S_all, D_all, L, cls, G, k_link, k_cell)
    NL = len(L)
    tt = pace * L[None, :, None]
    df = pd.DataFrame({
        "edge_id": np.tile(np.repeat(np.arange(NL), 24), 2),
        "day": np.repeat(DAYS, NL * 24),
        "hour": np.tile(np.arange(24), 2 * NL),
        "tt_s": tt.ravel().round(1),
        "speed_kmh": (3.6 / pace).ravel().round(1),
        "n_obs": N_all.ravel().astype(np.int32),
        "cover": (D_all / L[None, :, None]).ravel().round(2),
        "own_share": w.ravel().round(2),
    })
    df.to_csv(os.path.join(a.out, "link_tt_hourly.csv.gz"), index=False,
              compression={"method": "gzip", "compresslevel": 6})
    prof = pd.DataFrame([(cnames[g], DAYS[d], h, round(3.6 / Pc[d, g, h], 2))
                         for g in range(G) for d in range(2) for h in range(24)],
                        columns=["road_class", "day", "hour", "speed_kmh"])
    prof["links"] = prof.road_class.map(pd.Series(cnames)[cls].value_counts())
    prof.to_csv(os.path.join(a.out, "class_profile.csv"), index=False)

    n_any = int((N_all.sum((0, 2)) > 0).sum())
    own = w.reshape(2, NL, 24)
    info = {
        "params": {k: v for k, v in vars(a).items() if k not in ("reuse",)},
        "k_link": k_link, "k_cell": k_cell, "grid_median_ape": [[kl, kc, m] for m, kl, kc in grid],
        "filters": flt, "road_classes": cnames,
        "links": NL, "links_observed": n_any,
        "cells_own_share_ge_0.5": {DAYS[d]: int((own[d] >= 0.5).sum()) for d in range(2)},
        "links_own_share_ge_0.5_all_24h": {DAYS[d]: int((own[d] >= 0.5).all(1).sum()) for d in range(2)},
        "holdout_trip_level": holdout,
    }
    with open(os.path.join(a.out, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    print(json.dumps({k: info[k] for k in ("k_link", "k_cell", "road_classes", "links_observed",
                                           "cells_own_share_ge_0.5", "links_own_share_ge_0.5_all_24h")}, indent=1))


if __name__ == "__main__":
    main()

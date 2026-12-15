"""
Build the route-choice dataset (RL / ResDGCN-RL / Att-RL) from the SF occupied-taxi trips.

Steps
  1. Weekday occupied trips that were matched as one continuous route (trips_occupied.csv.gz).
  1b. Optional crop (--lat-min): links south of the latitude are dropped; a trip that leaves the
      region keeps its longest stretch inside it (then goes through the same cleaning).
  2. Trajectory cleaning
       - a U-turn within --trim links of either end is cut off (pick-up / drop-off manoeuvres);
         trips still containing a U-turn or visiting a node twice (loops) are dropped
       - route length / straight-line distance <= --max-tort ("not too winding")
       - straight-line distance >= --min-dist m, at least 3 links
  3. Links used by fewer than --fmin cleaned trips are removed together with the trips using
     them; then the largest strongly connected component of the link-transition graph is kept
     (iterated to a fixed point). Links are renumbered 0..L-1 (links.csv keeps edge_id).
  4. Chronological split of weekday dates: last 3 = test, 3 before = val, rest = train.
  5. Features (same definitions as PD-100/rl_features.py):
       TT  [date, hour, L] minutes, SPD km/min (km/h / 60), speed floor 5 km/h
           With cross-fitted travel times (estimate_link_tt_by_date.py --folds F) the date axis
           holds F blocks of the calendar dates; a trip's date_idx points into the block
           estimated without its cab, so its own observations never enter its features.
       turn[k,a] = left turn (bearing change 190-320 deg) - the crossing-traffic turn in
                   right-hand-traffic SF, i.e. the counterpart of RT (right turn) in Tokyo
       ut[k,a]   = U-turn (bearing change in (170,190] or a is the reverse of k)
  6. LINE embeddings (first order + second order in/out, 3 x 32 dims), as train_line_embedding.py.

Outputs in --out (default attrl/data/): links.csv, net.npz, feats.npz, trajs.npz, line_emb.npz, prep_info.json
Usage: python -I attrl/prepare_data.py [--network G.gpkg --mapmatch DIR --traveltime DIR --out DIR] [--turns T.npz]
       (needs <traveltime>/link_tt_date_hour.npz)
"""
import argparse, json, os
import numpy as np, pandas as pd, geopandas as gpd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
TZ = 7 * 3600
HOLIDAY = (pd.Timestamp("2008-05-26") - pd.Timestamp("1970-01-01")).days


def compass_bearing(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    x = np.sin(lon2 - lon1) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def transitions(U, V, ids):
    """All k->a with head(k) == tail(a) among link ids `ids` (original edge ids)."""
    df = pd.DataFrame({"k": ids, "u": U[ids], "v": V[ids]})
    s = df.merge(df, left_on="v", right_on="u", suffixes=("", "_a"))
    return s.k.values, s.k_a.values


def train_line(edges, L, dim=32, epochs=50, neg=5, lr=0.01, batch=1024, seed=42):
    import torch as t, torch.nn as nn, torch.nn.functional as tf
    t.manual_seed(seed); np.random.seed(seed)
    deg = np.bincount(edges.ravel(), minlength=L).astype(float)
    prob = (deg + 1) ** 0.75; prob /= prob.sum()
    table = t.tensor(np.random.choice(L, size=5_000_000, p=prob))

    def one(E, order):
        E = t.tensor(E)
        tgt = nn.Embedding(L, dim); nn.init.uniform_(tgt.weight, -0.5 / dim, 0.5 / dim)
        ctx = tgt if order == "first" else nn.Embedding(L, dim)
        if order != "first":
            nn.init.zeros_(ctx.weight)
        params = list(tgt.parameters()) + ([] if order == "first" else list(ctx.parameters()))
        opt = t.optim.Adam(params, lr=lr)
        n = E.shape[0]
        for ep in range(epochs):
            perm = t.randperm(n); tot = 0.0
            for s in range(0, n, batch):
                b = perm[s:s + batch]
                i, j = E[b, 0], E[b, 1]
                k = table[t.randint(0, table.shape[0], (b.shape[0], neg))]
                ui = tgt(i)
                loss = -(tf.logsigmoid((ui * ctx(j)).sum(-1))
                         + tf.logsigmoid(-(ui.unsqueeze(1) * ctx(k)).sum(-1)).sum(-1)).mean()
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * b.shape[0]
            if ep in (0, epochs - 1):
                print(f"    LINE[{order}] epoch {ep + 1}/{epochs} loss={tot / n:.4f}", flush=True)
        return tgt.weight.detach().numpy()

    und = np.concatenate([edges, edges[:, ::-1]])
    return np.concatenate([one(und, "first"), one(edges, "in"), one(edges[:, ::-1].copy(), "out")],
                          axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trim", type=int, default=5)
    ap.add_argument("--max-tort", type=float, default=2.0)
    ap.add_argument("--min-dist", type=float, default=300.0)
    ap.add_argument("--fmin", type=int, default=2)
    ap.add_argument("--n-val", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=3)
    ap.add_argument("--network", default=os.path.join(PROJ, "roadnet", "data", "sf_drive.gpkg"))
    ap.add_argument("--mapmatch", default=os.path.join(PROJ, "mapmatch", "output"))
    ap.add_argument("--traveltime", default=os.path.join(PROJ, "traveltime", "output"))
    ap.add_argument("--lat-min", type=float, default=None,
                    help="crop: keep links whose midpoint is north of this latitude (37.708 = SF / San Mateo "
                         "county line); a trip leaving the region keeps its longest stretch inside it")
    ap.add_argument("--movements", default=None,
                    help="npz with allowed transitions k, a (edge_id) from roadnet/neat_stage2.py: only these k -> a "
                         "are alternatives, and trips using another transition are dropped (default: every k -> a "
                         "with head(k) = tail(a))")
    ap.add_argument("--turns", default=None,
                    help="npz from roadnet/movement_turns.py: turn (number of left turns) and ut of each movement k -> a "
                         "taken from the original network; used for the features and the U-turn cleaning (default: chord "
                         "bearing change of the links, as above)")
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = {"params": vars(a)}

    gpkg = a.network
    e = gpd.read_file(gpkg, layer="edges").sort_values("edge_id").reset_index(drop=True)
    nodes = gpd.read_file(gpkg, layer="nodes")
    nlon = dict(zip(nodes.osmid.astype(np.int64), nodes.geometry.x))
    nlat = dict(zip(nodes.osmid.astype(np.int64), nodes.geometry.y))
    U, V = e.u.values.astype(np.int64), e.v.values.astype(np.int64)
    LEN = e.to_crs(32610).geometry.length.values          # metric length (as the matcher)
    ulat, ulon = np.array([nlat[x] for x in U]), np.array([nlon[x] for x in U])
    vlat, vlon = np.array([nlat[x] for x in V]), np.array([nlon[x] for x in V])
    brg = compass_bearing(ulat, ulon, vlat, vlon)
    nxy = gpd.GeoSeries(gpd.points_from_xy(nodes.geometry.x, nodes.geometry.y), crs=4326).to_crs(32610)
    nX = dict(zip(nodes.osmid.astype(np.int64), nxy.x)); nY = dict(zip(nodes.osmid.astype(np.int64), nxy.y))

    NE = len(e)
    tov = None
    if a.turns:                                     # movement turn types from the original network
        tz = np.load(a.turns, allow_pickle=True)
        tkey = tz["k"].astype(np.int64) * NE + tz["a"].astype(np.int64)
        o = np.argsort(tkey)
        tov = (tkey[o], tz["turn"][o].astype(np.int8), tz["ut"][o].astype(np.int8))

    def lookup(k, a_):
        """(found, turn, ut) of movements k -> a_ in the --turns table."""
        q = np.asarray(k, np.int64) * NE + np.asarray(a_, np.int64)
        i = np.minimum(np.searchsorted(tov[0], q), len(tov[0]) - 1)
        f = tov[0][i] == q
        return f, tov[1][i], tov[2][i]

    def is_uturn(k, a_):
        d = (brg[a_] - brg[k]) % 360.0
        u = ((d > 170) & (d <= 190)) | ((U[a_] == V[k]) & (V[a_] == U[k]))
        if tov is not None:
            f, _, ut_ = lookup(k, a_)
            u = np.where(f, ut_ > 0, u)
        return u
    allowed_key = None
    if a.movements:
        mv = np.load(a.movements)
        allowed_key = np.unique(mv["k"].astype(np.int64) * NE + mv["a"].astype(np.int64))

    def trans(ids):
        """transitions() restricted to the allowed movements (if any)."""
        kk, aa = transitions(U, V, ids)
        if allowed_key is not None:
            m = np.isin(kk.astype(np.int64) * NE + aa, allowed_key)
            kk, aa = kk[m], aa[m]
        return kk, aa

    # ---------------------------------------------------------------- 1. trips
    t = pd.read_csv(os.path.join(a.mapmatch, "trips_occupied.csv.gz"),
                    usecols=["cab", "trip", "t_start", "duration_s", "n_points", "connected", "n_edges", "cpath"])
    t = t[t.connected & (t.n_points >= 2) & (t.n_edges >= 2)].reset_index(drop=True)
    dn = (t.t_start - TZ) // 86400
    t = t[((dn + 3) % 7 < 5) & (dn != HOLIDAY)].reset_index(drop=True)
    info["weekday_trips"] = len(t)
    paths = [np.array(s.split(), dtype=np.int64) for s in t.cpath.astype(str)]

    # ---------------------------------------------------------------- 1b. crop to a region
    if a.lat_min is not None:
        import shapely
        mlat = shapely.get_y(shapely.line_interpolate_point(e.geometry.values, 0.5, normalized=True))
        inside = mlat >= a.lat_min
        crop = dict(fully_inside=0, clipped=0, outside=0)
        for i, p in enumerate(paths):
            m = inside[p]
            if m.all():
                crop["fully_inside"] += 1
            elif not m.any():
                crop["outside"] += 1; paths[i] = p[:0]
            else:                                        # keep the longest stretch inside the region
                b = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
                j = int(np.argmax(b[1::2] - b[::2]))
                paths[i] = p[b[2 * j]:b[2 * j + 1]]; crop["clipped"] += 1
        info["crop"] = {"lat_min": a.lat_min, "links_inside": int(inside.sum()), **crop}
        print("crop:", info["crop"], flush=True)

    # ---------------------------------------------------------------- 2. cleaning
    stat = dict(trimmed_start=0, trimmed_end=0, uturn=0, loop=0, short=0, tort=0, movement=0)
    keep, out_paths = np.zeros(len(paths), bool), [None] * len(paths)
    for i, p in enumerate(paths):
        if len(p) < 2:                                   # emptied by the crop
            stat["short"] += 1; continue
        ut_pos = np.flatnonzero(is_uturn(p[:-1], p[1:]))
        if len(ut_pos) and ut_pos[0] < a.trim:
            p = p[ut_pos[ut_pos < a.trim][-1] + 1:]; stat["trimmed_start"] += 1
            ut_pos = np.flatnonzero(is_uturn(p[:-1], p[1:]))
        if len(ut_pos) and ut_pos[-1] >= len(p) - 1 - a.trim:
            p = p[:ut_pos[ut_pos >= len(p) - 1 - a.trim][0] + 1]; stat["trimmed_end"] += 1
            ut_pos = np.flatnonzero(is_uturn(p[:-1], p[1:]))
        if len(ut_pos):
            stat["uturn"] += 1; continue
        nseq = np.r_[U[p[0]], V[p]]
        if len(np.unique(nseq)) < len(nseq):
            stat["loop"] += 1; continue
        dist = np.hypot(nX[V[p[-1]]] - nX[U[p[0]]], nY[V[p[-1]]] - nY[U[p[0]]])
        if len(p) < 3 or dist < a.min_dist:
            stat["short"] += 1; continue
        if LEN[p].sum() / dist > a.max_tort:
            stat["tort"] += 1; continue
        if allowed_key is not None and not np.isin(p[:-1].astype(np.int64) * NE + p[1:], allowed_key).all():
            stat["movement"] += 1; continue
        keep[i], out_paths[i] = True, p
    info["cleaning"] = {**stat, "kept": int(keep.sum())}
    print("cleaning:", info["cleaning"], flush=True)

    # ---------------------------------------------------------------- 3. link pruning + SCC
    idx = np.flatnonzero(keep)
    for it in range(30):
        flow = np.bincount(np.concatenate([out_paths[i] for i in idx]), minlength=len(e))
        g = np.flatnonzero(flow >= a.fmin)
        kk, aa = trans(g)
        rm = -np.ones(len(e), np.int64); rm[g] = np.arange(len(g))
        A = sp.csr_matrix((np.ones(len(kk)), (rm[kk], rm[aa])), shape=(len(g), len(g)))
        _, lab = connected_components(A, directed=True, connection="strong")
        good = np.zeros(len(e), bool); good[g[lab == np.bincount(lab).argmax()]] = True
        new = idx[[good[out_paths[i]].all() for i in idx]]
        if len(new) == len(idx) and (flow[good] >= a.fmin).all():
            break
        idx = new
    used = np.flatnonzero(good)
    L = len(used)
    remap = -np.ones(len(e), np.int64); remap[used] = np.arange(L)
    kk, aa = trans(used)
    k, a_ = remap[kk], remap[aa]
    dturn = (brg[aa] - brg[kk]) % 360.0
    turn = ((dturn >= 190) & (dturn <= 320)).astype(np.int8)
    ut = is_uturn(kk, aa).astype(np.int8)
    if tov is not None:
        f, t_, _ = lookup(kk, aa)
        info["turns_from_orig"] = {"transitions": int(len(kk)), "found": int(f.sum()),
                                   "left_chord": int(turn.sum()), "left_orig": int(np.where(f, t_ > 0, turn > 0).sum())}
        turn = np.where(f, t_, turn).astype(np.int8)
        print("turns from the original network:", info["turns_from_orig"], flush=True)
    order = np.lexsort((a_, k)); k, a_, turn, ut = k[order], a_[order], turn[order], ut[order]
    info.update(links=L, transitions=len(k), trips_after_pruning=len(idx))
    print(f"pruning fmin={a.fmin}: links {L:,} | transitions {len(k):,} | trips {len(idx):,}", flush=True)

    links = e.loc[used, ["edge_id", "u", "v", "highway", "name"]].copy()
    links.insert(0, "lid", np.arange(L)); links["length_m"] = LEN[used].round(2)
    links.to_csv(os.path.join(a.out, "links.csv"), index=False)
    np.savez_compressed(os.path.join(a.out, "net.npz"), L=L, k=k.astype(np.int32), a=a_.astype(np.int32),
                        turn=turn, ut=ut, length_m=LEN[used], edge_id=e.edge_id.values[used])

    # ---------------------------------------------------------------- 4. split
    tt_ = t.iloc[idx].reset_index(drop=True)
    seqs = [remap[out_paths[i]] for i in idx]
    day = ((tt_.t_start - TZ) // 86400).values
    hour = (((tt_.t_start - TZ) % 86400) // 3600).values
    dates = np.unique(day)
    per = pd.Series(day).value_counts().reindex(dates)
    full = dates[per.values >= 0.5 * np.median(per.values)]
    info["dropped_partial_dates"] = [str(pd.Timestamp(int(d), unit="D").date()) for d in dates if d not in full]
    test_d, val_d = full[-a.n_test:], full[-a.n_test - a.n_val:-a.n_test]
    train_d = full[:-a.n_test - a.n_val]
    split = np.full(len(seqs), -1)
    split[np.isin(day, train_d)] = 0; split[np.isin(day, val_d)] = 1; split[np.isin(day, test_d)] = 2
    fmt = lambda ds: [str(pd.Timestamp(int(d), unit="D").date()) for d in ds]
    info["split_dates"] = {"train": fmt(train_d), "val": fmt(val_d), "test": fmt(test_d)}
    info["split_trips"] = {nm: int((split == s).sum()) for s, nm in enumerate(("train", "val", "test"))}
    print("split:", info["split_trips"], info["split_dates"], flush=True)

    # ---------------------------------------------------------------- 5. features
    z = np.load(os.path.join(a.traveltime, "link_tt_date_hour.npz"))
    tdates = np.array([(pd.Timestamp(str(s)) - pd.Timestamp("1970-01-01")).days for s in z["dates"]])
    nd = len(tdates)
    di = np.searchsorted(tdates, day)
    assert (tdates[di] == day).all()
    if "cab_fold" in z.files:
        # cross-fitted features: block f = dates estimated without the cabs of fold f; a trip reads
        # the block of its own cab's fold, so its features never contain its own observations
        tt_s = z["tt_s"][:, :, used, :]                                 # [F, nd, L, 24]
        F = tt_s.shape[0]
        tt_s = tt_s.reshape(F * nd, len(used), 24).astype(np.float64)
        fold_of = dict(zip(z["cabs"].astype(str), z["cab_fold"].astype(int)))
        tfold = np.array([fold_of[c] for c in tt_.cab.astype(str)])
        di = tfold * nd + di
        info["cross_fitting"] = {"folds": F, "trips_per_fold": np.bincount(tfold, minlength=F).tolist(),
                                 "k_cell": float(z["k_cell"]), "rho": z["rho"].tolist()}
    else:
        F, tfold = 1, np.zeros(len(day), int)
        tt_s = z["tt_s"][:, used, :].astype(np.float64)                 # [nd, L, 24]
    cap = LEN[used][None, :, None] * 3.6 / 5.0                          # speed floor 5 km/h
    tt_s = np.minimum(tt_s, cap)
    TT = (tt_s / 60.0).transpose(0, 2, 1).astype(np.float32)             # [F*nd, 24, L] minutes
    SPD = ((LEN[used][None, :, None] / tt_s * 3.6) / 60.0).transpose(0, 2, 1).astype(np.float32)
    del tt_s
    # date axis = F blocks of nd calendar dates; `day` repeats, so the previous-date lookup of
    # the history features stays inside a block
    np.savez_compressed(os.path.join(a.out, "feats.npz"), dates=np.tile(z["dates"], F), day=np.tile(tdates, F),
                        TT=TT, SPD=SPD, train_days=train_d, n_folds=F)
    keep_s = split >= 0
    lens = np.array([len(s) for s in seqs])[keep_s]
    np.savez_compressed(os.path.join(a.out, "trajs.npz"),
                        seq=np.concatenate([s for s, m in zip(seqs, keep_s) if m]).astype(np.int32),
                        off=np.r_[0, np.cumsum(lens)].astype(np.int64),
                        date_idx=di[keep_s].astype(np.int16), hour=hour[keep_s].astype(np.int8),
                        split=split[keep_s].astype(np.int8), fold=tfold[keep_s].astype(np.int8),
                        cab=tt_.cab.values[keep_s], trip=tt_.trip.values[keep_s].astype(np.int32))
    info["path_links_p10_50_90"] = np.percentile(lens, [10, 50, 90]).tolist()

    # ---------------------------------------------------------------- 6. LINE
    print("training LINE ...", flush=True)
    emb = train_line(np.stack([k, a_], 1).astype(np.int64), L)
    np.savez_compressed(os.path.join(a.out, "line_emb.npz"), emb=emb, dim_each=32)
    with open(os.path.join(a.out, "prep_info.json"), "w") as fh:
        json.dump(info, fh, indent=2, default=str)
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()

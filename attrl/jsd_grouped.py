"""JSD against the observed next-link distribution of comparable trips instead of a one-hot target
(user 2026-12-08: "用相同时间，相同终点的路径在这个state的下一步行动概率分布").

Exact (link k, destination link d, date, hour) groups almost never hold two test trips (0.1 % of the decision steps
have a non-one-hot observed distribution), so trips are grouped by
    (current link k, destination area = grid cell of the destination link's midpoint, time window).
For every group with at least --min-n observed test decision steps:
    observed  q = shares of the next links actually taken
    predicted p = mean over the same steps of the model's P(. | k, d_i, date_i, hour_i)
    JSD(p, q), natural log (0 .. ln 2)
Reported per variant: JSD averaged over groups weighted by their number of steps (= per step) and unweighted, the
share of test decision steps covered, the one-hot JSD of the same steps (the current metric), and a sampling floor:
JSD between p and a multinomial(n, p) draw, i.e. what a model that is exactly right would score with groups of this
size (mean of --floor-draws draws).
Per-step next-link probabilities are saved to runs/<run>/nextprob_test.npz (reused when present).
Run:  python jsd_grouped.py --runs city_neatfix5c/rl city_neatfix5c/resrl ...   -> results/jsd_grouped/<tag>.csv
"""
import argparse, json, math, os, time
import numpy as np, pandas as pd, torch as t
import rcm
from train import build, load_model_state

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = [("1km_3h", 1000, "band3"), ("500m_3h", 500, "band3"), ("2km_3h", 2000, "band3"),
            ("1km_allday", 1000, None), ("1km_hour", 1000, "hour")]


class A_:
    pass


@t.no_grad()
def next_probs(model, data, split, batch=2048):
    """per test decision step: traj, k, chosen position, dest, date, hour, and the successor probabilities (flat)."""
    tstart = np.searchsorted(data.k, np.arange(data.L + 1))
    deg = np.diff(tstart)
    recs, flat = [], []
    for di, h, ids in data.groups(split, batch):
        u = model.utility(di, h).double().numpy()
        Mv = np.exp(u)
        d_u, d_inv = np.unique(data.dest[ids], return_inverse=True)
        _, X = rcm.solve_dest(t.tensor(u), data, d_u)
        for i, dj in zip(ids, d_inv):
            z = X[:, dj]
            o, d = data.origin[i], data.dest[i]
            if not (z[o] > 0 and np.isfinite(z[o])):
                continue
            for tau in data.tau[data.tau_off[i]:data.tau_off[i + 1]]:
                k = data.k[tau]
                if deg[k] < 2:
                    continue
                s0, s1 = tstart[k], tstart[k + 1]
                w = Mv[s0:s1] * z[data.a[s0:s1]]
                if not (w.sum() > 0):
                    continue
                recs.append((i, k, tau - s0, d, di, h)); flat.append(w / w.sum())
    R = np.array(recs, dtype=np.int64)
    off = np.r_[0, np.cumsum([len(f) for f in flat])]
    return dict(traj=R[:, 0], k=R[:, 1], pos=R[:, 2], dest=R[:, 3], date=R[:, 4], hour=R[:, 5],
                prob=np.concatenate(flat), off=off)


def jsd_rows(p, q):
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / m), 0.0)
        b = np.where(q > 0, q * np.log(q / m), 0.0)
    return 0.5 * (a.sum(1) + b.sum(1))


def grouped(S, mid, cell, tkey, min_n, draws, rng):
    zx, zy = (mid[S["dest"], 0] // cell).astype(np.int64), (mid[S["dest"], 1] // cell).astype(np.int64)
    tk = {None: np.zeros_like(S["hour"]), "band3": S["hour"] // 3, "hour": S["hour"]}[tkey]
    key = pd.MultiIndex.from_arrays([S["k"], zx, zy, tk])
    gid, _ = pd.factorize(key)
    G = gid.max() + 1
    deg = np.diff(S["off"]); D = int(deg.max())
    n = np.bincount(gid, minlength=G)
    P = np.bincount(np.repeat(gid, deg) * D + (np.arange(len(S["prob"])) - np.repeat(S["off"][:-1], deg)),
                    weights=S["prob"], minlength=G * D).reshape(G, D) / np.maximum(n, 1)[:, None]
    Q = np.bincount(gid * D + S["pos"], minlength=G * D).reshape(G, D) / np.maximum(n, 1)[:, None]
    keep = n >= min_n
    j = jsd_rows(P[keep], Q[keep]); w = n[keep]
    fl = []
    for _ in range(draws):                       # sampling floor: observed shares drawn from the model itself
        Qs = np.array([rng.multinomial(nn, pp / pp.sum()) for nn, pp in zip(w, P[keep])]) / w[:, None]
        fl.append(np.average(jsd_rows(P[keep], Qs), weights=w))
    # one-hot JSD of the same steps (current metric, per step)
    pch = S["prob"][S["off"][:-1] + S["pos"]]
    LOG2 = math.log(2.0)
    oh = 0.5 * ((1 - pch) * LOG2 + pch * np.log(2 * np.clip(pch, 1e-300, 1) / (1 + pch)) + np.log(2 / (1 + pch)))
    inkeep = keep[gid]
    return dict(groups=int(keep.sum()), steps_covered=float(w.sum() / len(gid)), mean_n=float(w.mean()),
                jsd_w=float(np.average(j, weights=w)), jsd_unw=float(j.mean()), floor_w=float(np.mean(fl)),
                onehot_same_steps=float(oh[inkeep].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--floor-draws", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--mid", default=os.path.join(HERE, "results", "jsd_grouped", "link_mid_fix5c.csv"),
                    help="csv lid,x,y (UTM 10N, m) of link midpoints (fix5c: from roadnet/data/sf_drive_car_neatfix5c.gpkg)")
    ap.add_argument("--tag", default="city_neatfix5c")
    a = ap.parse_args()
    import ctypes
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)    # below normal: training runs are going on
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)
    out_dir = os.path.join(HERE, "results", "jsd_grouped"); os.makedirs(out_dir, exist_ok=True)
    M = pd.read_csv(a.mid).sort_values("lid")
    mid = M[["x", "y"]].values
    rows, data, data_dir = [], None, None
    for name in a.runs:
        rdir = os.path.join(HERE, "runs", name)
        cache = os.path.join(rdir, f"nextprob_{'test' if a.split == 2 else 'val'}.npz")
        if os.path.exists(cache):
            S = dict(np.load(cache))
        else:
            ck = t.load(os.path.join(rdir, "best.pt"), map_location="cpu", weights_only=False)
            args = A_(); args.__dict__.update(ck["args"])
            if data is None or data_dir != args.data:
                data, data_dir = rcm.Data(args.data), args.data
            model = build(args, data); load_model_state(model, ck["model"]); model.eval()
            t0 = time.time()
            S = next_probs(model, data, a.split)
            np.savez_compressed(cache, **S)
            print(f"{name}: {len(S['k']):,} decision steps, {time.time() - t0:.0f}s", flush=True)
        rng = np.random.default_rng(0)
        for vname, cell, tkey in VARIANTS:
            r = grouped(S, mid, cell, tkey, a.min_n, a.floor_draws, rng)
            rows.append(dict(run=name, variant=vname, min_n=a.min_n, **r))
            print(json.dumps(rows[-1]), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{a.tag}.csv"), index=False)
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    main()

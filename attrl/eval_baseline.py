"""
Test-split evaluation of NRL / RL-LS (baselines.py), and of any rcm model (RL, Res-RL, ResDGCN-RL) through the same
code path, with the metrics of evaluate.py + path_overlap.py and the caches that ed_eval.py / jsd_grouped.py reuse.

Every model is reduced to a next-link score on the transitions for each trip's destination (or OD):
    RL / rcm models  score = exp(u) z[a]          (z = (I - M)^{-1} e_d, as evaluate.py)
    RL-LS            score = exp(u_od) z_od[a]    (u_od = v + w_LS LS^{od})
    NRL              score = P(a | k, d)          (absorbing d, exact fixed point)
P(a | k) = score / sum of the scores of k's successors. Per trip:
    NLL   model NLL: RL / rcm / RL-LS  -sum u + log z[o]   (evaluate.py);  NRL  -sum log P   (PD-100 nrl_dests_nll)
    seqNLL  -sum log P(a_{i+1} | a_i)  for every model (= NLL - log z_d[d] for the RL family): same quantity for all
    ACP, JSD (one-hot), BLEU (greedy path)          as evaluate.py
    overlap row (recall, precision, jaccard, ...)  as path_overlap.py
    greedy path, next-link distributions           caches for ed_eval.py (greedy_test.npz), jsd_grouped.py (nextprob_test.npz)
Writes to --out (default: the run directory): pertraj_test.npy (i, nll, acp, jsd, bleu), seqnll_test.npy (i, seqnll),
overlap_test.npy, greedy_test.npz, nextprob_test.npz, eval_test.json. Existing files are never overwritten unless
--force (an existing file is renamed to *.bak<time> then).

  python eval_baseline.py --run city_neatfix5c/nrl
  python eval_baseline.py --run city_neatfix5c/rl --out results/baseline_check/rl --max-groups 40   (check vs evaluate.py)
"""
import argparse, ctypes, json, math, os, time
import numpy as np, torch as t
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import rcm, baselines as B
from train import build as rcm_build, load_model_state

HERE = os.path.dirname(os.path.abspath(__file__))
LOG2 = math.log(2.0)


class A_:
    pass


def load(run):
    rdir = os.path.join(HERE, "runs", run)
    ck = t.load(os.path.join(rdir, "best.pt"), map_location="cpu", weights_only=False)
    args = A_(); args.__dict__.update(ck["args"])
    return rdir, ck, args


def score_source(model, kind, data, di, h, ids):
    """yields (rows into ids, score [nT] or None, nll per row) for one (date, hour) group."""
    if kind == "rcm":
        with t.no_grad():
            u = model.utility(di, h).double().numpy()
        Mv = np.exp(u)
        d_u, d_inv = np.unique(data.dest[ids], return_inverse=True)
        _, X = rcm.solve_dest(t.tensor(u), data, d_u)
        for j in range(len(d_u)):
            rows = np.flatnonzero(d_inv == j)
            z = X[:, j]
            nll = []
            for r in rows:
                i = ids[r]; o = data.origin[i]
                tau = data.tau[data.tau_off[i]:data.tau_off[i + 1]]
                nll.append(-u[tau].sum() + math.log(z[o]) if (z[o] > 0 and np.isfinite(z[o])) else np.nan)
            yield rows, Mv * z[data.a], np.array(nll)
    elif kind == "nrl":
        d_u, d_inv = np.unique(data.dest[ids], return_inverse=True)
        for j, (d, P) in enumerate(model.policies(di, h, d_u)):
            rows = np.flatnonzero(d_inv == j)
            with np.errstate(divide="ignore"):
                lp = np.log(P)
            nll = np.array([-lp[data.tau[data.tau_off[ids[r]]:data.tau_off[ids[r] + 1]]].sum() for r in rows])
            yield rows, P, nll
    else:                                                                  # rlls
        grp = model.groups_of(ids)
        rows_of = {od: np.array(rr) for od, rr in grp}
        for (o, d), u, Mv, x in model.policies(di, h, [od for od, _ in grp]):
            rows = rows_of[(o, d)]
            ok = x[o] > 0 and np.isfinite(x[o])
            nll = np.array([-u[data.tau[data.tau_off[ids[r]]:data.tau_off[ids[r] + 1]]].sum() + math.log(x[o])
                            if ok else np.nan for r in rows])
            yield rows, Mv * x[data.a], nll


def evaluate(model, kind, data, split, max_steps, batch=2048, max_groups=0, log=print):
    tstart = np.searchsorted(data.k, np.arange(data.L + 1)); deg = np.diff(tstart)
    length = np.asarray(data.length_m, dtype=float)
    smooth = SmoothingFunction().method1
    per, seq, ovl, g_ids, g_paths, recs, flat = [], [], [], [], [], [], []
    groups = data.groups(split, batch)
    t0 = time.time()
    for gi, (di, h, ids) in enumerate(groups):
        if max_groups and gi >= max_groups:
            break
        for rows, score, nll in score_source(model, kind, data, di, h, ids):
            den = np.add.reduceat(score, tstart[:-1])                      # per state k (deg >= 1 for every k)
            for r, nl in zip(rows, nll):
                i = ids[r]; o, d = int(data.origin[i]), int(data.dest[i])
                tau = data.tau[data.tau_off[i]:data.tau_off[i + 1]]
                obs = data.seq[data.off[i]:data.off[i + 1]].astype(int).tolist()
                path = [o]
                if not np.isfinite(nl):
                    per.append((i, np.nan, np.nan, np.nan, np.nan)); seq.append((i, np.nan))
                else:
                    ks = data.k[tau]
                    p = np.clip(score[tau] / den[ks], 1e-300, 1.0)
                    acp = float(np.exp(np.log(p).sum()))
                    jsd = float(np.mean(0.5 * ((1 - p) * LOG2 + p * np.log(2 * p / (1 + p)) + np.log(2 / (1 + p)))))
                    cur = o
                    for _ in range(max_steps):
                        s0, s1 = tstart[cur], tstart[cur + 1]
                        if s1 == s0:
                            break
                        nxt = int(data.a[s0 + int(np.argmax(score[s0:s1]))])
                        if nxt == cur:
                            break
                        path.append(nxt); cur = nxt
                        if nxt == d:
                            break
                    bleu = sentence_bleu([obs], path, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
                    per.append((i, nl, acp, jsd, bleu)); seq.append((i, float(-np.log(p).sum())))
                    for tt, k in zip(tau, ks):
                        if deg[k] < 2:
                            continue
                        s0, s1 = tstart[k], tstart[k + 1]
                        w = score[s0:s1]
                        if not (w.sum() > 0):
                            continue
                        recs.append((i, k, tt - s0, d, di, h)); flat.append(w / w.sum())
                P_, O_ = set(path), set(obs)
                lp, lo = length[list(P_)].sum(), length[list(O_)].sum()
                li, lu = length[list(P_ & O_)].sum(), length[list(P_ | O_)].sum()
                ovl.append((i, li / lo, li / lp, li / lu, float(path[-1] == d), float(path == obs), lo, lp))
                g_ids.append(i); g_paths.append(path)
        if gi % 20 == 0:
            log(f"  group {gi + 1}/{len(groups)} trips {len(per):,} {time.time() - t0:.0f}s "
                f"{getattr(model, 'stats', '')}")
    R = np.array(recs, dtype=np.int64)
    off = np.r_[0, np.cumsum([len(f) for f in flat])]
    nextp = dict(traj=R[:, 0], k=R[:, 1], pos=R[:, 2], dest=R[:, 3], date=R[:, 4], hour=R[:, 5],
                 prob=np.concatenate(flat), off=off)
    goff = np.r_[0, np.cumsum([len(p) for p in g_paths])]
    greedy = dict(ids=np.array(g_ids), path=np.concatenate(g_paths).astype(np.int64), off=goff)
    return np.array(per), np.array(seq), np.array(ovl), greedy, nextp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None, help="output directory (default: the run directory)")
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-groups", type=int, default=0, help="check: only the first N groups")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)
    rdir, ck, args = load(a.run)
    out = rdir if a.out is None else (a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out))
    os.makedirs(out, exist_ok=True)
    tag = "test" if a.split == 2 else "val"
    names = [f"pertraj_{tag}.npy", f"seqnll_{tag}.npy", f"overlap_{tag}.npy", f"greedy_{tag}.npz",
             f"nextprob_{tag}.npz", f"eval_{tag}.json"]
    exist = [n for n in names if os.path.exists(os.path.join(out, n))]
    if exist and not a.force:
        raise SystemExit(f"{out} already has {exist}; use --force (they are renamed, not deleted) or --out")
    data = rcm.Data(args.data)
    data.length_m = np.load(os.path.join(HERE, args.data, "net.npz"))["length_m"]
    if args.model in ("nrl", "rlls"):
        args.threads = a.threads
        model, kind = B.build(args, data), args.model
    else:
        model, kind = rcm_build(args, data), "rcm"
    load_model_state(model, ck["model"]); model.eval()
    print(f"{a.run} ({kind}) epoch {ck['epoch']}: {model.describe()}", flush=True)
    t0 = time.time()
    per, seq, ovl, greedy, nextp = evaluate(model, kind, data, a.split, a.max_steps, max_groups=a.max_groups,
                                            log=lambda s: print(s, flush=True))
    stamp = time.strftime("%m%d%H%M")
    for n in exist:
        os.replace(os.path.join(out, n), os.path.join(out, n + f".bak{stamp}"))
    ok = np.isfinite(per[:, 1])
    res = {"run": a.run, "ckpt": "best.pt", "epoch": ck["epoch"], "split": a.split, "n": int(ok.sum()),
           "skipped": int((~ok).sum()), "NLL_mean": float(np.mean(per[ok, 1])), "LL": float(-np.sum(per[ok, 1])),
           "seqNLL_mean": float(np.nanmean(seq[:, 1])), "ACP": float(np.mean(per[ok, 2])),
           "JSD": float(np.mean(per[ok, 3])), "BLEU": float(np.nanmean(per[ok, 4])),
           "overlap_recall": float(ovl[:, 1].mean()), "overlap_precision": float(ovl[:, 2].mean()),
           "overlap_jaccard": float(ovl[:, 3].mean()), "reached": float(ovl[:, 4].mean()),
           "exact": float(ovl[:, 5].mean()), "params": model.describe(),
           "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
           "evaluator": "eval_baseline.py", "max_groups": a.max_groups, "time_s": round(time.time() - t0)}
    np.save(os.path.join(out, f"pertraj_{tag}.npy"), per)
    np.save(os.path.join(out, f"seqnll_{tag}.npy"), seq)
    np.save(os.path.join(out, f"overlap_{tag}.npy"), ovl)
    np.savez_compressed(os.path.join(out, f"greedy_{tag}.npz"), **greedy)
    np.savez_compressed(os.path.join(out, f"nextprob_{tag}.npz"), **nextp)
    with open(os.path.join(out, f"eval_{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

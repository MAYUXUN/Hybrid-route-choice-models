"""Per-step log-probabilities of the observed transitions, log P(a_{i+1} | a_i, d), on the test split.
-sum over a trip = its NLL (as evaluate.py). Saved to runs/<run>/steps_test.npz:
  traj (trip row in trajs.npz), tau (transition index in net.npz), logp, nalt (alternatives without U-turns).
Used by neat_where.py to place the old-vs-neat likelihood differences on the map.

Usage: python step_logp.py --runs city/rl city_neat/rl [--threads 6]
"""
import argparse, math, os
import numpy as np, torch as t
import rcm
from train import build, load_model_state
from evaluate import A_

HERE = os.path.dirname(os.path.abspath(__file__))


@t.no_grad()
def steps(model, data, split, batch=2048):
    tstart = np.searchsorted(data.k, np.arange(data.L + 1))
    real = (data.ut == 0)
    nalt_k = np.add.reduceat(real.astype(np.int32), tstart[:-1]) * (np.diff(tstart) > 0)
    T, TAU, LP = [], [], []
    for di, h, ids in data.groups(split, batch):
        u = model.utility(di, h).double().numpy()
        Mv = np.exp(u)
        d_u, d_inv = np.unique(data.dest[ids], return_inverse=True)
        _, X = rcm.solve_dest(t.tensor(u), data, d_u)
        for i, dj in zip(ids, d_inv):
            z = X[:, dj]
            tau = data.tau[data.tau_off[i]:data.tau_off[i + 1]]
            o = data.origin[i]
            if not (z[o] > 0 and np.isfinite(z[o])):
                continue
            ks = data.k[tau]
            num = Mv[tau] * z[data.a[tau]]
            den = np.array([np.dot(Mv[tstart[k]:tstart[k + 1]], z[data.a[tstart[k]:tstart[k + 1]]]) for k in ks])
            T.append(np.full(len(tau), i)); TAU.append(tau); LP.append(np.log(np.clip(num / den, 1e-300, 1.0)))
    tau = np.concatenate(TAU)
    return dict(traj=np.concatenate(T).astype(np.int32), tau=tau.astype(np.int32), logp=np.concatenate(LP),
                nalt=nalt_k[data.k[tau]].astype(np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)
    cache = {}
    for name in a.runs:
        rdir = os.path.join(HERE, "runs", name)
        ck = t.load(os.path.join(rdir, "best.pt"), map_location="cpu", weights_only=False)
        args = A_(); args.__dict__.update(ck["args"])
        if args.data not in cache:
            cache.clear(); cache[args.data] = rcm.Data(args.data)
        data = cache[args.data]
        model = build(args, data)
        load_model_state(model, ck["model"]); model.eval()
        r = steps(model, data, a.split)
        np.savez_compressed(os.path.join(rdir, "steps_test.npz" if a.split == 2 else "steps_val.npz"), **r)
        nll = -np.bincount(r["traj"], weights=r["logp"])[np.unique(r["traj"])]
        print(f"{name}: steps {len(r['tau']):,} trips {len(np.unique(r['traj'])):,} mean NLL {nll.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()

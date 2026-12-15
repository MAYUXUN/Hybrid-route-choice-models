"""Length-based overlap between the most probable (greedy) path of a model and the observed path, per test trip.

Network-independent comparison of models trained on different networks (e.g. data_city vs data_city_neat): both
paths are measured in metres on their own network, so the measures do not depend on how finely the network is cut.
For trip i with observed links O and greedy path P (from the origin, always the most probable next link, as for
BLEU in evaluate.py, until the destination link or --max-steps):
    recall    = len(P & O) / len(O)       share of the observed route (m) that the model's path follows
    precision = len(P & O) / len(P)
    jaccard   = len(P & O) / len(P | O)
    reached   = P ends at the destination link;  exact = P == O
Saves runs/<run>/overlap_test.npy with columns (traj index, recall, precision, jaccard, reached, exact, obs_m, pred_m).

Usage: python path_overlap.py --runs city/rl city/resrl city_neat/rl ... [--split 2] [--threads 3]
"""
import argparse, os, time
import numpy as np, torch as t
import rcm
from train import build, load_model_state

HERE = os.path.dirname(os.path.abspath(__file__))


class A_:
    pass


@t.no_grad()
def overlap(model, data, split, max_steps, batch=2048, max_groups=0):
    tstart = np.searchsorted(data.k, np.arange(data.L + 1))
    length = np.asarray(data.length_m, dtype=float)
    rows = []
    for gi, (di, h, ids) in enumerate(data.groups(split, batch)):
        if max_groups and gi >= max_groups:
            break
        u = model.utility(di, h).double().numpy()
        Mv = np.exp(u)
        d_u, d_inv = np.unique(data.dest[ids], return_inverse=True)
        _, X = rcm.solve_dest(t.tensor(u), data, d_u)
        for i, dj in zip(ids, d_inv):
            z = X[:, dj]
            o, d = int(data.origin[i]), int(data.dest[i])
            obs = data.seq[data.off[i]:data.off[i + 1]].astype(int)
            path, cur = [o], o
            for _ in range(max_steps):
                s0, s1 = tstart[cur], tstart[cur + 1]
                if s1 == s0:
                    break
                nxt = int(data.a[s0 + int(np.argmax(Mv[s0:s1] * z[data.a[s0:s1]]))])
                if nxt == cur:
                    break
                path.append(nxt); cur = nxt
                if nxt == d:
                    break
            P, O = set(path), set(obs.tolist())
            lp, lo = length[list(P)].sum(), length[list(O)].sum()
            li = length[list(P & O)].sum()
            lu = length[list(P | O)].sum()
            rows.append((i, li / lo, li / lp, li / lu, float(path[-1] == d), float(path == obs.tolist()), lo, lp))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-groups", type=int, default=0, help="test: only the first N (date, hour) groups")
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
        if not hasattr(data, "length_m"):
            data.length_m = np.load(os.path.join(HERE, args.data, "net.npz"))["length_m"]
        model = build(args, data); load_model_state(model, ck["model"]); model.eval()
        t0 = time.time()
        r = overlap(model, data, a.split, a.max_steps, max_groups=a.max_groups)
        if not a.max_groups:
            np.save(os.path.join(rdir, f"overlap_{'test' if a.split == 2 else 'val'}.npy"), r)
        print(f"{name}: n {len(r):,} recall {r[:, 1].mean():.4f} precision {r[:, 2].mean():.4f} jaccard {r[:, 3].mean():.4f} "
              f"reached {r[:, 4].mean():.3f} exact {r[:, 5].mean():.4f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

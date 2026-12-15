"""Edit Distance (ED) metric (user 2026-12-08: "acp不用了，我们加这个ed"; definition as in the paper the user showed,
following Choi et al. 2021):

    ED = 1/N * sum_i min( Edit(x_hat_i, x_ref) / T_ref , 1 )

x_hat_i   predicted trajectory of test trip i: the greedy most-probable path from its origin link to its destination
          link at its date/hour (the same path BLEU uses in evaluate.py: argmax of P(.|k,d) each step, stop at d,
          at a dead end / self-loop, or after --max-steps links)
x_ref     a real test trajectory with the same OD (origin link, destination link); when several test trips share the
          OD, the smallest normalised distance over all of them is kept ("keep the best performance")
T_ref     number of links of that reference;  Edit = Levenshtein distance on link sequences (insert / delete /
          substitute, cost 1 each).  N = number of test trips. Lower is better (0 .. 1).
Greedy paths are cached in runs/<run>/greedy_test.npz; per-trip ED in runs/<run>/ed_test.npy (trip id, ED, #refs);
summary runs/<run>/eval_ed_test.json.  Run:  python ed_eval.py --runs city_neatfix5c/resrl ...
"""
import argparse, ctypes, json, os, time
import numpy as np, torch as t
import rcm
from train import build, load_model_state

HERE = os.path.dirname(os.path.abspath(__file__))


class A_:
    pass


def levenshtein(x, y):
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return max(n, m)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        xi = x[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (xi != y[j - 1]))
        prev = cur
    return prev[m]


@t.no_grad()
def greedy_paths(model, data, split, max_steps, batch=2048):
    tstart = np.searchsorted(data.k, np.arange(data.L + 1))
    ids_out, paths = [], []
    for di, h, ids in data.groups(split, batch):
        u = model.utility(di, h).double().numpy()
        Mv = np.exp(u)
        d_u, d_inv = np.unique(data.dest[ids], return_inverse=True)
        _, X = rcm.solve_dest(t.tensor(u), data, d_u)
        for i, dj in zip(ids, d_inv):
            z = X[:, dj]
            o, d = int(data.origin[i]), int(data.dest[i])
            path, cur = [o], o
            if z[o] > 0 and np.isfinite(z[o]):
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
            ids_out.append(i); paths.append(path)
    off = np.r_[0, np.cumsum([len(p) for p in paths])]
    return np.array(ids_out), np.concatenate(paths).astype(np.int64), off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)    # below normal
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)
    tag = "test" if a.split == 2 else "val"
    data, data_dir = None, None
    for name in a.runs:
        rdir = os.path.join(HERE, "runs", name)
        ck = t.load(os.path.join(rdir, "best.pt"), map_location="cpu", weights_only=False)
        args = A_(); args.__dict__.update(ck["args"])
        if data is None or data_dir != args.data:
            data, data_dir = rcm.Data(args.data), args.data
            # references: real test trajectories by OD
            idx = np.flatnonzero(data.split == a.split)
            refs = {}
            for i in idx:
                refs.setdefault((int(data.origin[i]), int(data.dest[i])), []).append(i)
            seqs = {i: data.seq[data.off[i]:data.off[i + 1]].tolist() for i in idx}
        cache = os.path.join(rdir, f"greedy_{tag}.npz")
        t0 = time.time()
        if os.path.exists(cache):
            G = np.load(cache); ids, flat, off = G["ids"], G["path"], G["off"]
        else:
            model = build(args, data); load_model_state(model, ck["model"]); model.eval()
            ids, flat, off = greedy_paths(model, data, a.split, a.max_steps)
            np.savez_compressed(cache, ids=ids, path=flat, off=off)
        rows = []
        for r, i in enumerate(ids):
            pred = flat[off[r]:off[r + 1]].tolist()
            R = refs[(int(data.origin[i]), int(data.dest[i]))]
            best = min(min(levenshtein(pred, seqs[j]) / len(seqs[j]), 1.0) for j in R)
            rows.append((i, best, len(R)))
        E = np.array(rows)
        np.save(os.path.join(rdir, f"ed_{tag}.npy"), E)
        res = {"run": name, "ckpt": "best.pt", "epoch": ck["epoch"], "split": a.split, "n": int(len(E)),
               "ED": float(E[:, 1].mean()), "ED_own_ref_only_trips": int((E[:, 2] == 1).sum()),
               "reached_dest": float(np.mean([flat[off[r + 1] - 1] == data.dest[i] for r, i in enumerate(ids)])),
               "max_steps": a.max_steps, "time_s": round(time.time() - t0)}
        json.dump(res, open(os.path.join(rdir, f"eval_ed_{tag}.json"), "w"), indent=2)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

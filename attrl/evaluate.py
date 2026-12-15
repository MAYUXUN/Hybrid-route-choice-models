"""
Evaluate trained models on the test (or val) split with the PD-100 metrics.

  NLL   mean per trajectory  -sum u + log z_d[o]      (also LL = -sum NLL)
  ACP   mean over trajectories of the path probability  prod_i P(a_{i+1} | a_i, d)   (RLBase.get_prob)
  JSD   mean over trajectories of the mean over steps of JSD(P(.|k,d), one-hot(a))   (RLBase.get_jsd)
  BLEU  sentence BLEU (1-4 grams, smoothing method1) between the greedy most-probable path
        and the observed path (RLBase.get_bleu). Greedy decoding stops at d or after
        --max-steps links (PD-100 used 50 on a 1k-link network; SF paths are longer).
Per-trajectory NLL is saved for paired comparisons (report.py).

Usage: python evaluate.py --runs rl resdgcn att_full att_notraffic att_nostatic [--split 2]
"""
import argparse, json, math, os, time
import numpy as np, torch as t
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import rcm
from train import build, load_model_state

HERE = os.path.dirname(os.path.abspath(__file__))
LOG2 = math.log(2.0)


class A_:
    pass


@t.no_grad()
def evaluate(model, data, split, max_steps, batch=2048, bleu_every=1):
    net = data
    tstart = np.searchsorted(net.k, np.arange(net.L + 1))
    smooth = SmoothingFunction().method1
    rows = []                                              # traj id, nll, acp, jsd, bleu
    for di, h, ids in data.groups(split, batch):
        u = model.utility(di, h).double().numpy()
        Mv = np.exp(u)
        d_u, d_inv = np.unique(data.dest[ids], return_inverse=True)
        _, X = rcm.solve_dest(t.tensor(u), data, d_u)
        for j, (i, dj) in enumerate(zip(ids, d_inv)):
            z = X[:, dj]
            tau = data.tau[data.tau_off[i]:data.tau_off[i + 1]]
            o, d = data.origin[i], data.dest[i]
            if not (z[o] > 0 and np.isfinite(z[o])):
                rows.append((i, np.nan, np.nan, np.nan, np.nan)); continue
            nll = -u[tau].sum() + math.log(z[o])
            ks = net.k[tau]
            num = Mv[tau] * z[net.a[tau]]
            den = np.array([np.dot(Mv[tstart[k]:tstart[k + 1]], z[net.a[tstart[k]:tstart[k + 1]]]) for k in ks])
            p = np.clip(num / den, 1e-300, 1.0)
            acp = float(np.exp(np.log(p).sum()))
            jsd = float(np.mean(0.5 * ((1 - p) * LOG2 + p * np.log(2 * p / (1 + p)) + np.log(2 / (1 + p)))))
            bleu = np.nan
            if (i % bleu_every) == 0:
                path, cur = [int(o)], int(o)
                for _ in range(max_steps):
                    s0, s1 = tstart[cur], tstart[cur + 1]
                    if s1 == s0:
                        break
                    nxt = int(net.a[s0 + int(np.argmax(Mv[s0:s1] * z[net.a[s0:s1]]))])
                    if nxt == cur:
                        break
                    path.append(nxt); cur = nxt
                    if nxt == d:
                        break
                ref = data.seq[data.off[i]:data.off[i + 1]].tolist()
                bleu = sentence_bleu([ref], path, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
            rows.append((i, nll, acp, jsd, bleu))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", type=int, default=2, help="1 = val, 2 = test")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)                     # see train.py: avoid OpenBLAS oversubscription
    data = None
    for name in a.runs:
        rdir = os.path.join(HERE, "runs", name)
        ck = t.load(os.path.join(rdir, a.ckpt), map_location="cpu", weights_only=False)
        args = A_(); args.__dict__.update(ck["args"])
        if data is None:
            data = rcm.Data(args.data)
        model = build(args, data)
        load_model_state(model, ck["model"]); model.eval()
        t0 = time.time()
        r = evaluate(model, data, a.split, a.max_steps)
        ok = np.isfinite(r[:, 1])
        res = {"run": name, "ckpt": a.ckpt, "epoch": ck["epoch"], "split": a.split,
               "n": int(ok.sum()), "skipped": int((~ok).sum()),
               "NLL_mean": float(np.mean(r[ok, 1])), "LL": float(-np.sum(r[ok, 1])),
               "ACP": float(np.mean(r[ok, 2])), "JSD": float(np.mean(r[ok, 3])),
               "BLEU": float(np.nanmean(r[ok, 4])), "params": model.describe(),
               "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
               "time_s": round(time.time() - t0)}
        tag = "test" if a.split == 2 else "val"
        np.save(os.path.join(rdir, f"pertraj_{tag}.npy"), r)
        with open(os.path.join(rdir, f"eval_{tag}.json"), "w") as fh:
            json.dump(res, fh, indent=2)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

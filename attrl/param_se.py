"""Standard errors of the systematic-utility parameters of trained runs (classical, inverse observed information).

For each run: the 'sys' parameters at best.pt
  RL / Res-RL: w_tt, w_spd, w_turn, const;  ResDGCN-RL: + alpha, beta, gamma;
  RL-LS: + LS (link size);  NRL: + q_tt, q_spd, q_outdeg (scale weights),
with the residual weights theta (Res-RL / ResDGCN-RL) held fixed at their estimates (conditional standard errors;
theta has 1e5-1e6 entries). The Hessian of the training-set NLL (the estimation sample) with respect to the sys
parameters is built by central differences of the exact gradient: H[:, j] = (g(b + h e_j) - g(b - h e_j)) / 2h,
symmetrised. Cov = H^-1, SE = sqrt(diag Cov), t = estimate / SE, two-sided normal p.

--frac f < 1 builds the Hessian on a fixed random f-share of the training trips (seed 0, the same trips in every
pass) and scales it by n_train / n_used (the Hessian is a sum over trips), for slow models (RL-LS, NRL).

Run:  python param_se.py --runs city_neatfix5b/rl city_neatfix5b/resrl ... --out results/param_se/param_se_fix5b.csv
      [--frac 0.25] [--step 1e-3] [--threads 3]
      -> the csv (appended run by run; a run already in it is skipped) + runs/<run>/param_se.json + printed table
"""
import argparse, json, math, os, time
import numpy as np, pandas as pd, torch as t
import rcm
from train import build, load_model_state

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = {"rl": "RL", "rlls": "RL-LS", "nrl": "NRL", "resrl": "Res-RL", "resdgcn": "ResDGCN-RL"}


class A_:
    pass


def sys_params(model, kind):
    names = ["w_tt", "w_spd", "w_turn", "const"]
    ps = [model.feature_weight]
    if kind == "rlls":
        names += ["LS"]
    elif kind == "nrl":
        names += ["q_tt", "q_spd", "q_outdeg"]; ps += [model.scale_weight]
    elif hasattr(model, "abg_logit"):                   # ResDGCNSum3: (alpha, beta, gamma) = 3 softmax(l_a, l_b, 0)
        names += ["logit_alpha", "logit_beta"]; ps += [model.abg_logit]
    elif hasattr(model, "raw_alpha"):
        names += ["alpha", "beta", "gamma"]; ps += [model.raw_alpha, model.raw_beta, model.raw_gamma]
    return names, ps


def flat_get(ps):
    return np.concatenate([p.detach().double().reshape(-1).numpy() for p in ps])


def flat_set(ps, x):
    i = 0
    with t.no_grad():
        for p in ps:
            n = p.numel(); p.copy_(t.tensor(x[i:i + n], dtype=p.dtype).reshape(p.shape)); i += n


def grad_pass(model, data, ps, groups, baseline):
    """Gradient (float64) of the total NLL over `groups` w.r.t. ps, the NLL itself and the number of trips."""
    g = np.zeros(sum(p.numel() for p in ps)); tot = 0.0; n = 0
    for di, h, ids in groups:
        if baseline:                                   # baselines.py: chunk() accumulates d(sum_ok NLL) into .grad
            for p in ps:
                p.grad = None
            nll = model.chunk(di, h, ids, need_grad=True, scale=1.0)
            ok = t.isfinite(nll) & (nll >= 0)
            g += np.concatenate([(p.grad if p.grad is not None else t.zeros_like(p)).double().reshape(-1).numpy()
                                 for p in ps])
            tot += float(nll[ok].double().sum()); n += int(ok.sum())
            continue
        nll = rcm.chunk_nll(model, data, di, h, ids, need_grad=True)
        ok = t.isfinite(nll) & (nll >= 0)
        loss = nll[ok].sum()
        gr = t.autograd.grad(loss, ps)
        g += np.concatenate([x.double().reshape(-1).numpy() for x in gr])
        tot += float(loss.double()); n += int(ok.sum())
    return g, tot, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--step", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--frac", type=float, default=1.0, help="share of training trips used for the Hessian")
    ap.add_argument("--out", default="results/city_param_se.csv")
    a = ap.parse_args()
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)
    out = os.path.join(HERE, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set(pd.read_csv(out, encoding="utf-8-sig").run) if os.path.exists(out) else set()
    data, data_dir = None, None
    for run in a.runs:
        if run in done:
            print(f"[skip] {run} already in {a.out}", flush=True)
            continue
        ck = t.load(os.path.join(HERE, "runs", run, "best.pt"), map_location="cpu", weights_only=False)
        args = A_(); args.__dict__.update(ck["args"])
        if data is None or args.data != data_dir:
            data, data_dir = rcm.Data(args.data), args.data
        baseline = args.model in ("rlls", "nrl")
        if baseline:
            import baselines as B
            args.threads = a.threads
            model = B.build(args, data)
        else:
            model = build(args, data)
        load_model_state(model, ck["model"]); model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        names, ps = sys_params(model, args.model)
        for p in ps:
            p.requires_grad_(True)
        groups = data.groups(0, a.batch)
        n_all = int(sum(len(ids) for _, _, ids in groups))
        if a.frac < 1:
            rs = np.random.default_rng(0)
            groups = [(di, h, ids[rs.random(len(ids)) < a.frac]) for di, h, ids in groups]
            groups = [g_ for g_ in groups if len(g_[2])]
        b = flat_get(ps); k = len(b)
        t0 = time.time()
        g0, nll0, n = grad_pass(model, data, ps, groups, baseline)
        print(f"{run}: {n:,} of {n_all:,} training trajectories, NLL {nll0:,.1f}, |grad| {np.abs(g0).max():.3g} "
              f"({time.time() - t0:.0f} s per pass; {2 * k} more passes)", flush=True)
        H = np.zeros((k, k))
        for j in range(k):
            e = np.zeros(k); e[j] = a.step
            flat_set(ps, b + e); gp, _, _ = grad_pass(model, data, ps, groups, baseline)
            flat_set(ps, b - e); gm, _, _ = grad_pass(model, data, ps, groups, baseline)
            H[:, j] = (gp - gm) / (2 * a.step)
            print(f"  column {j + 1}/{k} ({names[j]}) done, {time.time() - t0:.0f} s", flush=True)
        flat_set(ps, b)
        asym = np.abs(H - H.T).max() / np.abs(H).max()
        H = (H + H.T) / 2
        scale = n_all / n                                   # subsample -> full training set
        Hf = H * scale
        ev = np.linalg.eigvalsh(Hf)
        cov = np.linalg.inv(Hf)
        se = np.sqrt(np.diag(cov))
        corr = cov / np.outer(se, se)
        lam = float(getattr(args, "lambda_ei", 0.0) or 0.0)
        rows = []
        for i, nm in enumerate(names):
            tv = b[i] / se[i]
            p = math.erfc(abs(tv) / math.sqrt(2))
            rows.append(dict(run=run, model=PAPER.get(args.model, args.model),
                             M=getattr(args, "res_m", "") if args.model in ("resrl", "resdgcn") else "",
                             lambda_ei=lam if args.model in ("resrl", "resdgcn") else "",
                             parameter=nm, estimate=round(b[i], 5), std_error=round(se[i], 5), t_value=round(tv, 2),
                             p_value=float(f"{p:.3g}"),
                             sig="***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "",
                             n_train=n_all, n_used=n, epoch=ck.get("epoch", ""),
                             hessian_min_eig=float(f"{ev.min():.4g}"), grad_at_estimate=float(f"{g0[i] * scale:.4g}")))
        if "logit_alpha" in names:          # ResDGCNSum3: alpha, beta, gamma = 3 softmax(l_a, l_b, 0), delta method
            ia = names.index("logit_alpha")
            v, Cv = rcm.abg_delta(b[ia:ia + 2], cov[ia:ia + 2, ia:ia + 2])
            for nm, est, var in zip(("alpha", "beta", "gamma"), v, np.diag(Cv)):
                se_ = math.sqrt(var) if var > 0 else float("nan"); tv = est / se_ if se_ > 0 else float("nan")
                p = math.erfc(abs(tv) / math.sqrt(2)) if se_ > 0 else float("nan")
                rows.append(dict(rows[0], parameter=nm, estimate=round(float(est), 5), std_error=round(se_, 5),
                                 t_value=round(tv, 2), p_value=float(f"{p:.3g}"),
                                 sig="***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "",
                                 grad_at_estimate=float("nan")))
        R = pd.DataFrame(rows)
        R.to_csv(out, mode="a", header=not os.path.exists(out), index=False, encoding="utf-8-sig")
        print(R[["parameter", "estimate", "std_error", "t_value", "p_value", "sig"]].to_string(index=False))
        print(f"  Hessian asymmetry {asym:.2e}, eigenvalues min {ev.min():.3g} max {ev.max():.3g}; correlations:\n"
              + pd.DataFrame(corr, index=names, columns=names).round(3).to_string(), flush=True)
        json.dump({"names": names, "estimate": b.tolist(), "hessian": Hf.tolist(), "cov": cov.tolist(),
                   "grad_at_estimate": (g0 * scale).tolist(), "step": a.step, "n_train": n_all, "n_used": n,
                   "frac": a.frac},
                  open(os.path.join(HERE, "runs", run, "param_se.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

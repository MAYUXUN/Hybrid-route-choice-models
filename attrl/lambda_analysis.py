"""Lambda (EI penalty) experiment, ResDGCN-RL on data_city: accuracy and the residual term against lambda.

Runs: runs/city/resdgcn (lambda 0, seed 42), runs/city/resdgcn_s7 (lambda 0, seed 7: seed-noise reference),
runs/city/resdgcn_lam<lambda> (run_lambda.py), runs/city/rl (lambda -> infinity limit: no residual).

Per run (test split, same trips for all):
  accuracy   NLL, ACP (eval_test.json / pertraj_test.npy), path overlap recall / jaccard / exact (overlap_test.npy);
             paired difference to lambda = 0 (seed 42) with its standard error.
  residual   ||theta_1||_F, ||theta_2||_F, EI = sum_m ||theta_m||_F (the penalised quantity; PD-100 reports -EI);
             theta entries with |theta| > 1e-3 / 1e-2; alpha, beta, gamma; systematic weights w;
             residual in the utility r = u - v (u: full utility, v: systematic part) on the observed transitions of
             the test trips: mean |r| per step, share of steps with |r| > 0.01, and mean sum of r per trip
             (how much the residual changes the observed path's utility);
             NLL_sys: test NLL of the same model with theta = 0 (systematic part only) -> residual gain
             = NLL_sys - NLL.
Writes results/lambda/lambda_table.csv and lambda_vs.png.
Run: python lambda_analysis.py [--threads 4]
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd, torch as t
import rcm
from train import build, load_model_state, evaluate_nll

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "lambda")
PRE = "city"
LAMS = None          # --lams: the lambdas to include (None = every run found)
BASE = "resdgcn"     # --run-base: runs <base>_lam<lambda> (12-15: resdgcn = alpha+beta+gamma = 3)


def runs():
    R = [("rl", None, f"runs/{PRE}/rl")]
    if LAMS is None or 0.0 in LAMS:
        R += [("resdgcn", 0.0, f"runs/{PRE}/{BASE}"), ("resdgcn s7", 0.0, f"runs/{PRE}/{BASE}_s7")]
    R = [r for r in R if os.path.exists(os.path.join(HERE, r[2], "eval_test.json"))]
    for p in glob.glob(os.path.join(HERE, "runs", PRE, f"{BASE}_lam*")):
        try:
            lam = float(re.sub(r".*_lam", "", p))
        except ValueError:                  # e.g. resdgcn_lam0.01_m5 (layer runs)
            continue
        if LAMS is not None and not any(abs(lam - l) < 1e-12 for l in LAMS):
            continue
        if os.path.exists(os.path.join(p, "eval_test.json")):
            R.append((f"resdgcn lam{lam:g}", lam, os.path.relpath(p, HERE).replace("\\", "/")))
    return sorted(R, key=lambda r: (r[1] is None, r[1] if r[1] is not None else 0, r[0]))


@t.no_grad()
def residual_stats(model, data, groups):
    """r = u - v on the observed transitions of the test trips in the given (date, hour) chunks."""
    absr, big, trip_sum, n_steps, n_trips = 0.0, 0, 0.0, 0, 0
    for di, h, ids in groups:
        v = model.base_utility(di, h)
        u = model.utility(di, h)
        r = (u - v).double().numpy()
        for i in ids:
            tau = data.tau[data.tau_off[i]:data.tau_off[i + 1]]
            ri = r[tau]
            absr += np.abs(ri).sum(); big += int((np.abs(ri) > 0.01).sum()); trip_sum += ri.sum()
            n_steps += len(tau); n_trips += 1
    return dict(res_abs_step=absr / n_steps, res_share_gt001=big / n_steps, res_sum_trip=trip_sum / n_trips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--groups", type=int, default=0, help="test (date,hour) chunks for the residual stats (0 = all)")
    ap.add_argument("--lams", default="", help="comma list of lambdas to include, e.g. 0.01,0.4,0.8,1.2,1.6,2 (default all)")
    ap.add_argument("--run-base", default="resdgcn", help="run name stem, e.g. resdgcn (alpha+beta+gamma = 3)")
    ap.add_argument("--prefix", default="city", help="runs/<prefix>/...; output results/lambda (city) or results/lambda_<prefix>")
    a = ap.parse_args()
    global OUT, PRE, LAMS, BASE
    PRE, BASE = a.prefix, a.run_base
    if a.lams:
        LAMS = [float(x) for x in a.lams.split(",")]
    if PRE != "city":
        OUT = os.path.join(HERE, "results", f"lambda_{PRE}" + ("" if BASE == "resdgcn" else f"_{BASE}"))
    os.makedirs(OUT, exist_ok=True)
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)
    data = rcm.Data(os.path.join(HERE, "data_city" if PRE == "city" else f"data_{PRE}"))
    test_groups = data.groups(2, 2048)
    if a.groups:
        rng = np.random.default_rng(0)
        test_groups = [test_groups[i] for i in sorted(rng.choice(len(test_groups), a.groups, replace=False))]
    cache = os.path.join(OUT, "residual_cache.json")
    C = json.load(open(cache)) if os.path.exists(cache) else {}

    def per_traj(run):
        pt = np.load(os.path.join(HERE, run, "pertraj_test.npy"))
        ov = np.load(os.path.join(HERE, run, "overlap_test.npy"))
        x = pd.DataFrame({"nll": pt[:, 1], "acp": pt[:, 2]}, index=pt[:, 0].astype(int))
        return x.join(pd.DataFrame({"recall": ov[:, 1], "jacc": ov[:, 3], "exact": ov[:, 5]}, index=ov[:, 0].astype(int)))

    R = runs()
    P = {lab: per_traj(run) for lab, _, run in R}
    common = None
    for x in P.values():
        common = x.index if common is None else common.intersection(x.index)
    base_lab = "resdgcn" if "resdgcn" in P else next(lab for lab, lam, _ in R if lam is not None)
    print("paired differences d_* are against", base_lab, flush=True)
    base = P[base_lab].loc[common]
    rows = []
    for lab, lam, run in R:
        x = P[lab].loc[common]
        row = dict(run=lab, lam=lam, path=run, trips=len(common))
        for k in ("nll", "acp", "recall", "jacc", "exact"):
            row[k] = x[k].mean()
            d = x[k] - base[k]
            row[f"d_{k}"] = d.mean(); row[f"se_{k}"] = d.std(ddof=1) / np.sqrt(len(d))
        ev = json.load(open(os.path.join(HERE, run, "eval_test.json")))
        ck = t.load(os.path.join(HERE, run, "best.pt"), map_location="cpu", weights_only=False)
        sd = ck["model"]
        row["best_epoch"] = ck.get("epoch")
        hp = os.path.join(HERE, run, "history.jsonl")
        row["epochs_run"] = sum(1 for _ in open(hp)) if os.path.exists(hp) else np.nan
        row["val_nll"] = ck["best"]["val"] if isinstance(ck.get("best"), dict) else np.nan
        w = sd["feature_weight"].numpy()
        for j, nm in enumerate(["w_tt", "w_spd", "w_turn", "w_const"]):
            row[nm] = float(w[j])
        if lab != "rl":
            th = [sd[f"theta_layers.{m}"] for m in range(2)]
            row["theta1_F"], row["theta2_F"] = (float(x_.norm()) for x_ in th)
            row["EI"] = row["theta1_F"] + row["theta2_F"]
            allth = t.cat(th).abs()
            row["theta_gt1e-3"] = int((allth > 1e-3).sum()); row["theta_gt1e-2"] = int((allth > 1e-2).sum())
            row["theta_n"] = int(allth.numel())
            row["alpha"], row["beta"], row["gamma"] = rcm.abg_from_state(sd)
            key = f"{run}|{row['best_epoch']}|{a.groups}"
            if key not in C:
                model = build(argparse.Namespace(model="resdgcn", res_m=2, abg_sum3="abg_logit" in sd), data)
                load_model_state(model, sd)
                st = residual_stats(model, data, test_groups)
                with t.no_grad():
                    for p_ in model.theta_layers:
                        p_.zero_()
                st["nll_sys"] = evaluate_nll(model, data, 2)[0]
                C[key] = st
                json.dump(C, open(cache, "w"), indent=1)
                print(f"{lab}: residual stats {st}", flush=True)
            row.update(C[key])
            row["residual_gain"] = row["nll_sys"] - ev["NLL_mean"]
        row["nll_all_test"] = ev["NLL_mean"]
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lambda_table.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["run", "lam", "best_epoch", "epochs_run", "nll", "d_nll", "se_nll", "acp", "d_acp", "recall", "d_recall",
            "exact", "EI", "theta1_F", "theta2_F", "theta_gt1e-2", "res_abs_step", "res_share_gt001", "res_sum_trip",
            "nll_sys", "residual_gain", "w_tt", "w_spd", "w_turn", "w_const", "alpha", "beta", "gamma"]
    print(T[[c for c in cols if c in T]].round(4).to_string(index=False))
    plot(T)


def plot(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = T[T.lam.notna() & (T.run != "resdgcn s7")].sort_values("lam")
    s7 = T[T.run == "resdgcn s7"]
    rl = T[T.run == "rl"]
    if len(L) < 2:
        return
    lam_pos = L.lam.where(L.lam > 0)
    x0 = lam_pos.min() / 3 if lam_pos.notna().any() else 1e-4
    xs = L.lam.where(L.lam > 0, x0).values
    INK, INK2, GRID, C1, C2 = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11})
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    panels = [("nll", "Test NLL per trip", 1), ("recall", "Path overlap recall (%)", 100),
              ("EI", "EI = Σ‖θ_m‖_F", 1), ("residual_gain", "Residual gain: NLL(θ=0) − NLL", 1)]
    for ax, (k, lab, sc) in zip(axs.flat, panels):
        ax.plot(xs, L[k] * sc, "o-", color=C1, lw=2, ms=7, mec="white", mew=1.2, label="ResDGCN-RL (seed 42)" if len(s7) else "ResDGCN-RL")
        if k in ("nll", "recall") and len(rl):
            ax.axhline(float(rl[k].iloc[0]) * sc, color=C2, lw=1.4, ls="--", label="RL (no residual)")
        if len(s7) and k in s7 and pd.notna(s7[k].iloc[0]):
            ax.plot([x0], [float(s7[k].iloc[0]) * sc], "s", color=INK2, ms=6, label="λ = 0, seed 7")
        ax.set_xscale("log"); ax.set_ylabel(lab, color=INK)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    for ax in axs[1]:
        ax.set_xlabel("λ (EI penalty; λ = 0 drawn at the left edge)" if (L.lam == 0).any() else "λ (EI penalty)", color=INK)
        # label a tick only if it is >= 0.16 decades from the next labelled one (right to left), so 1.2 / 1.6 / 2 do not overlap
        labs, last = [], None
        for x, v in zip(xs[::-1], L.lam.values[::-1]):
            ok = last is None or np.log10(last) - np.log10(x) >= 0.16
            labs.append(("0" if v == 0 else f"{v:g}") if ok else "")
            last = x if ok else last
        ax.set_xticks(xs); ax.set_xticklabels(labs[::-1], rotation=0)
    axs[0, 0].legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    fn = os.path.join(OUT, "lambda_vs.png")
    fig.savefig(fn, dpi=250, facecolor="white"); print("saved", fn)
    fj = fn[:-4] + ".jpg"                   # paper figures: JPG, 400 dpi
    fig.savefig(fj, dpi=400, facecolor="white", pil_kwargs={"quality": 95}); print("saved", fj)


if __name__ == "__main__":
    main()

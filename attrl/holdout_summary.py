"""Summary of the holdout experiments (run_holdout.py / run_holdout_side.py): splits th (temporal, train hour < 12),
thr (temporal, reverse), dh42 / dh1 (destination holdout, 2 seeds); models RL, Res-RL, ResDGCN-RL (lambda 0.01, M 2).
Per split x model: test n, NLL, BLEU, ED, overlap recall, one-hot JSD, empirical JSD (jsd_grouped 1km_3h, step-weighted),
best epoch, stop reason. Paired tests on identical test trips: Res-RL - RL and ResDGCN-RL - Res-RL (NLL, BLEU, ED, recall).
Writes results/holdout/summary.csv, summary_paired.csv, summary.md.
"""
import argparse, json, os
import numpy as np, pandas as pd

A = os.path.dirname(os.path.abspath(__file__))
SPLITS = [("th", "temporal (train < 12 h)"), ("thr", "temporal reversed"), ("dh42", "destination, seed 42"),
          ("dh1", "destination, seed 1")]
NET, JTAG, OUTD = "neatfix5c", "holdout", "holdout"   # --net neatfix5b: runs city_neatfix5b_<split>, results/holdout_fix5b
MODELS = [("rl", "RL"), ("resrl_lam0.01", "Res-RL"), ("resdgcn_lam0.01", "ResDGCN-RL")]


def load(split, run):
    rdir = os.path.join(A, "runs", f"city_{NET}_{split}", run)
    need = ["eval_test.json", "eval_ed_test.json", "pertraj_test.npy", "overlap_test.npy", "ed_test.npy", "DONE"]
    if not all(os.path.exists(os.path.join(rdir, f)) for f in need):
        return None
    e = json.load(open(os.path.join(rdir, "eval_test.json")))
    ed = json.load(open(os.path.join(rdir, "eval_ed_test.json")))
    done = json.load(open(os.path.join(rdir, "DONE")))
    jf = os.path.join(A, "results", "jsd_grouped", f"{JTAG}_{split}_{run}.csv")
    ej = np.nan
    if os.path.exists(jf):
        J = pd.read_csv(jf)
        ej = float(J.loc[J.variant == "1km_3h", "jsd_w"].iloc[0])
    P = np.load(os.path.join(rdir, "pertraj_test.npy")); O = np.load(os.path.join(rdir, "overlap_test.npy"))
    E = np.load(os.path.join(rdir, "ed_test.npy"))
    per = pd.DataFrame({"nll": P[:, 1], "bleu": P[:, 4]}, index=P[:, 0].astype(int))
    per = per.join(pd.DataFrame({"recall": O[:, 1]}, index=O[:, 0].astype(int)))
    per = per.join(pd.DataFrame({"ed": E[:, 1]}, index=E[:, 0].astype(int)))
    row = dict(n=e["n"], skipped=e["skipped"], NLL=e["NLL_mean"], BLEU=e["BLEU"], ED=ed["ED"],
               recall=float(O[:, 1].mean()), JSD_onehot=e["JSD"], JSD_emp=ej, best_epoch=done["epoch"],
               last_epoch=done["last_epoch"], stopped=done["stopped"])
    return row, per


def md(df):
    """markdown table without the optional tabulate dependency."""
    cells = [[("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.4f}" if isinstance(v, float) else str(v)))
              for v in r] for r in df.itertuples(index=False)]
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(c) + " |" for c in cells])


def paired(a, b):
    """mean of b - a over common trips, t statistic."""
    ids = a.index.intersection(b.index)
    out = {"n_common": len(ids)}
    for m in ("nll", "bleu", "ed", "recall"):
        d = (b.loc[ids, m] - a.loc[ids, m]).dropna()
        out[f"d_{m}"] = float(d.mean()); out[f"t_{m}"] = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    return out


def main():
    global NET, JTAG, OUTD, MODELS
    ap = argparse.ArgumentParser(); ap.add_argument("--net", default="neatfix5c")
    ap.add_argument("--resdgcn-run", default="resdgcn_lam0.01",
                    help="ResDGCN-RL run name in each split (12-14: resdgcn_lam0.01_full50 = continued to 50 epochs)")
    a_ = ap.parse_args()
    if a_.net != "neatfix5c":
        NET, JTAG, OUTD = a_.net, f"holdout_{a_.net.replace('neat', '')}", f"holdout_{a_.net.replace('neat', '')}"
    if a_.resdgcn_run != "resdgcn_lam0.01":
        MODELS = MODELS[:2] + [(a_.resdgcn_run, "ResDGCN-RL")]
        OUTD += "_" + a_.resdgcn_run.replace("resdgcn_lam0.01_", "")
    rows, prs = [], []
    for s, sdesc in SPLITS:
        per = {}
        for r, rname in MODELS:
            x = load(s, r)
            if x is None:
                rows.append(dict(split=s, split_desc=sdesc, model=rname, status="missing")); continue
            row, per[r] = x
            rows.append(dict(split=s, split_desc=sdesc, model=rname, status="done", **row))
        for (a, an), (b, bn) in (((MODELS[0]), MODELS[1]), (MODELS[1], MODELS[2]), (MODELS[0], MODELS[2])):
            if a in per and b in per:
                prs.append(dict(split=s, comparison=f"{bn} - {an}", **paired(per[a], per[b])))
    S, Pp = pd.DataFrame(rows), pd.DataFrame(prs)
    out = os.path.join(A, "results", OUTD); os.makedirs(out, exist_ok=True)
    S.to_csv(os.path.join(out, "summary.csv"), index=False); Pp.to_csv(os.path.join(out, "summary_paired.csv"), index=False)
    cols = ["split", "model", "n", "NLL", "BLEU", "ED", "recall", "JSD_onehot", "JSD_emp", "best_epoch", "last_epoch",
            "stopped"]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Holdout experiments ({NET}, lambda 0.01, M 2)\n\n")
        fh.write(md(S[[c for c in cols if c in S.columns]]) + "\n\n")
        if len(Pp):
            fh.write("## Paired differences (later model - earlier model, same test trips)\n\n")
            fh.write(md(Pp) + "\n")
    pd.set_option("display.width", 250)
    print(S[[c for c in cols if c in S.columns]].round(4).to_string(index=False))
    if len(Pp):
        print(Pp[["split", "comparison", "n_common", "d_nll", "t_nll", "d_bleu", "t_bleu", "d_ed", "t_ed", "d_recall",
                  "t_recall"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

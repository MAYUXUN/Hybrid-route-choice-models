"""Appendix tables (tab:param_estimates_th / _dh): parameter estimates + performance on the two holdouts, fix5b.

Same layout as Table 5.3 (make_table53_fix5b.py), columns RL, Res-RL, ResDGCN-RL (M = 2, lambda = 0.01; ResDGCN-RL =
the 50-epoch run resdgcn_lam0.01_full50, as in tab:holdout). No RL-LS / NRL (not run on the holdouts).
alpha, beta, gamma with standard errors (user 12-15, after first asking without). $^{*}$ marks p >= 0.01.
Estimates / SEs: results/param_se/fix5b/<tag>_<run>.csv. Performance (test split): eval_test.json, eval_ed_test.json,
Penalty = EI = sum_m ||theta_m||_F of best.pt.
Run from attrl/:  python make_table_holdout_fix5b.py  -> results/holdout_fix5b_full50/table_param_<th|dh>.tex
"""
import json, os
import pandas as pd
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = [("th", "th", "temporal holdout"), ("dh42", "dh", "destination holdout")]
MODELS = [("RL", "rl"),
          (r"\makecell{Res-RL\\$(M=2,\lambda=0.01)$}", "resrl_lam0.01"),
          (r"\makecell{ResDGCN-\\RL $(M=2,\lambda=0.01)$}", "resdgcn_lam0.01_full50")]
PARAMS = [(r"$\beta_{\mathrm{TT}}$", "w_tt"), (r"$\beta_{\mathrm{Spd}}$", "w_spd"), (r"$\beta_{\mathrm{LT}}$", "w_turn"),
          (r"$\beta_{\mathrm{LC}}$", "const")]
STRUCT = [(r"$\alpha$", "alpha"), (r"$\beta$", "beta"), (r"$\gamma$", "gamma")]


def load(tag, run):
    d = os.path.join(HERE, "runs", f"city_neatfix5b_{tag}", run)
    ev = json.load(open(os.path.join(d, "eval_test.json"))); ev = ev[0] if isinstance(ev, list) else ev
    ed = json.load(open(os.path.join(d, "eval_ed_test.json")))
    S = pd.read_csv(os.path.join(HERE, "results", "param_se", "fix5b", f"{tag}_{run}.csv")).set_index("parameter")
    ck = t.load(os.path.join(d, "best.pt"), map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    ei = sum(float(sd[k].norm()) for k in sd if k.startswith("theta_layers."))
    return dict(S=S, NLL_mean=ev["NLL_mean"], EI=ei, ED=ed["ED"], JSD=ev["JSD"], BLEU=ev["BLEU"], n_params=ev["n_params"])


def cell(m, p, with_se=True):
    if p not in m["S"].index:
        return "--"
    r = m["S"].loc[p]
    star = "$^{*}$" if pd.notna(r["p_value"]) and r["p_value"] >= 0.01 else ""
    if not with_se:
        return f"{r['estimate']:.3f}{star}"
    se = f"({r['std_error']:.3f})" if pd.notna(r["std_error"]) else "(--)"
    return rf"\makecell{{{r['estimate']:.3f}{star} \\ {se}}}"


import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--resdgcn-run", default="resdgcn_lam0.01_full50", help="12-15: s3_resdgcn_lam0.01")
ap.add_argument("--outdir", default=os.path.join("results", "holdout_fix5b_full50"))
A_ = ap.parse_args()
MODELS[-1] = (MODELS[-1][0], A_.resdgcn_run)
for tag, short, name in SPLITS:
    M = [load(tag, run) for _, run in MODELS]
    L = [r"\begin{table}[htbp]", r"\centering", r"\setlength{\tabcolsep}{3pt} % 默认6pt，改小一半",
         r"\fontsize{8pt}{10pt}\selectfont",
         rf"\caption{{Parameter estimates (standard errors in parentheses) and model performance comparison across models of {name}.}}",
         "", rf"\label{{tab:param_estimates_{short}}}", r"\begin{tabular}{lccc}", r"\toprule",
         "Parameter \n & " + " \n & ".join(lab for lab, _ in MODELS) + " \n \\\\", r"\midrule"]
    for lab, p in PARAMS:
        L.append(lab + " \n & " + " \n & ".join(cell(m, p) for m in M) + " \n \\\\")
    L.append(r"\midrule")
    for lab, p in STRUCT:
        L.append(lab + " \n & " + " & ".join(cell(m, p) for m in M) + " \\\\")
    L.append(r"\midrule")
    for lab, k, f in [("Average NLL", "NLL_mean", "{:.3f}"), ("Penalty", "EI", "{:.3f}"), ("ED", "ED", "{:.3f}"),
                      ("JSD", "JSD", "{:.3f}"), ("BLEU", "BLEU", "{:.3f}"), ("Number of parameters", "n_params", "{:d}")]:
        vals = ["0" if k == "EI" and m[k] == 0 else f.format(int(m[k]) if k == "n_params" else m[k]) for m in M]
        L.append(f"{lab}\n & " + " & ".join(vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", "", "", r"\vspace{2pt}", r"\begin{minipage}{0.95\linewidth}",
          r"\footnotesize $^{*}$\,p$\geq$0.01.", r"\end{minipage}", r"\end{table}"]
    out = os.path.join(HERE, A_.outdir, f"table_param_{short}.tex")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", out)

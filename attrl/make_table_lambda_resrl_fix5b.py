"""Table tab:param_estimates_rl on fix5b: Res-RL (M=2) systematic parameters (SE) across penalty coefficients lambda.

Same sources and conventions as make_table53_fix5b.py (estimates / SE from results/param_se/fix5b/<run>.csv,
Average NLL = NLL_mean of eval_test.json, Penalty = EI = sum_m ||theta_m||_F of best.pt, beta_LT = left turn,
$^{*}$ for p >= 0.01). Columns: lambda = 0.01 (main), 0.4-2 (user 12-14: 0.01 instead of 0). A missing run gets "TBD".
Run: python make_table_lambda_resrl_fix5b.py [--model resdgcn]
     -> results/fix5b_all/table_lambda_resrl_fix5b.tex  /  table_lambda_resdgcn_fix5b.tex  (user 12-14: same table for ResDGCN-RL)
"""
import argparse, os
from make_table53_fix5b import load, cell, HERE

LAM = ["0.01", "0.4", "0.8", "1.2", "1.6", "2"]
NAME = {"resrl": ("Res", "Res-RL", "tab:param_estimates_rl"),
        "resdgcn": ("ResDGCN", "ResDGCN-RL", "tab:param_estimates_resdgcnrl")}
PARAMS = [(r"$\beta_{\mathrm{TT}}$", "w_tt"), (r"$\beta_{\mathrm{Spd}}$", "w_spd"), (r"$\beta_{\mathrm{LT}}$", "w_turn"),
          (r"$\beta_{\mathrm{LC}}$", "const")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="resrl", choices=list(NAME))
    ap.add_argument("--stem", default="", help="run name stem (default = --model); 12-15: s3_resdgcn")
    a = ap.parse_args()
    stem = a.stem or a.model
    head, cap, label = NAME[a.model]
    LAMS = [(l, f"{stem}_lam{l}") for l in LAM]
    OUT = os.path.join(HERE, "results", "fix5b_all", f"table_lambda_{stem}_fix5b.tex")
    M = [load(run) for _, run in LAMS]
    for (l, run), m in zip(LAMS, M):
        print(f"lambda={l:4s} {run:14s}", "ok" if m else "missing -> TBD")
    npar = {m["n_params"] for m in M if m}
    assert len(npar) == 1, npar
    L = [r"\begin{table}[htbp]", r"\centering", r"\setlength{\tabcolsep}{3pt}", r"\fontsize{7pt}{9pt}\selectfont",
         r"\caption{Systematic component parameter estimates (standard errors in parentheses) and performance "
         r"comparison across " + cap + r" models with different penalty coefficients.}",
         r"\label{" + label + "}", r"\begin{tabular}{lcccccc}", r"\toprule", "Parameter"]
    L += [rf" & \makecell{{{head}\text{{-}}RL\\$(M=2,\lambda={l})$}}" for l, _ in LAMS]
    L[-1] += r" \\"
    L.append(r"\midrule")
    for lab, p in PARAMS:
        L.append(lab)
        L += [f" & {'TBD' if m is None else cell(m, p)}" for m in M]
        L[-1] += r" \\"
    L.append(r" \midrule")
    for lab, k in (("Average NLL", "NLL_mean"), ("Penalty", "EI")):
        L.append(f"{lab}\n & " + " & ".join("TBD" if m is None else f"{m[k]:.3f}" for m in M) + r" \\")
    n = format(npar.pop(), ",").replace(",", "{,}")
    L.append(f" Number of parameters & \\multicolumn{{{len(LAMS)}}}{{c}}{{{n}}} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{2pt}", r"\begin{minipage}{0.95\linewidth}",
          r"\footnotesize  $^{*}$\,p$\geq$0.01.", r"\end{minipage}", r"\end{table}"]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

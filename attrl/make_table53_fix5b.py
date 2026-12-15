"""Table 5.3 (tab:param_estimates) on the final network fix5b, as LaTeX (user's layout of 2026-12-14).

Columns: RL, RL-LS, NRL, Res-RL (M=2, lambda=0.01), ResDGCN-RL (M=2, lambda=0.01)  (user 12-14: both at lambda=0.01 for a fair penalty).
Estimates / standard errors: results/param_se/fix5b/<run>.csv (param_se.py, classical inverse Hessian).
Performance rows (test split): Log-likelihood = LL of eval_test.json; Average NLL = NLL_mean (per trip, user 12-14); Penalty = EI = sum_m ||theta_m||_F of best.pt
(the quantity the lambda * EI penalty acts on; 0 without residual); ED (eval_ed_test.json; replaces ACP, user rule);
JSD, BLEU, number of parameters (eval_test.json).
A model whose files are missing (NRL until nrl_e6 is evaluated) gets "TBD" cells.
$^{*}$ marks p >= 0.01 (the table footnote).
Run: python make_table53_fix5b.py  -> results/fix5b_all/table_5_3_fix5b.tex
"""
import json, os
import pandas as pd
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
NET = "city_neatfix5b"
OUT = os.path.join(HERE, "results", "fix5b_all", "table_5_3_fix5b.tex")
MODELS = [("RL", "rl"), ("RL-LS", "rlls"), ("NRL", "nrl_e6"),
          (r"\makecell{Res-RL\\$(M=2,\lambda=0.01)$}", "resrl_lam0.01"),
          (r"\makecell{ResDGCN-\\RL $(M=2,\lambda=0.01)$}", "resdgcn_lam0.01")]
PARAMS = [(r"$\beta_{\mathrm{TT}}$", "w_tt"), (r"$\beta_{\mathrm{Spd}}$", "w_spd"), (r"$\beta_{\mathrm{LT}}$", "w_turn"),
          (r"$\beta_{\mathrm{LC}}$", "const"), (r"$\beta_{\mathrm{LS}}$", "LS"),
          (r"$\gamma_{\mathrm{TT}}$", "q_tt"), (r"$\gamma_{\mathrm{Spd}}$", "q_spd"), (r"$\gamma_{\mathrm{OL}}$", "q_outdeg")]
# a model still missing: its own parameters are "TBD", parameters it does not have "--", known values filled in
OWN = {"nrl_e6": {"w_tt", "w_spd", "w_turn", "const", "q_tt", "q_spd", "q_outdeg"}}
KNOWN = {"nrl_e6": {"EI": 0, "n_params": 7}}
STRUCT = [(r"$\alpha$", "alpha"), (r"$\beta$", "beta"), (r"$\gamma$", "gamma")]


def load(run):
    d = os.path.join(HERE, "runs", NET, run)
    se = os.path.join(HERE, "results", "param_se", "fix5b", f"{run}.csv")
    need = [os.path.join(d, "eval_test.json"), os.path.join(d, "eval_ed_test.json"), se]
    if not all(os.path.exists(p) for p in need):
        return None
    ev = json.load(open(need[0])); ev = ev[0] if isinstance(ev, list) else ev
    ed = json.load(open(need[1]))
    S = pd.read_csv(se).set_index("parameter")
    ck = t.load(os.path.join(d, "best.pt"), map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    ei = sum(float(sd[k].norm()) for k in sd if k.startswith("theta_layers."))
    return dict(S=S, LL=ev["LL"], NLL_mean=ev["NLL_mean"], ACP=ev["ACP"], EI=ei, ED=ed["ED"], JSD=ev["JSD"], BLEU=ev["BLEU"], n_params=ev["n_params"])


def cell(m, p, run=None):
    if m is None:
        return "TBD" if p in OWN.get(run, ()) else "--"
    if p not in m["S"].index:
        return "--"
    r = m["S"].loc[p]
    star = "$^{*}$" if pd.notna(r["p_value"]) and r["p_value"] >= 0.01 else ""
    se = f"({r['std_error']:.3f})" if pd.notna(r["std_error"]) else "(--)"
    return rf"\makecell{{{r['estimate']:.3f}{star} \\ {se}}}"


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--resdgcn-run", default="resdgcn_lam0.01", help="12-15: s3_resdgcn_lam0.01 (alpha+beta+gamma = 3)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    OUT = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    MODELS[-1] = (MODELS[-1][0], a.resdgcn_run)
    M = [load(run) for _, run in MODELS]
    for (lab, run), m in zip(MODELS, M):
        print(f"{run:18s}", "ok" if m else "missing -> TBD")
    L = [r"\begin{table}[htbp]", r"\centering", r"\setlength{\tabcolsep}{3pt} % 默认6pt，改小一半",
         r"\fontsize{8pt}{10pt}\selectfont",
         r"\caption{Parameter estimates (standard errors in parentheses) and model performance comparison across models. }",
         "", r"\label{tab:param_estimates}", r"\begin{tabular}{lccccc}", r"\toprule",
         "Parameter \n & " + " \n & ".join(lab for lab, _ in MODELS) + " \n \\\\", r"\midrule"]
    rows = [(lab, p) for lab, p in PARAMS if any(m is not None and p in m["S"].index for m in M) or p.startswith("q_")]
    for lab, p in rows:
        L.append(lab + " \n & " + " \n & ".join(cell(m, p, run) for m, (_, run) in zip(M, MODELS)) + " \n \\\\")
    L.append(r"\midrule")
    for lab, p in STRUCT:
        L.append(lab + " \n & " + " & ".join(cell(m, p, run) for m, (_, run) in zip(M, MODELS)) + " \\\\")
    L.append(r"\midrule")
    fmt = [("Average NLL", "NLL_mean", "{:.3f}"),   # user 12-14: average NLL instead of the log-likelihood sum
           ("Penalty", "EI", "{:.3f}"), ("ED", "ED", "{:.3f}"),   # no ACP row (user table 12-14)
           ("JSD", "JSD", "{:.3f}"), ("BLEU", "BLEU", "{:.3f}"), ("Number of parameters", "n_params", "{:d}")]
    for lab, k, f in fmt:
        vals = []
        for m, (_, run) in zip(M, MODELS):
            if m is None:
                kv = KNOWN.get(run, {}).get(k)
                vals.append("TBD" if kv is None else str(kv))
            elif k == "EI" and m[k] == 0:
                vals.append("0")
            else:
                vals.append(f"{100 * m[k]:.2f}\\%" if f == "pct" else          # ACP as xx.xx% (user 12-14)
                            f.format(int(m[k]) if k == "n_params" else m[k]))
        L.append(f"{lab}\n & " + " & ".join(vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", "", "", r"\vspace{2pt}", r"\begin{minipage}{0.95\linewidth}",
          r"\footnotesize $^{*}$\,p$\geq$0.01.", r"\end{minipage}", r"\end{table}"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

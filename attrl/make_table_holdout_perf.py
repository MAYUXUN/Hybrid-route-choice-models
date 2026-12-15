"""tab:holdout: performance of RL, Res-RL, ResDGCN-RL on the temporal (TH) and destination (DH) holdouts, from a
holdout_summary.py summary.csv (Average NLL, ED, JSD = JSD_onehot as in Table 5.3, BLEU; best per holdout in bold).
Run from attrl/:  python make_table_holdout_perf.py --summary results/holdout_fix5b_full50/summary.csv --out results/holdout_fix5b_table.tex
"""
import argparse, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--summary", default=os.path.join("results", "holdout_fix5b_full50", "summary.csv"))
ap.add_argument("--out", default=os.path.join("results", "holdout_fix5b_table.tex"))
a = ap.parse_args()
df = pd.read_csv(os.path.join(HERE, a.summary)); df = df[df.status == "done"]
M = [("RL", "RL"), ("Res-RL", r"Res-RL $(M=2,\lambda=0.01)$"), ("ResDGCN-RL", r"ResDGCN-RL $(M=2,\lambda=0.01)$")]
C = [("NLL", "Average NLL", min), ("ED", "ED", min), ("JSD_onehot", "JSD", min), ("BLEU", "BLEU", max)]
L = [r"\begin{table}[htbp]", r"\centering", r"\fontsize{8pt}{10pt}\selectfont",
     r"\caption{Model performance of temporal holdout (TH) and destination holdout (DH).}", r"\label{tab:holdout}",
     r"\begin{tabular}{llcccc}", r"\toprule", "Holdout & Model & " + " & ".join(c[1] for c in C) + r" \\", r"\midrule"]
for k, (s, t) in enumerate([("th", "TH"), ("dh42", "DH")]):
    d = df[df.split == s].set_index("model")
    best = {c: f(round(d.loc[m, c], 3) for m, _ in M) for c, _, f in C}
    for i, (m, lab) in enumerate(M):
        cells = []
        for c, _, _ in C:
            v = round(d.loc[m, c], 3); txt = f"{v:.3f}"
            cells.append(r"\textbf{" + txt + "}" if v == best[c] else txt)
        L.append((t if i == 0 else "") + f" & {lab} & " + " & ".join(cells) + r" \\")
    if k == 0:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
out = os.path.join(HERE, a.out)
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote", out)

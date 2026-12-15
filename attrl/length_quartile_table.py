"""Average NLL by trip-length quartile (test split, fix5b): RL, Res-RL (M=2, lambda=0.01), ResDGCN-RL (M=2, lambda=0.01).

Trip length = observed path length (runs/<run>/overlap_test.npy column 6, metres); per-trip NLL = pertraj_test.npy column 1.
Reduction = relative drop of the average NLL of ResDGCN-RL vs Res-RL; z = paired test on d_n = NLL_ResRL - NLL_ResDGCN.
Run: python length_quartile_table.py  -> results/fix5b_all/table_length_quartiles.tex
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "runs", "city_neatfix5b")
OUT = os.path.join(HERE, "results", "fix5b_all", "table_length_quartiles.tex")
RUNS = [("RL", "rl"), ("Res-RL", "resrl_lam0.01"), ("ResDGCN-RL", "resdgcn_lam0.01")]


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--resdgcn-run", default="resdgcn_lam0.01", help="12-15: s3_resdgcn_lam0.01")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    OUT = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    RUNS[2] = ("ResDGCN-RL", a.resdgcn_run)
    P = {r: np.load(os.path.join(B, r, "pertraj_test.npy")) for _, r in RUNS}
    ids = P["rl"][:, 0]
    assert all((P[r][:, 0] == ids).all() for _, r in RUNS)
    N = {r: P[r][:, 1] for _, r in RUNS}
    km = np.load(os.path.join(B, "rl", "overlap_test.npy"))[:, 6] / 1000
    q = np.percentile(km, [25, 50, 75])
    edges = [0, *q, np.inf]
    names = ["Q1", "Q2", "Q3", "Q4"]
    L = [r"\begin{table}[htbp]", r"\centering", r"\fontsize{8pt}{10pt}\selectfont",
         r"\caption{Average NLL on the test set by quartile of trip length.}", r"\label{tab:nll_length}",
         r"\begin{tabular}{lcccc}", r"\toprule",
         r"Quartile & Trip length (km) & RL & \makecell{Res-RL\\$(M=2,\lambda=0.01)$} & \makecell{ResDGCN-RL\\$(M=2,\lambda=0.01)$} \\",
         r"\midrule"]
    for i, nm in enumerate(names):
        m = (km >= edges[i]) & (km < edges[i + 1])
        rng = (f"$<{edges[1]:.1f}$" if i == 0 else f"$\\geq{edges[3]:.1f}$" if i == 3
               else f"{edges[i]:.1f}--{edges[i + 1]:.1f}")
        v = [N[r][m].mean() for _, r in RUNS]
        red = 100 * (v[1] - v[2]) / v[1]
        d = N["resrl_lam0.01"][m] - N[a.resdgcn_run][m]
        z = d.mean() / (d.std(ddof=1) / np.sqrt(m.sum()))
        print(f"{nm} {rng:14s} n={m.sum()}  RL {v[0]:.3f}  Res-RL {v[1]:.3f}  ResDGCN {v[2]:.3f}  red {red:.2f}%  z {z:.1f}")
        L.append(f"{nm} & {rng} & {v[0]:.3f} & {v[1]:.3f} & {v[2]:.3f} \\\\")
    v = [N[r].mean() for _, r in RUNS]
    L += [r"\midrule",
          f"All & -- & {v[0]:.3f} & {v[1]:.3f} & {v[2]:.3f} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

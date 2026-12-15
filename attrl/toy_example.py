"""Toy example of Section 4 (Mechanism demonstration): Tables 3 and 4 of the paper.

Rewritten 2026-12-15 from the paper's description (the original script was lost). The published Table 3 could not
be reproduced digit by digit: its Res-RL log-likelihood (-229.416) is below the best value Res-RL can reach on these
data (-229.285, reached here), so the published run had stopped before convergence and its numbers depend on details
of the lost implementation. RL (-248.491) matches exactly.

Network (Fig. 7, Table 1): links 0-1 (t=0), 1-2 (1), 2-3 (2), 2-4 (1), 4-3 (1), 3-5 (1), 4-5 (2), 1-5 (4), 5-6 (0);
origin link 0-1, destination link 5-6. Paths: P1 0-1-2-3-5-6, P2 0-1-2-4-3-5-6, P3 0-1-2-4-5-6, P4 0-1-5-6.
Data (Table 2): before removal of link 4-5: 19 / 14 / 19 / 48 trips; after: 25 / 24 / - / 51.
Models: RL, Res-RL (M=1, lambda=0), ResDGCN-RL (M=1, lambda=0); v(i->j | k->i) = beta_t t_ij on feasible
transitions (adjacency), beta_t init -1, theta init 0, alpha = beta = gamma = 1 at the start; full-batch SGD,
learning rate 0.1 on the mean negative log-likelihood (200 trips).
Likelihood (link-based RL, as attrl/rcm.py): z = (I - M)^{-1} e_d, M = exp(u) (.) adj,
log P(path) = sum u[k,a] - log z[o]. Residual layer: h <- h + [log 2 - softplus(S h theta)] (.) adj with S = I (Res-RL)
or S = alpha Z_F + beta Z_Sin + gamma Z_Sout (ResDGCN-RL; Z from the adjacency of each period, as in rcm.fixed_graphs).
Removal of link 4-5 = its row and column of adj set to zero.

--abg-sum3 (default on, user 2026-12-15): alpha, beta, gamma = 3 softmax(l_a, l_b, 0), i.e. nonnegative with
alpha + beta + gamma = 3 (logits start at 0 = 1, 1, 1).  --free-abg: alpha, beta, gamma unconstrained (old model).

Run from attrl/:  python toy_example.py --iters 10000 --outdir results/toy_example
"""
import argparse, json, math, os
import torch as t

t.set_default_dtype(t.float64)
LINKS = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 3), (3, 5), (4, 5), (1, 5), (5, 6)]
TT = [0, 1, 2, 1, 1, 1, 2, 4, 0]
L = len(LINKS)
ID = {l: i for i, l in enumerate(LINKS)}
NODE_PATHS = [[0, 1, 2, 3, 5, 6], [0, 1, 2, 4, 3, 5, 6], [0, 1, 2, 4, 5, 6], [0, 1, 5, 6]]
PATHS = [[ID[(p[i], p[i + 1])] for i in range(len(p) - 1)] for p in NODE_PATHS]
N_BEFORE, N_AFTER = [19, 14, 19, 48], [25, 24, 0, 51]
O, D, REMOVED = ID[(0, 1)], ID[(5, 6)], ID[(4, 5)]
AVAILABLE_AFTER = [REMOVED not in p for p in PATHS]


def adjacency(removed=None):
    A = t.zeros(L, L)
    for k, (_, hk) in enumerate(LINKS):
        for a, (ta, _) in enumerate(LINKS):
            if hk == ta:
                A[k, a] = 1.0
    if removed is not None:
        A[removed, :] = 0.0; A[:, removed] = 0.0
    return A


def sym_norm(X):
    X = X + t.eye(L)
    d = X.sum(1).clamp_min(1e-12).pow(-0.5)
    return d[:, None] * X * d[None, :]


def graphs(A):
    """Z_F, Z_Sin, Z_Sout as rcm.fixed_graphs: sym-normalised (A+A^T>0), A A^T, A^T A (each + I)."""
    Asym = ((A + A.T) > 0).double()
    return sym_norm(Asym), sym_norm(A @ A.T), sym_norm(A.T @ A)


class Toy(t.nn.Module):
    def __init__(self, kind, sum3=True):
        super().__init__()
        self.kind, self.sum3 = kind, sum3
        self.bt = t.nn.Parameter(t.tensor(-1.0))
        self.A = {"before": adjacency(), "after": adjacency(REMOVED)}
        self.Z = {p: graphs(self.A[p]) for p in self.A}
        if kind != "rl":
            self.theta = t.nn.Parameter(t.zeros(L, L))
        if kind == "resdgcn":
            if sum3:
                self.logit = t.nn.Parameter(t.zeros(2))
            else:
                self.abg_raw = t.nn.Parameter(t.ones(3))

    def abg(self):
        if self.sum3:
            return 3.0 * t.softmax(t.cat([self.logit, self.logit.new_zeros(1)]), 0)
        return self.abg_raw

    def utility(self, period):
        A = self.A[period]
        h = self.bt * t.tensor(TT, dtype=t.float64)[None, :] * A          # v[k,a] = beta_t t_a on feasible (k,a)
        if self.kind == "resrl":
            h = h + (math.log(2) - t.nn.functional.softplus(h @ self.theta)) * A
        elif self.kind == "resdgcn":
            a, b, g = self.abg()
            ZF, ZSi, ZSo = self.Z[period]
            h = h + (math.log(2) - t.nn.functional.softplus((a * ZF + b * ZSi + g * ZSo) @ h @ self.theta)) * A
        return h

    def path_prob(self, period):
        A = self.A[period]
        u = self.utility(period)
        e = t.zeros(L, 1); e[D] = 1.0
        z = t.linalg.solve(t.eye(L) - t.exp(u) * A, e)[:, 0]
        ok = AVAILABLE_AFTER if period == "after" else [True] * len(PATHS)
        lp = [sum(u[p[i], p[i + 1]] for i in range(len(p) - 1)) - t.log(z[O]) if o else t.tensor(-math.inf)
              for p, o in zip(PATHS, ok)]
        return t.stack(lp)

    def loglik(self):
        ll = 0.0
        for period, n in (("before", N_BEFORE), ("after", N_AFTER)):
            lp = self.path_prob(period)
            ll = ll + sum(c * lp[i] for i, c in enumerate(n) if c)
        return ll


def fit(kind, iters=1000, lr=0.1, sum3=True):
    m = Toy(kind, sum3=sum3)
    opt = t.optim.SGD(m.parameters(), lr=lr)
    n = sum(N_BEFORE) + sum(N_AFTER)
    for _ in range(iters):
        opt.zero_grad()
        (-m.loglik() / n).backward()
        opt.step()
    with t.no_grad():
        out = dict(kind=kind, beta_t=float(m.bt), LL=float(m.loglik()),
                   P_before=m.path_prob("before").exp().tolist(), P_after=m.path_prob("after").exp().tolist())
    if kind == "resdgcn":
        out["abg"] = [float(v) for v in m.abg()]
    return out


def show(r):
    s = f"{r['kind']:8s} beta_t={r['beta_t']:.3f} LL={r['LL']:.3f}"
    if "abg" in r:
        s += " abg=" + ",".join(f"{v:.3f}" for v in r["abg"]) + f" (sum {sum(r['abg']):.3f})"
    s += " | P before " + " ".join(f"{100 * p:.2f}" for p in r["P_before"])
    s += " | after " + " ".join(f"{100 * p:.2f}" if o else "-" for p, o in zip(r["P_after"], AVAILABLE_AFTER))
    return s


def tables(res, outdir):
    """Tables 3 and 4 in the layout of the paper (Table 4 lists Paths 1, 2 and 4)."""
    rl, rr, rd = res
    m3 = lambda x: f"${x:.3f}$"
    L3 = [r"\begin{table}[htbp]", r"\centering", r"\caption{Estimation result for illustrative example.}",
          r"\label{tab:toy_est}", r"\begin{tabular}{lccc}", r"\toprule",
          r"Parameter & RL & Res-RL & ResDGCN-RL \\", r"\midrule",
          rf"$\beta_t$ & {m3(rl['beta_t'])} & {m3(rr['beta_t'])} & {m3(rd['beta_t'])} \\"]
    for sym, v in zip((r"\alpha", r"\beta", r"\gamma"), rd["abg"]):
        L3.append(rf"${sym}$ & -- & -- & {m3(v)} \\")
    L3 += [r"\midrule", rf"log-likelihood & {m3(rl['LL'])} & {m3(rr['LL'])} & {m3(rd['LL'])} \\",
           r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    obs_b = [n / sum(N_BEFORE) for n in N_BEFORE]; obs_a = [n / sum(N_AFTER) for n in N_AFTER]
    pc = lambda x: f"{100 * x:.2f}\\%"
    after = lambda b, a: rf"\makecell{{{pc(a)} \\ ({'+' if a >= b else ''}{100 * (a - b) / b:.2f}\%)}}"
    L4 = [r"\begin{table}[htbp]", r"\centering", r"\fontsize{8pt}{10pt}\selectfont",
          r"\caption{Choice probabilities before and after removing link $4 \rightarrow 5$, where the values in "
          r"parentheses indicate the relative increase. Notice that the change rates of Paths 1 and 4 in Res-RL are "
          r"identical. This is due to the missing cross-effect capability. On the other hand, ResDGCN-RL accurately "
          r"predicts all cases.}", r"\label{tab:toy_prob}", r"\begin{tabular}{ccccccccc}", r"\toprule",
          r"\multirow{3}{*}{Paths} & \multicolumn{2}{c}{\multirow{2}{*}{Observed choice probability}} & "
          r"\multicolumn{6}{c}{Predicted choice probability} \\", r"\cmidrule(lr){4-9}",
          r" & & & \multicolumn{2}{c}{RL} & \multicolumn{2}{c}{Res-RL} & \multicolumn{2}{c}{ResDGCN-RL} \\",
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
          r" & Before & After & Before & After & Before & After & Before & After \\", r"\midrule"]
    for i in range(len(PATHS)):
        if not AVAILABLE_AFTER[i]:
            continue
        cols = [(obs_b[i], obs_a[i])] + [(r["P_before"][i], r["P_after"][i]) for r in (rl, rr, rd)]
        L4.append(f"Path {i + 1} & " + " & ".join(f"{pc(b)} & {after(b, a)}" for b, a in cols) + r" \\")
    L4 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    os.makedirs(outdir, exist_ok=True)
    for name, lines in (("table_toy_estimates.tex", L3), ("table_toy_probabilities.tex", L4)):
        open(os.path.join(outdir, name), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("wrote", os.path.join(outdir, name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--free-abg", action="store_true", help="alpha, beta, gamma unconstrained (model before 12-15)")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--from-json", action="store_true", help="only rewrite the tables from <outdir>/toy_results.json")
    a = ap.parse_args()
    sat = sum(n * math.log(n / sum(N_BEFORE)) for n in N_BEFORE if n) + \
        sum(n * math.log(n / sum(N_AFTER)) for n in N_AFTER if n)
    print(f"saturated LL (observed shares) = {sat:.3f}")
    if a.from_json:
        res = json.load(open(os.path.join(a.outdir, "toy_results.json")))["results"]
    else:
        res = [fit("rl", a.iters, a.lr), fit("resrl", a.iters, a.lr), fit("resdgcn", a.iters, a.lr, sum3=not a.free_abg)]
    for r in res:
        print(show(r))
    if a.outdir:
        os.makedirs(a.outdir, exist_ok=True)
        if not a.from_json:
            json.dump(dict(args=vars(a), saturated_LL=sat, results=res), open(os.path.join(a.outdir, "toy_results.json"), "w"),
                  indent=1)
        tables(res, a.outdir)

"""Constrained (alpha + beta + gamma = 3, runs s3_*) vs unconstrained ResDGCN-RL, every pair that exists (user 12-15).
In this repository the constrained runs are named resdgcn* and the unconstrained runs (not included) free_resdgcn*.

Pairs: main lambda = 0.01; holdouts th / dh42 (unconstrained = the 50-epoch _full50 runs); lambda 0.4-2; lambda = 0,
M = 1-5 (s3_ = exact rescaling of the unconstrained run, rescale_abg_sum3.py: NLL must be identical).
Per run: test Average NLL, ED (if evaluated), best epoch / last epoch, alpha, beta, gamma, EI = sum_m ||theta_m||_F.
Run from attrl/:  python compare_s3.py  -> results/s3_compare/compare.md + compare.csv (pairs not finished: "-")
"""
import json, os
import pandas as pd, torch as t
import rcm

HERE = os.path.dirname(os.path.abspath(__file__))
P = "city_neatfix5b"
PAIRS = [("Main (M=2, λ=0.01)", f"{P}/free_resdgcn_lam0.01", f"{P}/resdgcn_lam0.01"),
         ("Holdout TH (λ=0.01)", f"{P}_th/free_resdgcn_lam0.01_full50", f"{P}_th/resdgcn_lam0.01"),
         ("Holdout DH (λ=0.01)", f"{P}_dh42/free_resdgcn_lam0.01_full50", f"{P}_dh42/resdgcn_lam0.01")]
PAIRS += [(f"λ={l}", f"{P}/free_resdgcn_lam{l}", f"{P}/resdgcn_lam{l}") for l in ("0.4", "0.8", "1.2", "1.6", "2")]
PAIRS += [(f"λ=0, M={m} (rescaled)", f"{P}/free_resdgcn" + ("" if m == 2 else f"_m{m}"), f"{P}/resdgcn" + ("" if m == 2 else f"_m{m}"))
          for m in (1, 2, 3, 4, 5)]


def info(run):
    d = os.path.join(HERE, "runs", run)
    if not os.path.exists(os.path.join(d, "eval_test.json")):
        return None
    ev = json.load(open(os.path.join(d, "eval_test.json"))); ev = ev[0] if isinstance(ev, list) else ev
    ed = os.path.join(d, "eval_ed_test.json")
    ck = t.load(os.path.join(d, "best.pt"), map_location="cpu", weights_only=False)
    sd = ck["model"]
    dn = json.load(open(os.path.join(d, "DONE"))) if os.path.exists(os.path.join(d, "DONE")) else {}
    a, b, g = rcm.abg_from_state(sd)
    return dict(nll=ev["NLL_mean"], ed=json.load(open(ed))["ED"] if os.path.exists(ed) else None,
                best=ck["epoch"], last=dn.get("last_epoch"), a=a, b=b, g=g,
                ei=sum(float(sd[k].norm()) for k in sd if k.startswith("theta_layers.")))


f3 = lambda v: "-" if v is None else f"{v:.3f}"
f4 = lambda v: "-" if v is None else f"{v:.4f}"
rows, md = [], ["| Setting | NLL free | NLL sum=3 | Δ NLL | ED free | ED sum=3 | α,β,γ free | α,β,γ sum=3 | EI free | EI sum=3 | best/last epoch free | best/last epoch sum=3 |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for lab, u, c in PAIRS:
    U, C = info(u), info(c)
    dn = None if U is None or C is None else C["nll"] - U["nll"]
    abg = lambda X: "-" if X is None else f"{X['a']:.3f}, {X['b']:.3f}, {X['g']:.3f}"
    ep = lambda X: "-" if X is None else f"{X['best']}/{X['last']}"
    md.append(f"| {lab} | {f4(U and U['nll'])} | {f4(C and C['nll'])} | {'-' if dn is None else f'{dn:+.4f}'} | "
              f"{f3(U and U['ed'])} | {f3(C and C['ed'])} | {abg(U)} | {abg(C)} | {f3(U and U['ei'])} | {f3(C and C['ei'])} | "
              f"{ep(U)} | {ep(C)} |")
    rows.append(dict(setting=lab, run_free=u, run_sum3=c, **{f"{k}_free": (U or {}).get(k) for k in ("nll", "ed", "a", "b", "g", "ei", "best", "last")},
                     **{f"{k}_sum3": (C or {}).get(k) for k in ("nll", "ed", "a", "b", "g", "ei", "best", "last")}))
out = os.path.join(HERE, "results", "s3_compare"); os.makedirs(out, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(out, "compare.csv"), index=False)
open(os.path.join(out, "compare.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))

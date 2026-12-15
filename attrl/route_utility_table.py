"""Table tab:traj2 on fix5b: systematic and total utility of two routes of one OD (after ref_pd100/analyze_path_utility.py).

Routes (same as plot_od_flow.py): the route predicted by RL (highest choice probability) and the most frequent observed
trajectory from link s to link d. Utility of a route = sum over its transitions k -> a of
  systematic  v[k,a] = model.base_utility  (w_tt TT + w_spd SPD + w_turn turn + const - 20 ut, model's own weights)
  total       u[k,a] = model.utility       (systematic + residual, clamped at 0 as in training; = v for RL)
at the date x hour used for the flow figures (default: same rule as plot_od_flow.py).
Run: python route_utility_table.py --s 12161 --d 8817  -> results/fix5b_all/table_route_utility_s<s>_d<d>.tex
"""
import argparse, os
from collections import Counter
import numpy as np, torch as t
import rcm
from plot_od_flow import HERE, load_model, value, most_probable, stretches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_city_neatfix5b")
    ap.add_argument("--rl", default="city_neatfix5b/rl")
    ap.add_argument("--res", default="city_neatfix5b/resrl_lam0.01")
    ap.add_argument("--resdgcn", default="city_neatfix5b/resdgcn_lam0.01")
    ap.add_argument("--s", type=int, required=True); ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--date", default=""); ap.add_argument("--hour", type=int, default=18)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--suffix", default="", help="appended to the output name")
    a = ap.parse_args()
    t.set_num_threads(a.threads)
    data = rcm.Data(os.path.join(HERE, a.data))
    nd = len(data.dates) // 2
    if a.date:
        di = data.dates.index(a.date)
    else:
        te = (data.split == 2) & (data.hour == a.hour)
        di = int(np.bincount(data.date_idx[te] % nd, minlength=nd).argmax())
    print(f"features at {data.dates[di]} {a.hour}:00")
    runs = {"rl": a.rl, "resrl": a.res, "resdgcn": a.resdgcn}
    models = {k: load_model(r, data) for k, r in runs.items()}
    s, d = a.s, a.d
    tstart = np.searchsorted(data.k, np.arange(data.L + 1))
    Mv, X = value(models["rl"], data, di, a.hour, [d])
    rl_route = most_probable(Mv, data, s, d)
    top = list(Counter(tuple(x) for x in stretches(data, s, d)).most_common(1)[0][0])
    routes = [("Route predicted by RL", rl_route), ("Most frequent trajectory", top)]
    keys = data.k * data.L + data.a
    U = {}
    with t.no_grad():
        for k, m in models.items():
            U[k] = (m.base_utility(di, a.hour).double().numpy(), m.utility(di, a.hour).double().numpy())
    def setting(run):
        ck = t.load(os.path.join(HERE, "runs", run, "best.pt"), map_location="cpu", weights_only=False)
        return f"$(M={ck['args']['res_m']},\\lambda={ck['args']['lambda_ei']:g})$"
    L = [r"\begin{table}[htbp]", r"\centering", r"\fontsize{8pt}{10pt}\selectfont",
         r"\caption{Systematic and total utility for two routes.}", r"\label{tab:traj2}",
         r"\begin{tabular}{llccc}", r"\toprule",
         rf"Route & Component & RL & \makecell{{Res-RL \\ {setting(a.res)}}}  & \makecell{{ResDGCN-RL \\ {setting(a.resdgcn)}}} \\",
         r"\midrule"]
    for i, (name, r) in enumerate(routes):
        tau = np.searchsorted(keys, np.array(r[:-1]) * data.L + np.array(r[1:]))
        assert (keys[tau] == np.array(r[:-1]) * data.L + np.array(r[1:])).all()
        sysu = [U[k][0][tau].sum() for k in runs]; totu = [U[k][1][tau].sum() for k in runs]
        print(f"{name} ({len(r)} links): systematic {np.round(sysu, 3)} | total {np.round(totu, 3)}")
        L.append(rf"\multirow{{2}}{{*}}{{{name}}}  & Systematic utility & " + " & ".join(f"{x:.3f}" for x in sysu) + r" \\")
        L.append(r"                      & Total instantaneous utility & " + " & ".join(f"{x:.3f}" for x in totu) + r" \\")
        L.append(r"\midrule" if i == 0 else r"\bottomrule")
    L += [r"\end{tabular}", r"\end{table}"]
    out = os.path.join(HERE, "results", "fix5b_all", f"table_route_utility_s{s}_d{d}{a.suffix}.tex")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()

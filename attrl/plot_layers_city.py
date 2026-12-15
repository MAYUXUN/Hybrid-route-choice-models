"""Layer sensitivity on data_city: test NLL and ED (edit distance; ACP replaced by ED 2026-12-08) against the
number of residual layers M,
ResDGCN-RL vs Res-RL. Reads whatever runs have finished (runs/<prefix>/<model>[_<variant>][_m<M>]/eval_test.json +
eval_ed_test.json; M = 2 is the run without _m), so rerun it as more runs finish. The legend shows the lambda that
the runs were trained with (read from their best.pt; all runs of one curve must share it).

Run:  python plot_layers_city.py --prefix city_neatfix5b --variant lam0.01 --out results/layers_fix5b.jpg  (jpg: 400 dpi)
      fix5b: the M = 1, 3, 4, 5 runs are trained with lambda = 0.01 (user 12-10), M = 2 = the main lam0.01 runs
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("resdgcn", "ResDGCN-RL", "#2a78d6", "o"), ("resrl", "Res-RL", "#eb6834", "s")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


PRE = "city"


VARIANT = ""
NEED_ED = True


def load(model):
    rows, lams = [], set()
    name = f"{model}_{VARIANT}" if VARIANT else model
    for m in range(1, 6):
        d = os.path.join(HERE, "runs", PRE, name if m == 2 else f"{name}_m{m}")
        p, pe = os.path.join(d, "eval_test.json"), os.path.join(d, "eval_ed_test.json")
        if os.path.exists(p) and (os.path.exists(pe) or not NEED_ED):     # 12-15: lambda=0 layer runs have NLL only
            r = json.load(open(p)); ed = json.load(open(pe))["ED"] if os.path.exists(pe) else float("nan")
            rows.append((m, -r["LL"], r["NLL_mean"], ed, r["n_params"]))
            import torch
            ck = torch.load(os.path.join(d, "best.pt"), map_location="cpu", weights_only=False)
            lams.add(float(ck["args"].get("lambda_ei", 0.0) or 0.0))
    assert len(lams) <= 1, f"{model}: runs trained with different lambda {lams}"
    return rows, (lams.pop() if lams else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/layers_vs_M.png")
    ap.add_argument("--prefix", default="city", help="runs/<prefix>/... (city_neatfix4c for the final network)")
    ap.add_argument("--variant", default="", help="run-name suffix, e.g. lam0.01 -> <model>_lam0.01[_m<M>]")
    ap.add_argument("--with-ed", action="store_true", help="also the ED panel (default: NLL only, user 12-10)")
    ap.add_argument("--per-trip", action="store_true", help="y = average NLL per trip (as Table 5.3) instead of the sum")
    ap.add_argument("--dgcn-base", default="resdgcn", help="ResDGCN-RL run base name, e.g. s3_resdgcn (the alpha + beta + gamma = 3 rescaled lambda = 0 runs)")
    a = ap.parse_args()
    global PRE, VARIANT, NEED_ED
    PRE, VARIANT, NEED_ED = a.prefix, a.variant, a.with_ed
    global MODELS
    MODELS = [(a.dgcn_base,) + MODELS[0][1:]] + MODELS[1:]
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12})
    if a.with_ed:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
        fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.15, wspace=0.32)
    else:
        fig, ax0 = plt.subplots(figsize=(6.0, 4.2)); axs = [ax0]
        fig.subplots_adjust(left=0.17, right=0.97, top=0.86, bottom=0.15)
    for model, label, color, mk in MODELS:
        rows, lam = load(model)
        print(f"{label}: " + ", ".join(f"M={m} NLL {nll:,.0f} ({mean:.4f}/trip) ED {ed:.4f} params {k:,}"
                                       for m, nll, mean, ed, k in rows))
        if not rows:
            continue
        M = [r[0] for r in rows]
        for ax, col in zip(axs, (2 if a.per_trip else 1, 3)):
            ax.plot(M, [r[col] for r in rows], color=color, lw=2, marker=mk, ms=8, mec="white", mew=1.5,
                    label=f"{label} ($\\lambda$={lam:g})", zorder=3)
    for ax, ylab in zip(axs, ("Average NLL" if a.per_trip else "NLL", "ED")):
        ax.set_xlabel("Number of layers (M)", color=INK)
        ax.set_ylabel(ylab, color=INK)
        ax.set_xticks(range(1, 6)); ax.set_xlim(0.7, 5.3)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, length=3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#b8b7b1")
    axs[0].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f") if a.per_trip else
                                     matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if a.with_ed:
        axs[1].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=12, labelcolor=INK2, bbox_to_anchor=(0.5, 1.0))
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    jpg = out.lower().endswith((".jpg", ".jpeg"))
    fig.savefig(out, dpi=400 if jpg else 300, facecolor="white", **({"pil_kwargs": {"quality": 95}} if jpg else {}))
    print("saved", out)


if __name__ == "__main__":
    main()

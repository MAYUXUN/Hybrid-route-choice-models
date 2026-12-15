"""Distribution of the nonzero elements of the normalized first-order and second-order proximity matrices of
ResDGCN-RL (rcm.fixed_graphs: ZF = sym_norm(A + A^T > 0), ZSin = sym_norm(A A^T), ZSout = sym_norm(A^T A), A = link
adjacency of the dataset's transitions k -> a; sym_norm = D^-1/2 (X + I) D^-1/2), as Figure 9 of the user's paper.

Run from attrl/:  python plot_proximity_hist.py --data data_city_neatfix5b --out results/maps/proximity_hist_fix5b.jpg
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rcm

HERE = os.path.dirname(os.path.abspath(__file__))


class Net:
    def __init__(self, ddir):
        z = np.load(os.path.join(ddir, "net.npz"))
        self.L, self.k, self.a = int(z["L"]), z["k"].astype(np.int64), z["a"].astype(np.int64)
        self.nT = len(self.k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--dpi", type=int, default=400)
    a = ap.parse_args()
    net = Net(os.path.join(HERE, a.data))
    ZF, ZSi, ZSo, _ = rcm.fixed_graphs(net)
    panels = [("First-order", ZF, "#4472c4"), ("Second-order In-degree", ZSi, "#3a9a3a"),
              ("Second-order Out-degree", ZSo, "#f0a830")]
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.6))
    stats = {}
    for ax, (title, Z, col) in zip(axes, panels):
        v = Z.data[Z.data != 0]
        ax.hist(v, bins=a.bins, color=col, edgecolor="white", linewidth=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Value")
        ax.tick_params(labelsize=8)
        stats[title] = dict(nonzeros=int(len(v)), min=float(v.min()), median=float(np.median(v)), mean=float(v.mean()),
                            max=float(v.max()))
    axes[0].set_ylabel("Frequency")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, pil_kwargs={"quality": 95} if a.out.lower().endswith((".jpg", ".jpeg")) else {})
    json.dump(dict(data=a.data, L=net.L, transitions=net.nT, **stats), open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(json.dumps(stats, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

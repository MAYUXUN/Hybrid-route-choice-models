"""Time-varying travel time of one link on several dates (one line per date, x = hour of day), as the user's paper
figure "Visualization of time-varying travel time of link ...". Values: the date x hour travel-time estimate the
model uses (traveltime/output_<net>/link_tt_date_hour.npz, all-cab estimate tt_s_all). Also writes a json with the
link, the observation counts and the agreement of the estimate with the raw observed travel time of each cell.

Run from attrl/:
  python plot_link_tt_dates.py --data data_city_neatfix5b --tt-dir ../traveltime/output_neatfix5b \
      --gpkg ../roadnet/data/sf_drive_car_neatfix5b.gpkg --lid 17109 \
      --dates 2008-06-02 2008-06-03 2008-06-04 2008-06-05 2008-06-06 --out results/maps/link_tt_dates_fix5b.jpg
"""
import argparse, json, os
import numpy as np, pandas as pd, geopandas as gpd, shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tt-dir", required=True)
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--lid", type=int, required=True, help="model link index (links.csv lid)")
    ap.add_argument("--dates", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=400)
    a = ap.parse_args()
    lk = pd.read_csv(os.path.join(HERE, a.data, "links.csv"))
    row = lk[lk.lid == a.lid].iloc[0]; eid = int(row.edge_id)
    e = gpd.read_file(a.gpkg, layer="edges").sort_values("edge_id").reset_index(drop=True)
    assert int(e.edge_id.values[eid]) == eid
    L = float(shapely.length(e.to_crs(32610).geometry.values[eid]))
    z = np.load(os.path.join(a.tt_dir, "link_tt_date_hour.npz"))
    dates = [str(d) for d in z["dates"]]
    di = [dates.index(d) for d in a.dates]
    tt = z["tt_s_all"][di, eid, :].astype(float)                       # [dates, 24]
    nobs = z["n_obs"][di, eid, :].astype(int)
    share = z["own_share_all"][di, eid, :].astype(float)
    oi = z["obs_idx"]; m = oi[:, 1] == eid
    raw = np.full((len(z["dates"]), 24), np.nan)
    raw[oi[m, 0], oi[m, 2]] = L * z["obs_S"][m] / z["obs_D"][m]          # observed travel time of the cell (s)
    raw = raw[di]
    ape = np.abs(tt - raw) / raw

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cols = plt.get_cmap("tab10").colors
    for i, d in enumerate(a.dates):
        ax.plot(range(24), tt[i], marker="o", markersize=3.5, linewidth=1.6, color=cols[i % 10],
                label=d.replace("-", "/"))
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Travel time (s)")
    ax.set_xticks(range(0, 24, 2)); ax.set_xlim(-0.8, 23.8)
    ax.grid(True, color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(title="Date", fontsize=8.5, title_fontsize=9, frameon=True, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, pil_kwargs={"quality": 95} if a.out.lower().endswith((".jpg", ".jpeg")) else {})
    info = dict(lid=a.lid, edge_id=eid, name=str(row["name"]), highway=str(row.highway), length_m=round(L, 1),
                dates=a.dates, n_obs_min_per_cell=int(nobs.min()), n_obs_median_per_cell=float(np.median(nobs)),
                n_obs_total=int(nobs.sum()), own_share_median=round(float(np.median(share)), 3),
                own_share_min=round(float(share.min()), 3),
                ape_vs_raw_median=round(float(np.nanmedian(ape)), 4), ape_vs_raw_p90=round(float(np.nanpercentile(ape, 90)), 4),
                tt_min=round(float(tt.min()), 1), tt_max=round(float(tt.max()), 1),
                speed_kmh_range=[round(3.6 * L / float(tt.max()), 1), round(3.6 * L / float(tt.min()), 1)])
    json.dump(info, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(json.dumps(info, indent=1)); print("wrote", a.out)


if __name__ == "__main__":
    main()

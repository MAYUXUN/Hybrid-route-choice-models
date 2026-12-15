"""Link midpoints (UTM 32610) of a dataset, for jsd_grouped.py --mid (destination grid cells).

Midpoint = point halfway along the link geometry of the network the dataset was built from (links.csv edge_id).
Run from attrl/:  python make_link_mid.py --data data_city_neatfix5b --gpkg ../roadnet/data/sf_drive_car_neatfix5b.gpkg
                      --out results/jsd_grouped/link_mid_fix5b.csv
"""
import argparse, os
import numpy as np, pandas as pd, geopandas as gpd, shapely

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lk = pd.read_csv(os.path.join(HERE, a.data, "links.csv"))
    E = gpd.read_file(a.gpkg, layer="edges").to_crs(32610).set_index("edge_id")
    g = E.geometry.loc[lk.edge_id.values].values
    p = shapely.line_interpolate_point(g, 0.5, normalized=True)
    out = pd.DataFrame({"lid": lk.lid.values, "x": shapely.get_x(p), "y": shapely.get_y(p)})
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out):,} midpoints to {a.out}")


if __name__ == "__main__":
    main()

"""Reverse-direction check of the neatnet route-choice network: does it open travel AGAINST an original one-way
street? (validate_neat.py checks the opposite error: an original direction that can no longer be driven.)

Tested: original surface edges (sf_drive_car_merged, >= 30 m, inside the city crop) that have NO reverse edge
(v, u), i.e. one-way on the original network. At 1/4, 1/2 and 3/4 of the edge the distance to the nearest ORIGINAL
opposite-heading line (cos < -0.5) is measured; its maximum over the three points classes the edge:
  <= 20 m   dual carriageway (the other carriageway runs alongside: neatnet is meant to merge these)
  20-30 m   wide dual carriageway
  > 30 m    one-way street (no opposite carriageway nearby)
An edge is OPENED if the new network has an opposite-heading line within --proj m of all three points.
It is KEPT ONE-WAY if the new network has a same-heading ONE-WAY line within --proj m of all three points. For dual
carriageways "opened" cannot tell a merged two-way centre line from a kept second carriageway (which also lies within
15 m); "kept one-way" can: merged -> two-way line, kept -> one-way line.

Writes data/neat/validate_oneway.gpkg (opened edges) and data/neat/validate_oneway.json.
Run: python roadnet/validate_oneway.py   [--new data/sf_drive_car_neat.gpkg]
"""
import argparse, json, os
import numpy as np, pandas as pd, geopandas as gpd, shapely

HERE = os.path.dirname(os.path.abspath(__file__))


def opposite(tree, G, L, g, at, r, sign=-1, among=None):
    """For points at distance `at` along lines g: distance to the nearest line of G within r m that runs opposite
    (sign=-1; cos < -0.5) or the same way (sign=+1; cos > 0.5), optionally only among lines with among[j] True."""
    pts = shapely.line_interpolate_point(g, at)
    p0 = shapely.line_interpolate_point(g, np.maximum(at - 1.0, 0)); p1 = shapely.line_interpolate_point(g, at + 1.0)
    tang = shapely.get_coordinates(p1) - shapely.get_coordinates(p0)
    qi, ej = tree.query(shapely.buffer(pts, r), predicate="intersects")
    s = shapely.line_locate_point(G[ej], pts[qi])
    q1 = shapely.line_interpolate_point(G[ej], np.minimum(s + 1.0, L[ej]))
    q0 = shapely.line_interpolate_point(G[ej], np.maximum(s - 1.0, 0))
    t = shapely.get_coordinates(q1) - shapely.get_coordinates(q0)
    cos = (t * tang[qi]).sum(1) / (np.linalg.norm(t, axis=1) * np.linalg.norm(tang[qi], axis=1) + 1e-9)
    d = shapely.distance(pts[qi], G[ej])
    ok = (sign * cos > 0.5) & (d <= r)
    if among is not None:
        ok &= among[ej]
    out = np.full(len(g), np.inf)
    np.minimum.at(out, qi[ok], d[ok])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=os.path.join(HERE, "data", "sf_drive_car_merged.gpkg"))
    ap.add_argument("--new", default=os.path.join(HERE, "data", "sf_drive_car_neat.gpkg"))
    ap.add_argument("--sep", type=float, default=30.0)
    ap.add_argument("--dual", type=float, default=20.0)
    ap.add_argument("--wide", type=float, default=200.0, help="search radius for the original opposite line")
    ap.add_argument("--proj", type=float, default=15.0)
    ap.add_argument("--lat-min", type=float, default=37.708)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    e0 = gpd.read_file(a.old, layer="edges")
    e1 = gpd.read_file(a.new, layer="edges").to_crs(32610).reset_index(drop=True)
    p1 = set(zip(e1.u, e1.v)); ow1 = np.array([(v, u) not in p1 for u, v in zip(e1.u, e1.v)])   # one-way on new
    pairs = set(zip(e0.u, e0.v)); rev = np.array([(v, u) in pairs for u, v in zip(e0.u, e0.v)])
    e0 = e0.to_crs(32610)
    mid_y = gpd.GeoSeries(e0.geometry.interpolate(0.5, normalized=True), crs=32610).to_crs(4326).y.values
    G0, G1 = e0.geometry.values, e1.geometry.values
    L0, L1 = shapely.length(G0), shapely.length(G1)
    t0, t1 = shapely.STRtree(G0), shapely.STRtree(G1)
    hw = e0.highway.astype(str).str.replace(r"[\[\]']", "", regex=True).str.split(",").str[0]
    surf = ~hw.isin(["motorway", "motorway_link", "trunk_link"]).values
    sel = np.flatnonzero((L0 >= 30) & surf & (mid_y >= a.lat_min) & ~rev)
    g = G0[sel]; d_old, d_new, d_keep = [], [], []
    for f in (0.25, 0.5, 0.75):
        at = L0[sel] * f
        d_old.append(opposite(t0, G0, L0, g, at, a.wide))
        d_new.append(opposite(t1, G1, L1, g, at, a.proj))
        d_keep.append(opposite(t1, G1, L1, g, at, a.proj, sign=1, among=ow1))
    kept = np.all(np.isfinite(d_keep), axis=0)      # still a one-way line in the same direction at all three points
    d_old = np.max(d_old, axis=0)                   # the other carriageway must run alongside the whole edge
    opened = np.all(np.isfinite(d_new), axis=0)     # new network drives the reverse at all three test points
    kind = np.where(d_old <= a.dual, "dual", np.where(d_old <= a.sep, "wide_dual", "one_way"))
    km = L0[sel] / 1000
    res = dict(old_surface_edges_ge30m_in_city=int(((L0 >= 30) & surf & (mid_y >= a.lat_min)).sum()),
               of_which_one_way=dict(n=int(len(sel)), km=round(km.sum(), 1)))
    for k in ("dual", "wide_dual", "one_way"):
        m = kind == k
        res[k] = dict(n=int(m.sum()), km=round(km[m].sum(), 1), opened=int((m & opened).sum()),
                      opened_km=round(km[m & opened].sum(), 2), opened_share=round(float((m & opened).sum() / max(m.sum(), 1)), 4),
                      kept_oneway=int((m & kept).sum()), kept_oneway_km=round(km[m & kept].sum(), 2),
                      kept_oneway_share=round(float((m & kept).sum() / max(m.sum(), 1)), 4))
    X = e0.iloc[sel].assign(d_old=np.round(d_old, 1), opened=opened, kind=kind)
    bad = X[X.opened & (X.kind == "one_way")]
    res["opened_one_way_by_street"] = bad.name.astype(str).value_counts().to_dict()
    res["opened_one_way_by_highway"] = hw.values[sel][(kind == "one_way") & opened].tolist()
    out = os.path.join(HERE, "data", "neat", f"validate_oneway{a.tag}")
    if len(bad):
        bad[["edge_id", "u", "v", "name", "highway", "kind", "d_old", "geometry"]].assign(name=bad.name.astype(str),
            highway=bad.highway.astype(str)).to_file(out + ".gpkg", layer="opened", driver="GPKG")
    json.dump(res, open(out + ".json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

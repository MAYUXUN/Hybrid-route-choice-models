"""
Extract occupied (fare) trips from the map-matching output of mapmatch.py.

A trip is a maximal run of consecutive GPS points (per cab, time-ordered) with
occ = 1, i.e. from the first point after pick-up to the last point before drop-off.
A cab therefore has many trips. Its matched route is cut out of the matched
segment route (segments.csv.gz `cpath`) between the first and the last matched
point of the trip, so it is the same route the HMM inferred - no re-matching.

If the trip's points span more than one matched segment (an HMM break, a GPS gap,
or the cab left the network), each piece is kept and `connected` = False.

Outputs (in --out, default mapmatch/output):
  trips_occupied.csv.gz   one row per trip:
      cab, trip                 trip id within the cab (0, 1, ...)
      t_start, t_end, duration_s
      pickup_lat/lon, dropoff_lat/lon   first / last raw GPS point of the trip
      n_points                  GPS points in the trip
      match_rate                share of those points with a matched position
      n_parts, connected        matched pieces; connected = one continuous route
      length_m                  matched driving distance (sum over pieces)
      start_edge, start_offset_m, end_edge, end_offset_m
      n_edges, cpath            edge_ids of the route; pieces separated by " | "
  trip_points.csv.gz      every GPS point of every trip: cab, trip, t, lat, lon,
                          status, edge_id, offset_m, err_m, mlat, mlon

Usage:  python -I mapmatch/extract_occupied_trips.py
"""
import argparse
import glob
import gzip
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", default=os.path.join(PROJECT, "roadnet", "data", "sf_drive.gpkg"))
    p.add_argument("--out", default=os.path.join(HERE, "output"))
    a = p.parse_args()

    e = gpd.read_file(a.network, layer="edges").sort_values("edge_id").to_crs(32610)
    L = shapely.length(e.geometry.values)  # same metric lengths the matcher used for offsets
    segs = pd.read_csv(os.path.join(a.out, "segments.csv.gz"), usecols=["cab", "seg", "cpath"])
    cpath = {(c, s): np.array(cp.split(), dtype=np.int64) for c, s, cp in zip(segs.cab, segs.seg, segs.cpath.astype(str))}
    del segs

    rows = []
    keep = ["t", "lat", "lon", "status", "edge_id", "offset_m", "err_m", "mlat", "mlon"]
    tp_path = os.path.join(a.out, "trip_points.csv.gz")
    with gzip.open(tp_path, "wt", compresslevel=1, newline="") as fh:
        first_write = True
        for f in sorted(glob.glob(os.path.join(a.out, "points", "*.csv.gz"))):
            cab = os.path.basename(f)[:-7]
            d = pd.read_csv(f)
            occ = d.occ.values == 1
            start = occ & ~np.r_[False, occ[:-1]]
            trip = np.where(occ, np.cumsum(start) - 1, -1)
            if not occ.any():
                continue
            bounds = np.flatnonzero(start)
            ends = np.flatnonzero(occ & ~np.r_[occ[1:], False]) + 1
            seg, cp, off, edge = d.seg.values, d.cp_idx.values, d.offset_m.values, d.edge_id.values
            t, lat, lon = d.t.values, d.lat.values, d.lon.values
            for k, (s0, s1) in enumerate(zip(bounds, ends)):
                idx = np.arange(s0, s1)[seg[s0:s1] >= 0]
                pieces, length = [], 0.0
                if len(idx):
                    cut = np.r_[0, np.flatnonzero(np.diff(seg[idx])) + 1, len(idx)]
                    for c0, c1 in zip(cut[:-1], cut[1:]):
                        i0, i1 = idx[c0], idx[c1 - 1]
                        path = cpath[(cab, seg[i0])][cp[i0]:cp[i1] + 1]
                        length += max(L[path].sum() - off[i0] - (L[path[-1]] - off[i1]), 0.0)
                        pieces.append(path)
                rows.append((cab, k, t[s0], t[s1 - 1], t[s1 - 1] - t[s0],
                             lat[s0], lon[s0], lat[s1 - 1], lon[s1 - 1], s1 - s0,
                             round(len(idx) / (s1 - s0), 3), len(pieces), len(pieces) == 1, round(length, 1),
                             edge[idx[0]] if len(idx) else -1, off[idx[0]] if len(idx) else np.nan,
                             edge[idx[-1]] if len(idx) else -1, off[idx[-1]] if len(idx) else np.nan,
                             int(sum(len(x) for x in pieces)),
                             " | ".join(" ".join(map(str, x.tolist())) for x in pieces)))
            tp = d.loc[occ, keep]
            tp.insert(0, "trip", trip[occ])
            tp.insert(0, "cab", cab)
            tp.to_csv(fh, header=first_write, index=False)
            first_write = False

    trips = pd.DataFrame(rows, columns=[
        "cab", "trip", "t_start", "t_end", "duration_s", "pickup_lat", "pickup_lon", "dropoff_lat",
        "dropoff_lon", "n_points", "match_rate", "n_parts", "connected", "length_m",
        "start_edge", "start_offset_m", "end_edge", "end_offset_m", "n_edges", "cpath"])
    trips.to_csv(os.path.join(a.out, "trips_occupied.csv.gz"), index=False,
                 compression={"method": "gzip", "compresslevel": 1})

    # summary
    n = len(trips)
    print(f"cabs with trips: {trips.cab.nunique()} | occupied trips: {n:,} | "
          f"trips per cab median {trips.groupby('cab').size().median():.0f}")
    print(f"connected (one continuous route): {trips.connected.mean()*100:.1f}% | "
          f"fully matched (match_rate = 1): {(trips.match_rate == 1).mean()*100:.1f}%")
    print(f"single-point trips: {(trips.n_points == 1).sum():,} ({(trips.n_points == 1).mean()*100:.1f}%)")
    good = trips[trips.connected & (trips.n_points >= 2)]
    for col, unit in (("duration_s", "s"), ("length_m", "m"), ("n_points", "pts")):
        q = good[col].quantile([.1, .5, .9]).round(0).astype(int).tolist()
        print(f"  {col:<11} p10/p50/p90 ({unit}): {q}  [connected trips with >= 2 points]")
    print("parts per trip:", trips.n_parts.value_counts().sort_index().head(5).to_dict())
    print("files:", os.path.join(a.out, "trips_occupied.csv.gz"), "|", tp_path)


if __name__ == "__main__":
    main()

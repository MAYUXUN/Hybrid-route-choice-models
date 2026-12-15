"""Rewrite map-matching output of a network onto the network made from it by roadnet/consolidate_junctions.py.

Why: merging the nodes of a junction removes the links inside it, so crossing a merged junction costs nothing; a path
that cuts through one (Market -> 10 m of Church -> 14th -> Market at Church St) can become shorter than the straight
road and the matcher takes it (left + right instead of straight). Matching on the network BEFORE merging (true
distances inside junctions) and rewriting the result avoids that; the merged network only changes the topology.

Mapping (edges.in_ids of the merged network: the source links a merged link is made of, in driving order):
  segments.csv.gz  cpath: every source link -> its merged link; links inside a merged junction are dropped;
                   consecutive pieces of one pass-through-joined link become one entry
  points/*.csv.gz  edge_id, offset_m (+ length of the pieces before it in the merged link), cp_idx (index in the new
                   cpath); a point on a link inside a junction goes to the start of the next link of its path (or the
                   end of the previous one at the end of a path)
Then run extract_occupied_trips.py --network <merged> --out <out> as usual.
Run:  python mapmatch/translate_to_merged.py --src mapmatch/output_neatfix4 --src-net roadnet/data/sf_drive_car_neatfix4.gpkg
          --net roadnet/data/sf_drive_car_neatfix4c.gpkg --out mapmatch/output_neatfix4c
"""
import argparse, glob, json, os, shutil
import numpy as np, pandas as pd, geopandas as gpd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--src-net", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "points"), exist_ok=True)
    S = gpd.read_file(a.src_net, layer="edges").to_crs(32610)
    slen = dict(zip(S.edge_id.astype(int), S.geometry.length.values))
    N = gpd.read_file(a.net, layer="edges", ignore_geometry=True)
    comp = {}                                                  # source edge -> (merged edge, position, offset before)
    for E, ids in zip(N.edge_id.astype(int), N.in_ids.astype(str)):
        cum = 0.0
        for j, e in enumerate(int(x) for x in ids.split()):
            comp[e] = (E, j, cum); cum += slen[e]
    nu, nv = dict(zip(N.edge_id.astype(int), N.u.astype(int))), dict(zip(N.edge_id.astype(int), N.v.astype(int)))
    nlen = {E: sum(slen[int(x)] for x in ids.split()) for E, ids in zip(N.edge_id.astype(int), N.in_ids.astype(str))}

    def tr(cp):
        new, idx, lastj = [], np.full(len(cp), -1, np.int64), None
        for i, e in enumerate(cp):
            c = comp.get(int(e))
            if c is None:                                      # inside a merged junction
                continue                                       # (a loop through it may come back to the same link)
            E, j, _ = c
            if not (new and new[-1] == E and lastj is not None and j == lastj + 1):
                new.append(E)
            lastj = j; idx[i] = len(new) - 1
        return new, idx

    seg = pd.read_csv(os.path.join(a.src, "segments.csv.gz"))
    maps, bad, n_in = {}, 0, 0
    cps = []
    for cab, s, cp in zip(seg.cab.astype(str), seg.seg.astype(int), seg.cpath.astype(str)):
        src = np.array(cp.split(), dtype=np.int64)
        new, idx = tr(src)
        maps[(cab, s)] = (src, new, idx)
        bad += sum(nv[new[i]] != nu[new[i + 1]] for i in range(len(new) - 1))
        n_in += int((idx < 0).sum())
        cps.append(" ".join(map(str, new)))
    seg["cpath"] = cps
    seg["n_edges"] = [len(c.split()) for c in cps]
    seg[seg.n_edges > 0].to_csv(os.path.join(a.out, "segments.csv.gz"), index=False)   # (a segment inside one junction:
                                                                                         #  its points become unmatched)
    pts_in = pts_moved = pts_empty = 0
    for f in sorted(glob.glob(os.path.join(a.src, "points", "*.csv.gz"))):
        cab = os.path.basename(f)[:-7]
        d = pd.read_csv(f)
        e, off, cpi, sg = d.edge_id.values.copy(), d.offset_m.values.copy(), d.cp_idx.values.copy(), d.seg.values.copy()
        for i in np.flatnonzero((sg >= 0) & (cpi >= 0)):
            src, new, idx = maps[(cab, int(sg[i]))]
            if not new:                                        # the whole segment lies inside one merged junction
                e[i], off[i], cpi[i], sg[i] = -1, np.nan, -1, -1; pts_empty += 1; continue
            k = int(cpi[i]); j = idx[k]
            if j >= 0:
                E, _, cum = comp[int(src[k])]
                e[i], off[i], cpi[i] = E, cum + off[i], j
            else:                                              # on a link inside a merged junction
                pts_moved += 1
                nxt = idx[k:][idx[k:] >= 0]
                if len(nxt):
                    e[i], off[i], cpi[i] = new[nxt[0]], 0.0, nxt[0]
                else:
                    prv = idx[:k][idx[:k] >= 0]
                    e[i], off[i], cpi[i] = new[prv[-1]], nlen[new[prv[-1]]], prv[-1]
            pts_in += 1
        d["edge_id"], d["offset_m"], d["cp_idx"], d["seg"] = e, off, cpi, sg
        d.to_csv(os.path.join(a.out, "points", f"{cab}.csv.gz"), index=False)
    info = json.load(open(os.path.join(a.src, "run_info.json"))) if os.path.exists(os.path.join(a.src, "run_info.json")) else {}
    info["translated"] = {"from": a.src, "src_net": a.src_net, "net": a.net, "segments": int(len(seg)),
                          "path_links_inside_junctions_dropped": n_in, "points_translated": pts_in,
                          "points_on_junction_links_moved": pts_moved, "points_on_segments_inside_one_junction": pts_empty,
                          "unconnected_steps_after": int(bad)}
    json.dump(info, open(os.path.join(a.out, "run_info.json"), "w"), indent=1)
    print(info["translated"])


if __name__ == "__main__":
    main()

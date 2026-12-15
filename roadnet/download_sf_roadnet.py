"""
Download the OpenStreetMap road network covering the Cabspotting taxi traces
(San Francisco, May 2008) and export it for map matching.

Default extent: SF city + the US-101 / I-280 corridor to SFO
(37.60-37.84 N, 122.52-122.35 W), which contains ~97% of all GPS points.

Default filter: osmnx "drive", but roads now tagged motor_vehicle=no are kept
(flagged mv_no=1) since they were open to cabs in 2008 (Market St, JFK Dr...).
Current OSM is used by default; a 2013-01-01 snapshot (--date) was tested and
covered the traces worse (OSM was less complete then).

Outputs (in --out, default ./roadnet/data; <stem> = sf_<type>[_strict][_<date>]):
  <stem>.graphml          directed graph, reload with ox.load_graphml()
  <stem>.gpkg             layers 'nodes' and 'edges' (EPSG:4326)
  <stem>_fmm/edges.shp    FMM-style edges: id, source, target (+ attributes)
  <stem>_coverage.png     network with a sample of GPS points overlaid

Every edge carries the same `edge_id` in all three files (FMM's `id`), so a
matched edge id from any tool can be joined back to the graph.

Usage (Anaconda Python, from the project root):
  python -I roadnet/download_sf_roadnet.py
  python -I roadnet/download_sf_roadnet.py --car-only        # roads open to cars/taxis only -> sf_drive_car.*
  python -I roadnet/download_sf_roadnet.py --car-only --merge-twins   # + parallel twins merged -> sf_drive_car_merged.*
  python -I roadnet/download_sf_roadnet.py --network-type drive_service
  python -I roadnet/download_sf_roadnet.py --bbox 37.55 37.90 -122.55 -122.20
"""
import argparse
import glob
import os
import time

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import shapely
from shapely.geometry import LineString, box

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
UTM = "EPSG:32610"  # UTM zone 10N, metres, for distance checks


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bbox", nargs=4, type=float, metavar=("SOUTH", "NORTH", "WEST", "EAST"),
                   default=[37.60, 37.84, -122.52, -122.35])
    p.add_argument("--network-type", default="drive",
                   help="osmnx network_type: drive (default), drive_service, all, ...")
    p.add_argument("--date", default=None,
                   help='historical OSM snapshot via Overpass attic data, e.g. "2013-01-01" '
                        "(earliest available: 2012-09-12). Default: current OSM")
    p.add_argument("--strict-access", action="store_true",
                   help="use osmnx's filter as-is, i.e. drop roads currently tagged motor_vehicle=no / "
                        "motorcar=no (Market St, JFK Dr, ...). Default keeps them and flags them mv_no=1, "
                        "because they were open to taxis in 2008")
    p.add_argument("--car-only", action="store_true",
                   help="keep only roads open to cars/taxis: drop highway=busway, and drop ways tagged "
                        "access=no or motor_vehicle/motorcar=no unless taxi=yes/designated (keeps car-free "
                        "Market St, which allows taxis and was open to all cars in 2008, and SFO Arrivals)")
    p.add_argument("--merge-twins", action="store_true",
                   help="merge same-direction parallel duplicates of one carriageway (lane around a "
                        "streetcar island, separately mapped turn pockets, duplicated ways); bridges, "
                        "tunnels and freeway-vs-street pairs are kept -> <stem>_merged.*")
    p.add_argument("--out", default=os.path.join(HERE, "data"))
    p.add_argument("--gps-dir", default=PROJECT, help="folder with new_*.txt traces (for the coverage check)")
    p.add_argument("--sample", type=int, default=200_000, help="GPS points sampled for the coverage check")
    p.add_argument("--no-check", action="store_true", help="skip the GPS coverage check and plot")
    return p.parse_args()


def largest_strong_component(G):
    # Map matching needs routes between any two candidate edges, so drop
    # dead-end fragments that cannot be reached / left in the directed graph.
    if hasattr(ox, "truncate") and hasattr(ox.truncate, "largest_component"):
        return ox.truncate.largest_component(G, strongly=True)
    return ox.utils_graph.get_largest_component(G, strongly=True)


def stringify_lists(df):
    df = df.copy()
    for c in df.columns:
        if c == "geometry":
            continue
        if df[c].map(lambda v: isinstance(v, (list, set, tuple))).any():
            df[c] = df[c].map(lambda v: str(list(v)) if isinstance(v, (list, set, tuple)) else v)
    return df


def fix_edge_directions(G):
    """Ensure each edge geometry runs from node u to node v (FMM relies on this)."""
    n_added = n_flipped = 0
    for u, v, k, d in G.edges(keys=True, data=True):
        pu = (G.nodes[u]["x"], G.nodes[u]["y"])
        pv = (G.nodes[v]["x"], G.nodes[v]["y"])
        geom = d.get("geometry")
        if geom is None:
            d["geometry"] = LineString([pu, pv])
            n_added += 1
            continue
        c0 = geom.coords[0]
        if (c0[0] - pu[0]) ** 2 + (c0[1] - pu[1]) ** 2 > (c0[0] - pv[0]) ** 2 + (c0[1] - pv[1]) ** 2:
            d["geometry"] = LineString(list(geom.coords)[::-1])
            n_flipped += 1
    return n_added, n_flipped


def stem_name(args):
    stem = f"sf_{args.network_type}"
    if args.strict_access:
        stem += "_strict"
    if args.car_only:
        stem += "_car"
    if args.merge_twins:
        stem += "_merged"
    if args.date:
        stem += "_" + args.date[:10]
    return stem


def osm_filter(args):
    from osmnx import _overpass
    f = _overpass._get_osm_filter(args.network_type)
    if not args.strict_access:
        # Roads closed to private cars after 2008 (Market St 2020, JFK Dr 2020-22, Upper Great Hwy
        # 2025) are now tagged motor_vehicle=no; keep them, they were taxi roads in 2008.
        f = f.replace('["motor_vehicle"!~"no"]["motorcar"!~"no"]', "")
    if args.car_only:
        # bus-only roads (BRT lanes etc., mostly built after 2008) are not car roads
        f = f.replace("bus_guideway|", "bus_guideway|busway|")
    return f


def _val(d, key):
    x = d.get(key)
    return [str(v) for v in x] if isinstance(x, list) else ([] if x is None else [str(x)])


def drop_non_car(G):
    """Drop ways closed to cars unless taxis may use them (unsimplified graph: one OSM way per edge)."""
    drop = []
    for u, v, k, d in G.edges(keys=True, data=True):
        closed = ("no" in _val(d, "access") or "no" in _val(d, "motor_vehicle") or "no" in _val(d, "motorcar"))
        taxi_ok = any(t in ("yes", "designated") for t in _val(d, "taxi"))
        if closed and not taxi_ok:
            drop.append((u, v, k))
    G.remove_edges_from(drop)
    G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0])
    return len(drop)


def flag_restricted(G):
    n = 0
    for _, _, d in G.edges(data=True):
        vals = []
        for t in ("motor_vehicle", "motorcar"):
            x = d.get(t)
            vals += x if isinstance(x, list) else [x]
        d["mv_no"] = int(any(x == "no" for x in vals))
        n += d["mv_no"]
    return n


# ----------------------------------------------------------------------------- parallel twins
FWY = {"motorway", "motorway_link", "trunk"}
RANK = {"motorway": 9, "trunk": 8, "primary": 7, "secondary": 6, "tertiary": 5, "unclassified": 4,
        "residential": 3, "living_street": 2}


def _hw(d):
    h = d.get("highway")
    return str(h[0] if isinstance(h, list) else h)


def _rank(h):
    return RANK.get(h.replace("_link", ""), 1) - (0.5 if h.endswith("_link") else 0.0)


def _structure(d, key):
    return any(v not in ("no", "nan", "None", "False") for v in _val(d, key))


def _utm(G):
    import pyproj
    tr = pyproj.Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    to_utm = lambda xy: np.c_[tr.transform(xy[:, 0], xy[:, 1])]
    return to_utm, {n: tuple(to_utm(np.array([[d["x"], d["y"]]]))[0]) for n, d in G.nodes(data=True)}


def find_twins(G, to_utm, max_gap=8.0, max_dbrg=25.0, min_len=15.0):
    """Same-direction edge pairs whose shorter edge lies within max_gap m of the longer one along its
    whole length. Returns (twins [(tid_short, tid_long, gap)], number of grade-separated pairs skipped)."""
    E = [(u, v, d) for u, v, d in G.edges(data=True)]
    tid = np.array([d["_tid"] for _, _, d in E])
    U = np.array([u for u, _, _ in E]); V = np.array([v for _, v, _ in E])
    g = shapely.transform(np.array([d["geometry"] for _, _, d in E]), to_utm)
    L = shapely.length(g)
    p0, p1 = shapely.get_point(g, 0), shapely.get_point(g, -1)
    brg = np.degrees(np.arctan2(shapely.get_x(p1) - shapely.get_x(p0), shapely.get_y(p1) - shapely.get_y(p0)))
    i, j = shapely.STRtree(g).query(g, predicate="dwithin", distance=max_gap + 2)
    m = i < j; i, j = i[m], j[m]
    db = np.abs((brg[i] - brg[j] + 180) % 360 - 180)
    keep = ((db < max_dbrg) & (V[i] != U[j]) & (V[j] != U[i]) & (np.minimum(L[i], L[j]) >= min_len))
    i, j = i[keep], j[keep]
    s, l_ = np.where(L[i] <= L[j], i, j), np.where(L[i] <= L[j], j, i)
    fr = np.linspace(0, 1, 12)
    gap = np.array([float(shapely.distance(shapely.line_interpolate_point(g[a], fr, normalized=True), g[b]).max())
                    for a, b in zip(s, l_)])
    ok = gap <= max_gap
    twins, n_grade = [], 0
    for a, b, h in zip(s[ok], l_[ok], gap[ok]):
        da, dbb = E[a][2], E[b][2]
        if ((_hw(da) in FWY) != (_hw(dbb) in FWY) or _structure(da, "bridge") != _structure(dbb, "bridge")
                or _structure(da, "tunnel") != _structure(dbb, "tunnel")):
            n_grade += 1                                    # stacked roads: both are real
            continue
        twins.append((int(tid[a]), int(tid[b]), float(h)))
    twins.sort(key=lambda x: x[2])
    return twins, n_grade


def merge_twins(G, snap=15.0, max_detour=20.0, rounds=4):
    """Merge same-direction parallel duplicates of one carriageway, in place.

    OSM maps some carriageways twice (two-way centreline + one-way lane around a streetcar island,
    separately mapped turn pockets, duplicated ways). For route choice those are fake alternatives.
    For each twin pair (shorter edge within 8 m of the longer one, same direction, same grade):
      same end nodes            -> drop the lesser edge (road class, then two-way, then length)
      ends within `snap` m      -> move the lesser edge's end nodes (with every edge attached to them)
                                   onto the kept edge's end nodes, then drop the lesser edge
      otherwise                 -> drop an edge only if the remaining network still connects its
                                   ends within `max_detour` extra metres (no movement is lost)
    Bridges, tunnels and freeway-vs-street pairs are never touched."""
    import networkx as nx
    to_utm, nxy = _utm(G)
    for i, (u, v, k) in enumerate(G.edges(keys=True)):
        G.edges[u, v, k]["_tid"] = i
    loc = {d["_tid"]: (u, v, k) for u, v, k, d in G.edges(keys=True, data=True)}
    ulen = lambda geom: float(shapely.length(shapely.transform(geom, to_utm)))
    stat = dict(same_ends=0, snapped=0, dropped_detour=0, kept_unresolved=0, nodes_merged=0)

    def edge(t):
        u, v, k = loc[t]
        return u, v, k, G.edges[u, v, k]

    def better(t1, t2):
        def key(t):
            u, v, _, d = edge(t)
            return (_rank(_hw(d)), G.has_edge(v, u), ulen(d["geometry"]))
        return (t1, t2) if key(t1) >= key(t2) else (t2, t1)

    def drop(t):
        u, v, k = loc.pop(t)
        G.remove_edge(u, v, k)

    def contract(x, y):
        """Re-attach every edge of node x to node y and delete x."""
        py = (G.nodes[y]["x"], G.nodes[y]["y"])
        seen = set()
        for u, v, k, d in list(G.in_edges(x, keys=True, data=True)) + list(G.out_edges(x, keys=True, data=True)):
            if (u, v, k) in seen:
                continue
            seen.add((u, v, k))
            G.remove_edge(u, v, k)
            nu, nv = (y if u == x else u), (y if v == x else v)
            if nu == nv:                                    # short connector collapsed to a point
                loc.pop(d["_tid"], None)
                continue
            c = list(d["geometry"].coords)
            if u == x:
                c[0] = py
            if v == x:
                c[-1] = py
            d["geometry"] = LineString(c)
            d["length"] = ulen(d["geometry"])
            loc[d["_tid"]] = (nu, nv, G.add_edge(nu, nv, **d))
        G.remove_node(x)
        stat["nodes_merged"] += 1

    def detour(t):
        u, v, k, d = edge(t)
        wf = lambda a, b, dd: min([x["length"] for kk, x in dd.items() if not (a == u and b == v and kk == k)],
                                  default=None)
        try:
            dist, _ = nx.single_source_dijkstra(G, u, v, cutoff=d["length"] + max_detour + 1, weight=wf)
            return dist - d["length"]
        except nx.NetworkXNoPath:
            return np.inf

    unresolved = set()
    for r in range(rounds):
        twins, n_grade = find_twins(G, to_utm)
        twins = [(a, b) for a, b, _ in twins if (a, b) not in unresolved]
        if r == 0:
            stat["twin_pairs_found"], stat["grade_separated_kept"] = len(twins), n_grade
        acted = 0
        for a, b in twins:
            if a not in loc or b not in loc:
                continue
            keep, lose = better(a, b)
            uk, vk, _, _ = edge(keep)
            ul, vl, _, _ = edge(lose)
            if (uk, vk) == (ul, vl):
                drop(lose); stat["same_ends"] += 1; acted += 1
                continue
            du = np.hypot(nxy[uk][0] - nxy[ul][0], nxy[uk][1] - nxy[ul][1])
            dv = np.hypot(nxy[vk][0] - nxy[vl][0], nxy[vk][1] - nxy[vl][1])
            if du <= snap and dv <= snap and ul not in (vk,) and vl not in (uk,):
                if ul != uk:
                    contract(ul, uk)
                if vl != vk and vl in G:
                    contract(vl, vk)
                if lose in loc:
                    drop(lose)
                stat["snapped"] += 1; acted += 1
                continue
            for t in (lose, keep):                          # lesser edge first
                if detour(t) <= max_detour:
                    drop(t); stat["dropped_detour"] += 1; acted += 1
                    break
            else:
                unresolved.add((a, b))
        if not acted:
            break
    stat["kept_unresolved"] = len(unresolved)
    G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0])
    left, n_grade = find_twins(G, to_utm)
    stat["twin_pairs_left"], stat["grade_separated_left"] = len(left), n_grade
    for _, _, d in G.edges(data=True):
        d.pop("_tid", None)
    return stat


def download(args):
    s, n, w, e = args.bbox
    ox.settings.use_cache = True
    ox.settings.cache_folder = os.path.join(args.out, "cache")
    ox.settings.log_console = False
    ox.settings.requests_timeout = 900
    ox.settings.useful_tags_way = list(dict.fromkeys(
        ox.settings.useful_tags_way + ["motor_vehicle", "motorcar", "taxi", "psv"]))
    if args.date:
        ox.settings.overpass_settings = ('[out:json][timeout:{timeout}]{maxsize}'
                                         f'[date:"{args.date[:10]}T00:00:00Z"]')

    print(f"[1/4] Overpass download: network_type={args.network_type}, "
          f"access={'strict' if args.strict_access else 'keep motor_vehicle=no'}, "
          f"snapshot={args.date or 'current'}, bbox S{s} N{n} W{w} E{e}")
    t0 = time.time()
    # truncate_by_edge keeps roads that cross the bbox boundary intact
    G = ox.graph_from_polygon(box(w, s, e, n), network_type=args.network_type,
                              custom_filter=osm_filter(args),
                              simplify=not args.car_only, retain_all=True, truncate_by_edge=True)
    print(f"      raw graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges ({time.time()-t0:.0f}s)")
    if args.car_only:
        # filter before simplifying, so nodes that only existed because a removed way crossed
        # there are merged away by the simplification
        n_drop = drop_non_car(G)
        print(f"      car-only: dropped {n_drop:,} OSM way segments closed to cars and taxis")
        G = ox.simplify_graph(G)
        print(f"      simplified: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

    G = largest_strong_component(G)
    print(f"      largest strongly connected component: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

    G = ox.add_edge_speeds(G)        # speed_kph (OSM maxspeed, else per-highway-type mean)
    G = ox.add_edge_travel_times(G)  # travel_time in seconds
    added, flipped = fix_edge_directions(G)
    print(f"      edge geometry: {added:,} straight segments filled, {flipped:,} reversed to run u->v")
    if args.merge_twins:
        st = merge_twins(G)
        print(f"      parallel twins: {st}")
        G = largest_strong_component(G)
        G = ox.add_edge_travel_times(G)  # lengths of re-attached edges changed
        print(f"      after merging, largest strongly connected component: {G.number_of_nodes():,} nodes, "
              f"{G.number_of_edges():,} edges")
    print(f"      edges tagged motor_vehicle/motorcar=no in this snapshot (mv_no=1): {flag_restricted(G):,}")

    for i, (u, v, k) in enumerate(G.edges(keys=True)):
        G.edges[u, v, k]["edge_id"] = i
    return G


def export(G, args):
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, stem_name(args))
    print("[2/4] Export")

    ox.save_graphml(G, f"{stem}.graphml")
    print(f"      {stem}.graphml")

    nodes, edges = ox.graph_to_gdfs(G)
    nodes = stringify_lists(nodes.reset_index())   # osmid column = OSM node id
    edges = stringify_lists(edges.reset_index())   # u, v, key columns
    edges = edges[["edge_id"] + [c for c in edges.columns if c != "edge_id"]]
    gpkg = f"{stem}.gpkg"
    if os.path.exists(gpkg):
        os.remove(gpkg)
    nodes.to_file(gpkg, layer="nodes", driver="GPKG")
    edges.to_file(gpkg, layer="edges", driver="GPKG")
    print(f"      {gpkg}  (layers: nodes, edges)")

    # FMM network format: id / source / target, geometry ordered source->target.
    fmm_dir = f"{stem}_fmm"
    os.makedirs(fmm_dir, exist_ok=True)
    fmm = gpd.GeoDataFrame({
        "id": edges["edge_id"].astype("int64"),
        "source": edges["u"].astype("int64"),
        "target": edges["v"].astype("int64"),
        "length": edges["length"].astype(float).round(2),
        "speed_kph": edges["speed_kph"].astype(float).round(1),
        "tt_s": edges["travel_time"].astype(float).round(2),
        "highway": edges["highway"].astype(str).str.slice(0, 254),
        "oneway": edges["oneway"].astype(bool).astype(int),
        "mv_no": edges["mv_no"].astype(int),
        "name": edges.get("name", pd.Series("", index=edges.index)).fillna("").astype(str).str.slice(0, 254),
        "osmid": edges["osmid"].astype(str).str.slice(0, 254),
    }, geometry=edges.geometry.values, crs=edges.crs)
    fmm.to_file(os.path.join(fmm_dir, "edges.shp"), encoding="utf-8")
    print(f"      {fmm_dir}{os.sep}edges.shp")
    return nodes, edges


def summarize(G, edges):
    print("[3/4] Network summary")
    km = edges["length"].sum() / 1000
    print(f"      nodes {G.number_of_nodes():,} | directed edges {G.number_of_edges():,} | "
          f"directed length {km:,.0f} km")
    hw = edges["highway"].astype(str).value_counts().head(10)
    for k, v in hw.items():
        print(f"        {k:<28}{v:>7,}")


def load_gps(gps_dir):
    files = sorted(glob.glob(os.path.join(gps_dir, "new_*.txt")))
    frames = [pd.read_csv(f, sep=" ", header=None, names=["lat", "lon", "occ", "t"],
                          usecols=[0, 1]) for f in files]
    return pd.concat(frames, ignore_index=True), len(files)


def coverage_check(edges, args):
    print("[4/4] GPS coverage check")
    gps, nfiles = load_gps(args.gps_dir)
    if gps.empty:
        print(f"      no new_*.txt files in {args.gps_dir}; skipped")
        return
    s, n, w, e = args.bbox
    inside = gps.lat.between(s, n) & gps.lon.between(w, e)
    print(f"      {nfiles} cabs, {len(gps):,} points, {inside.mean()*100:.2f}% inside bbox")

    pts = gps[inside].sample(n=min(args.sample, int(inside.sum())), random_state=0)
    pts = gpd.GeoSeries(gpd.points_from_xy(pts.lon, pts.lat), crs="EPSG:4326").to_crs(UTM)
    e_utm = edges.to_crs(UTM)
    tree = shapely.STRtree(e_utm.geometry.values)
    _, dist = tree.query_nearest(pts.values, return_distance=True, all_matches=False)
    q = np.percentile(dist, [50, 90, 95, 99])
    print(f"      distance to nearest edge (m), {len(dist):,} sampled points: "
          f"p50 {q[0]:.1f} | p90 {q[1]:.1f} | p95 {q[2]:.1f} | p99 {q[3]:.1f}")
    for t in (10, 20, 30, 50, 100):
        print(f"        <= {t:>3} m: {(dist <= t).mean()*100:6.2f}%")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 13))
    e_utm.plot(ax=ax, linewidth=0.15, color="#444444")
    far = dist > 50
    ax.scatter(pts.x[~far], pts.y[~far], s=0.05, color="#1f77b4", alpha=0.3, label="GPS <= 50 m from road")
    ax.scatter(pts.x[far], pts.y[far], s=0.4, color="#d62728", alpha=0.6, label="GPS > 50 m from road")
    ax.set_title(f"OSM {stem_name(args)} network + {len(dist):,} sampled Cabspotting points")
    ax.set_axis_off()
    ax.legend(loc="lower left", markerscale=20)
    png = os.path.join(args.out, f"{stem_name(args)}_coverage.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"      {png}")


def main():
    args = parse_args()
    G = download(args)
    _, edges = export(G, args)
    summarize(G, edges)
    if not args.no_check:
        coverage_check(edges, args)


if __name__ == "__main__":
    main()

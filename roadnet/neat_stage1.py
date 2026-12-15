"""Stage 1 of the route-choice network built with neatnet (Fleischmann et al. 2026, CEUS 123:102354).

Runs neatnet.neatify on the ordinary streets of the directed car network (sf_drive_car_merged) as undirected
lines. Freeways, freeway ramps and trunk ramps are NOT simplified (the paper warns that non-planar interchanges can
come out with a changed topology); stage 2 re-attaches them. Exclusion mask (a face containing any of these is a
real block, not an artifact): OSM building centroids (paper Appendix H), the freeway / ramp lines, and parks /
golf courses / cemeteries / woods / water at least 40 m wide.

--keep-dual (variant): also put a mask point in the median between every one-way edge and an opposite-heading
original carriageway within --dual-max m, so neatnet keeps dual carriageways as two lines (it then only collapses
multi-node intersections and other face artifacts).
--keep-boxes (with --keep-dual, variant neat-kd2): also mask the small faces where two dual carriageways cross, which
--keep-dual alone lets neatnet collapse into crossing diagonals.
--extra-mask (variant neat-fix4): extra mask points in the faces where neatnet's simplification changed the movements
available at a junction (lost / added movements, a line running into another street), so those junctions keep their
OSM form (roadnet/neat_mask_faces.py).

Output (roadnet/data/neat/ or --out): streets_in.gpkg (undirected input), neatify_out.gpkg (simplified lines, EPSG:32610),
stage1.json (counts, runtime).
Run with the Python 3.12 env that has neatnet:  python roadnet/neat_stage1.py
"""
import argparse, ast, json, os, time, warnings
import numpy as np, pandas as pd, geopandas as gpd, shapely
import neatnet

HERE = os.path.dirname(os.path.abspath(__file__))
UTM = 32610
FIXED = {"motorway", "motorway_link", "trunk_link"}


def first(x):
    if isinstance(x, str) and x.startswith("["):
        try:
            return str(ast.literal_eval(x)[0])
        except Exception:
            return x
    return str(x)


def median_points(E, dmax):
    """Points in the median between each one-way surface edge (>= 30 m) and the nearest opposite-heading edge
    within dmax m, at 1/4, 1/2 and 3/4 of the edge."""
    pairs = set(zip(E.u, E.v))
    one = np.array([(v, u) not in pairs for u, v in zip(E.u, E.v)])
    G = E.geometry.values; L = shapely.length(G); tree = shapely.STRtree(G)
    sel = np.flatnonzero(one & (L >= 30))
    out = []
    for f in (0.25, 0.5, 0.75):
        g = G[sel]; at = L[sel] * f
        p = shapely.line_interpolate_point(g, at)
        p0 = shapely.line_interpolate_point(g, np.maximum(at - 1, 0)); p1 = shapely.line_interpolate_point(g, at + 1)
        tang = shapely.get_coordinates(p1) - shapely.get_coordinates(p0)
        qi, ej = tree.query(shapely.buffer(p, dmax), predicate="intersects")
        sq = shapely.line_locate_point(G[ej], p[qi])
        q = shapely.line_interpolate_point(G[ej], sq)
        q0 = shapely.line_interpolate_point(G[ej], np.maximum(sq - 1, 0))
        q1 = shapely.line_interpolate_point(G[ej], np.minimum(sq + 1, L[ej]))
        t = shapely.get_coordinates(q1) - shapely.get_coordinates(q0)
        cos = (t * tang[qi]).sum(1) / (np.linalg.norm(t, axis=1) * np.linalg.norm(tang[qi], axis=1) + 1e-9)
        d = shapely.distance(p[qi], q)
        ok = (cos < -0.5) & (d <= dmax) & (d >= 2.0)
        df = pd.DataFrame({"qi": qi[ok], "d": d[ok], "k": np.flatnonzero(ok)}).sort_values("d").drop_duplicates("qi")
        a_ = shapely.get_coordinates(p[df.qi.values]); b_ = shapely.get_coordinates(q[df.k.values])
        out.append((a_ + b_) / 2)
    xy = np.concatenate(out)
    return gpd.GeoSeries(gpd.points_from_xy(xy[:, 0], xy[:, 1]), crs=UTM)


def gradesep_points(E, fixed, dmax):
    """Points between a bridge / tunnel street edge and a parallel at-grade street edge within dmax m (any direction):
    e.g. the Geary Blvd underpass under Fillmore St and its surface frontage roads. Without them neatnet merges the two
    levels into one line, which then meets the cross street the underpass passes under. At 1/4, 1/2, 3/4 of the
    bridge / tunnel edge, midway to the nearest such edge (>= 2 m away, |cos| of the headings > 0.8)."""
    fl = lambda x: str(x) not in ("None", "nan", "", "False", "0", "no")
    S = E[~fixed].reset_index(drop=True)
    lev = np.array([fl(b) or fl(t) for b, t in zip(S.bridge, S.tunnel)])
    G = S.geometry.values; tree = shapely.STRtree(G[~lev]); Ga = G[~lev]
    out = []
    for g in G[lev]:
        if g.length < 20:
            continue
        for f in (0.25, 0.5, 0.75):
            p = shapely.line_interpolate_point(g, f, normalized=True)
            t0 = shapely.get_coordinates(shapely.line_interpolate_point(g, max(f * g.length - 1, 0)))[0]
            t1 = shapely.get_coordinates(shapely.line_interpolate_point(g, min(f * g.length + 1, g.length)))[0]
            tg = (t1 - t0) / (np.hypot(*(t1 - t0)) + 1e-9)
            best = None
            for j in tree.query(p, predicate="dwithin", distance=dmax):
                h = Ga[j]
                s_ = shapely.line_locate_point(h, p)
                q = shapely.line_interpolate_point(h, s_)
                d = shapely.distance(p, q)
                if d < 2.0:
                    continue
                q0 = shapely.get_coordinates(shapely.line_interpolate_point(h, max(s_ - 1, 0)))[0]
                q1 = shapely.get_coordinates(shapely.line_interpolate_point(h, min(s_ + 1, h.length)))[0]
                th = (q1 - q0) / (np.hypot(*(q1 - q0)) + 1e-9)
                if abs(tg @ th) > 0.8 and (best is None or d < best[0]):
                    best = (d, q)
            if best is not None:
                a_, b_ = shapely.get_coordinates(p)[0], shapely.get_coordinates(best[1])[0]
                out.append((a_ + b_) / 2)
    xy = np.array(out).reshape(-1, 2)
    return gpd.GeoSeries(gpd.points_from_xy(xy[:, 0], xy[:, 1]), crs=UTM)


def box_points(lines, med, max_area):
    """Points in the 'boxes' where dual carriageways cross (e.g. Van Ness x California): faces of the planar street
    graph smaller than max_area m2 that hold no median point but share a boundary (> 1 m) with at least two faces
    that do. Without them neatnet keeps the medians but collapses the box into crossing diagonals."""
    F = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.node(shapely.multilinestrings(lines)))))
    tree = shapely.STRtree(F)
    has = np.zeros(len(F), bool)
    has[tree.query(med, predicate="within")[1]] = True
    cand = np.flatnonzero((shapely.area(F) < max_area) & ~has)
    qi, fj = tree.query(F[cand], predicate="touches")
    keep = has[fj]
    qi, fj = qi[keep], fj[keep]
    shared = shapely.length(shapely.intersection(shapely.boundary(F[cand[qi]]), shapely.boundary(F[fj])))
    n = np.bincount(qi[shared > 1.0], minlength=len(cand))
    box = cand[n >= 2]
    return gpd.GeoSeries(shapely.point_on_surface(F[box]), crs=UTM), len(F), int(has.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "data", "sf_drive_car_merged.gpkg"))
    ap.add_argument("--buildings", default=os.path.join(HERE, "data", "neat", "building_centroids.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "neat"))
    ap.add_argument("--no-mask", action="store_true")
    ap.add_argument("--green", default=os.path.join(HERE, "data", "neat", "green_polygons.gpkg"),
                    help="OSM parks / golf courses / cemeteries / woods / water (faces containing them are real blocks)")
    ap.add_argument("--green-min-width", type=float, default=40.0, help="ignore green strips narrower than this (m), "
                                                                         "e.g. planted medians of divided roads")
    ap.add_argument("--green-min-area", type=float, default=5000.0)
    ap.add_argument("--keep-dual", action="store_true", help="variant: do not merge dual carriageways (median mask points)")
    ap.add_argument("--dual-max", type=float, default=20.0)
    ap.add_argument("--keep-boxes", action="store_true",
                    help="with --keep-dual: also mask the boxes where dual carriageways cross (variant neat-kd2)")
    ap.add_argument("--box-max-area", type=float, default=2500.0)
    ap.add_argument("--extra-mask", default=None,
                    help="gpkg of extra mask points: faces where neatnet's simplification changed the movements at a "
                         "junction (found by roadnet/check_movements.py + validate_neat.py, see roadnet/neat_mask_faces.py)")
    ap.add_argument("--grade-sep", type=float, default=0.0,
                    help="variant fix5: mask points between bridge / tunnel street edges and parallel at-grade streets "
                         "within this many m (e.g. 30), so the two levels are not merged (gradesep_points)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    E = gpd.read_file(a.src, layer="edges").to_crs(UTM)
    E["hw"] = E.highway.map(first)
    fixed = E.hw.isin(FIXED).values
    S0 = E[~fixed].copy()
    S0["nkey"] = shapely.to_wkb(shapely.normalize(S0.geometry.values))
    U = S0.drop_duplicates("nkey")
    streets = gpd.GeoDataFrame({"src_edge": U.edge_id.values, "hw": U.hw.values}, geometry=U.geometry.values, crs=UTM)
    streets.to_file(os.path.join(a.out, "streets_in.gpkg"), driver="GPKG")
    info = {"directed_edges": len(E), "fixed_edges": int(fixed.sum()), "surface_directed": len(S0),
            "surface_undirected_lines": len(streets)}
    print(info, flush=True)

    mask = None
    if not a.no_mask:
        # exclusion mask: a face containing any of these is a real block, not an artifact
        #  - building centroids (paper, Appendix H)
        #  - the freeways / ramps that are not simplified (a boulevard with a freeway in its median, e.g. Alemany
        #    Blvd around I-280, must not be collapsed onto the freeway; faces inside interchanges stay)
        #  - parks, golf courses, cemeteries, woods, water at least --green-min-width wide (no buildings there,
        #    e.g. Fulton St vs the Park Presidio bypass in Golden Gate Park)
        pts = np.array(json.load(open(a.buildings)))
        b = gpd.GeoSeries(gpd.points_from_xy(pts[:, 0], pts[:, 1]), crs=4326).to_crs(UTM)
        x0, y0, x1, y1 = streets.total_bounds
        b = b[b.x.between(x0, x1) & b.y.between(y0, y1)]
        fw = gpd.GeoSeries(E.geometry.values[fixed], crs=UTM)
        parts = [b, fw]
        info.update(mask_buildings=len(b), mask_freeway_lines=len(fw))
        if os.path.exists(a.green):
            gr = gpd.read_file(a.green).to_crs(UTM).explode(index_parts=False).reset_index(drop=True)
            gr = gr[gr.geometry.geom_type == "Polygon"].reset_index(drop=True)

            def short_side(g):
                r = shapely.minimum_rotated_rectangle(g)
                if r.geom_type != "Polygon":
                    return 0.0
                c = np.asarray(r.exterior.coords)
                return float(min(np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))))
            side = np.array([short_side(g) for g in gr.geometry.values])
            ok = (gr.area.values >= a.green_min_area) & (side >= a.green_min_width)
            parts.append(gpd.GeoSeries(gr.geometry.values[ok], crs=UTM))
            info.update(mask_green_polygons=int(ok.sum()), green_ignored_narrow_or_small=int((~ok).sum()))
        if a.keep_dual:
            med = median_points(E[~fixed], a.dual_max)
            parts.append(med); info.update(mask_median_points=len(med))
            med.to_file(os.path.join(a.out, "median_points.gpkg"), driver="GPKG")
            if a.keep_boxes:
                box, nf, nmed = box_points(streets.geometry.values, med.values, a.box_max_area)
                parts.append(box); info.update(mask_box_points=len(box), faces=nf, faces_with_median_point=nmed)
                box.to_file(os.path.join(a.out, "box_points.gpkg"), driver="GPKG")
                print("box points", len(box), "of", nf, "faces;", nmed, "faces hold a median point", flush=True)
        if a.grade_sep > 0:
            gs = gradesep_points(E, fixed, a.grade_sep)
            parts.append(gs); info.update(mask_gradesep_points=len(gs))
            gs.to_file(os.path.join(a.out, "gradesep_points.gpkg"), driver="GPKG")
            print("grade-separation mask points", len(gs), flush=True)
        if a.extra_mask:
            xm = gpd.read_file(a.extra_mask).to_crs(UTM).geometry
            parts.append(xm); info.update(mask_extra_points=len(xm), extra_mask=a.extra_mask)
            print("extra mask points", len(xm), flush=True)
        mask = gpd.GeoSeries(pd.concat(parts, ignore_index=True), crs=UTM)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = neatnet.neatify(streets, exclusion_mask=mask)
    info["neatify_s"] = round(time.time() - t0, 1)
    out = out.explode(index_parts=False).reset_index(drop=True)
    out = out[~out.geometry.is_empty & (out.geometry.length > 0.01)].reset_index(drop=True)
    info["out_lines"] = len(out)
    info["out_status"] = out["_status"].astype(str).value_counts().to_dict() if "_status" in out else {}
    info["km_in"] = round(float(streets.length.sum()) / 1000, 1)
    info["km_out"] = round(float(out.length.sum()) / 1000, 1)
    for c in out.columns:
        if c != "geometry" and out[c].dtype == object:
            out[c] = out[c].astype(str)
    out.to_file(os.path.join(a.out, "neatify_out.gpkg"), driver="GPKG")
    json.dump(info, open(os.path.join(a.out, "stage1.json"), "w"), indent=1)
    print(info, flush=True)


if __name__ == "__main__":
    main()

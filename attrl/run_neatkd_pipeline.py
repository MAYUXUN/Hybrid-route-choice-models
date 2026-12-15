"""Variant "neat-kd": neatnet WITHOUT merging dual carriageways (roadnet/neat_stage1.py --keep-dual puts mask points
in every median, so neatnet only collapses multi-node intersections and other face artifacts). Same route-choice
rebuild, validation, map matching, travel times, data preparation and RL as the main neatnet network; tests whether
RL's loss on the neatnet network comes from merged dual carriageways.

Outputs: roadnet/data/neat_kd/ (stage files, validation), roadnet/data/sf_drive_car_neatkd.gpkg (+ _movements.npz),
mapmatch/output_neatkd, traveltime/output_neatkd, attrl/data_city_neatkd, attrl/runs/city_neatkd/rl.
Steps whose output exists are skipped. Waits until --wait-for files exist (other runs finishing, memory).

--variant kd2: also mask the boxes where dual carriageways cross (neat_stage1.py --keep-boxes) and apply stage 2's
short-line reachability rule only to lines neatnet changed (neat_stage2.py --short-changed-only); outputs with "kd2"
in place of "kd" (roadnet/data/neat_kd2, sf_drive_car_neatkd2.gpkg, ..., attrl/runs/city_neatkd2/rl).

--variant fix: the MAIN neatnet network (same neatify output as roadnet/data/neat, dual carriageways merged) rebuilt
with two fixes: stage 2 joins dangling line ends up to 4 m from another line (--node-tol 4; v8 used 1 m, which left
Market St / Noe St / 16th St unconnected; --near-miss-cluster moves all line ends at a junction together) and the short-line rule only on changed lines (--short-changed-only).
Outputs with "fix" (roadnet/data/neat_fix, sf_drive_car_neatfix.gpkg, ..., attrl/runs/city_neatfix/rl).

--variant fix2: fix plus --orig-check 25 (a near-miss / dangling join only where the original network connects the
two places by road within the gap + 25 m): with --node-tol 4, fix joined the Broadway tunnel to Cyrus Place /
Broadway above it, and (already in v8, 0.3 m) the Stockton tunnel to Pine and California St.

--variant fix3 (stage 2 also --orig-dir: unchanged lines copy their directions from the original edges): keep dual carriageways (the kd2 neatify output: --keep-dual --keep-boxes, copied from
roadnet/data/neat_kd2) + all fix2 stage-2 fixes. Merging dual carriageways (v8 / fix / fix2) lets the map matcher
use turns across medians that have no opening, and partial merges create ~10 m diagonal stubs that turn straight
traffic into a left turn (roadnet/compare_paths.py: +0.35 left turns per trip on fix2, +0.10 on kd2).
--variant fix3c: the fix3 network (built first with --variant fix3) with one node per junction and no pass-through
nodes (roadnet/consolidate_junctions.py; the user's models penalise the number of links), turn types of every
movement from the original network (roadnet/movement_turns.py -> prepare_data.py --turns), and travel times both
from estimate_link_tt_by_date.py (traveltime/output_neatfix3c) and from the neighbour delay-ratio filling of
Wan & Dodge 2025 (traveltime/estimate_link_tt_neighbors.py -> traveltime/output_neatfix3c_nb, used for the data).
--variant fix4c: as fix3c on sf_drive_car_neatfix4.gpkg (roadnet/build_fix4.py: neatnet's exclusion mask also
covers the faces where its simplification changed the movements at a junction). consolidate_junctions.py merges a
junction only if no movement is added and keeps the OSM link geometry; pass-through joins only within a road class.
Checks: verify_merge.py (exact: the merge adds / loses no movement of fix4, which was checked against OSM in
roadnet/build_fix4.py), validate_neat.py --min-arm 25 --local-end 25 and check_movements.py (position based, vs OSM).
Map matching runs on fix4 (before merging) and is rewritten onto fix4c (mapmatch/translate_to_merged.py): merging
removes the links inside junctions, so matching on fix4c itself let paths cut through merged junctions (Market ->
10 m of Church -> 14th -> Market became shorter than straight on Market).
Travel time: estimate_link_tt_by_date.py and the neighbour filling with the pooled time ratio
(estimate_link_tt_neighbors.py --average time); the data use the one with the smaller median APE of trip durations.
--variant fix5d: as fix5c (from sf_drive_car_neatfix5.gpkg) with --max-len 30 --group-merge: the boxes where two dual
carriageways cross (four one-way links in a loop, every pair refused) are merged as a whole; validate --min-arm 30.
--variant fix5b: fix5c (same parameters, --max-len 25) + consolidate_junctions.py --box-merge: every directed 3- / 4-cycle
of short at-grade links (boxes where two dual carriageways cross) merged as a whole when that adds no movement; all
other links stay exactly as in fix5c (warm start of the fix5c models: attrl/remap_ckpt.py).
--stop-after data: stop after prepare_data (check with roadnet/compare_paths.py before training RL).

Run from the project root:  python attrl/run_neatkd_pipeline.py [--variant kd2]   (log: attrl/results/neat<variant>_pipeline.log)
"""
import argparse, os, subprocess, time

PROJ = r"C:\PHd research\2026.11\cabspottingdata"
PY = "python"
PYN = "python"
os.chdir(PROJ)
LOG = None
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")


def setup(v):
    global WORK, NET, MM, TT, DATA, RUN, V, LOG
    V = v
    WORK, NET = f"roadnet/data/neat_{v}", f"roadnet/data/sf_drive_car_neat{v}.gpkg"
    MM, TT, DATA, RUN = f"mapmatch/output_neat{v}", f"traveltime/output_neat{v}", f"data_city_neat{v}", f"city_neat{v}/rl"
    LOG = open(os.path.join(PROJ, "attrl", "results", f"neat{v}_pipeline.log"), "a", encoding="utf-8")


def log(s):
    line = time.strftime("%m-%d %H:%M:%S ") + s
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def run(args, py=PY, cwd=PROJ, logfile=None):
    log("RUN " + " ".join(args) + (f"  > {logfile}" if logfile else ""))
    t0 = time.time()
    with open(logfile or os.devnull, "a", encoding="utf-8") as fh:
        r = subprocess.run([py] + args, cwd=cwd, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
    log(f"  exit {r.returncode} after {(time.time() - t0) / 60:.1f} min")
    if r.returncode:
        raise SystemExit(f"step failed: {args}")


def ex(*p):
    return os.path.exists(os.path.join(PROJ, *p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for", nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--variant", default="kd", choices=["kd", "kd2", "fix", "fix2", "fix3", "fix3c", "fix4c", "fix5c", "fix5d", "fix5b"])
    ap.add_argument("--stop-after", default=None, choices=[None, "network", "data"])
    a = ap.parse_args()
    setup(a.variant)
    while not all(ex(p) for p in a.wait_for):
        time.sleep(60)
    log(f"==== neat-{V} pipeline start")
    os.makedirs(os.path.join(PROJ, WORK), exist_ok=True)
    W = os.path.join(PROJ, WORK)
    rl = os.path.join(W, "build.log")
    CONS = V in ("fix3c", "fix4c", "fix5c", "fix5d", "fix5b")
    NEW = V in ("fix4c", "fix5c", "fix5d", "fix5b")                                  # strict merge, exact checks, match before merging
    if CONS:
        src = f"roadnet/data/sf_drive_car_neat{V[:-1]}.gpkg"
        if not ex(NET):
            assert ex(src), f"build {src} first"
            run(["roadnet/consolidate_junctions.py", "--net", src, "--out", NET]
                + (["--max-len", "30", "--group-merge"] if V == "fix5d" else [])
                + (["--box-merge"] if V == "fix5b" else []), logfile=rl)
        if not ex(WORK, "validate.json"):
            run(["roadnet/validate_neat.py", "--net", NET, "--out", WORK]
                + (["--min-arm", "30" if V == "fix5d" else "25", "--local-end", "25"] if NEW else []), py=PYN, logfile=rl)
            run(["roadnet/validate_oneway.py", "--new", NET, "--tag", f"_{V}"], logfile=rl)
        if NEW and not ex(NET.replace(".gpkg", "_verify_merge.json")):
            run(["roadnet/verify_merge.py", "--src", src, "--net", NET], logfile=rl)
        if NEW and not ex(WORK, "movecheck", "movecheck.json"):
            run(["roadnet/check_movements.py", "--net", NET, "--out", f"{WORK}/movecheck"], py=PYN, logfile=rl)
        if not ex(NET.replace(".gpkg", "_turns.npz")):
            run(["roadnet/movement_turns.py", "--net", NET], logfile=rl)
    if V in ("fix", "fix2", "fix3") and not ex(WORK, "neatify_out.gpkg"):
        import shutil
        srcd = "neat_kd2" if V == "fix3" else "neat"
        for f in ("neatify_out.gpkg", "stage1.json", "streets_in.gpkg"):
            shutil.copy(os.path.join(PROJ, "roadnet", "data", srcd, f), W)
        log(f"copied neatify output from roadnet/data/{srcd}")
    if not CONS and not ex(WORK, "neatify_out.gpkg"):
        run(["roadnet/neat_stage1.py", "--keep-dual", "--out", WORK] + (["--keep-boxes"] if V == "kd2" else []),
            py=PYN, logfile=rl)
    if not CONS and not ex(WORK, "stage2.json"):
        run(["roadnet/neat_stage2.py", "--neat-dir", WORK, "--out", NET] + (["--short-changed-only"] if V in ("kd2", "fix", "fix2", "fix3") else []) + (["--node-tol", "4", "--near-miss-cluster", "--join-dangling", "25"] if V in ("fix", "fix2", "fix3") else []) + (["--orig-check", "25"] if V in ("fix2", "fix3") else []) + (["--orig-dir"] if V == "fix3" else []),
            py=PYN, logfile=rl)
    if not CONS and not ex(WORK, "repair.json"):
        run(["roadnet/neat_repair.py", "--net", NET, "--work", WORK], py=PYN, logfile=rl)
    if not CONS and not ex(WORK, "validate.json"):
        run(["roadnet/validate_neat.py", "--net", NET, "--out", WORK], py=PYN, logfile=rl)
        run(["roadnet/validate_oneway.py", "--new", NET, "--tag", f"_{V}"], logfile=rl)
    if a.stop_after == "network":
        log(f"==== neat-{V} pipeline stopped after the network (--stop-after network)"); return
    if NEW and not ex(MM, "segments.csv.gz"):
        # map matching before merging (true distances inside junctions), rewritten onto the merged network
        SRC_MM, SRC_NET = f"mapmatch/output_neat{V[:-1]}", f"roadnet/data/sf_drive_car_neat{V[:-1]}.gpkg"
        if not ex(SRC_MM, "segments.csv.gz"):
            run(["mapmatch/mapmatch.py", "--network", SRC_NET, "--out", SRC_MM], logfile=f"mapmatch/run_neat{V[:-1]}.log")
        run(["mapmatch/translate_to_merged.py", "--src", SRC_MM, "--src-net", SRC_NET, "--net", NET, "--out", MM],
            logfile=f"mapmatch/run_neat{V}.log")
    if not ex(MM, "segments.csv.gz"):
        run(["mapmatch/mapmatch.py", "--network", NET, "--out", MM], logfile=f"mapmatch/run_neat{V}.log")
    if not ex(MM, "trips_occupied.csv.gz"):
        run(["mapmatch/extract_occupied_trips.py", "--network", NET, "--out", MM], logfile=f"mapmatch/run_neat{V}.log")
    if not ex(TT, "run_info.json"):
        run(["traveltime/estimate_link_tt.py", "--network", NET, "--mapmatch", MM, "--out", TT],
            logfile=f"traveltime/run_neat{V}.log")
    if not ex(TT, "link_tt_date_hour.npz"):
        run(["traveltime/estimate_link_tt_by_date.py", "--network", NET, "--mapmatch", MM, "--out", TT],
            logfile=f"traveltime/run_neat{V}_bydate.log")
    TTD = TT
    if CONS:
        TTD = TT + "_nb"
        if not ex(TTD, "link_tt_date_hour.npz"):
            run(["traveltime/estimate_link_tt_neighbors.py", "--network", NET, "--mapmatch", MM, "--out", TTD,
                 "--compare", TT], logfile=f"traveltime/run_neat{V}_nb.log")
        if NEW:
            import json
            chk = json.load(open(os.path.join(PROJ, TTD, "neighbors_info.json")))["trip_check"]
            key = lambda r: (r["median_ape"], r["mape"])
            if key(chk["compare"]) < key(chk["neighbors"]):
                TTD = TT
            log(f"travel time: neighbours {chk['neighbors']} | by_date {chk['compare']} -> using {TTD}")
    if not ex("attrl", DATA, "line_emb.npz"):
        run(["attrl/prepare_data.py", "--network", NET, "--mapmatch", MM, "--traveltime", TTD, "--lat-min", "37.708",
             "--out", f"attrl/{DATA}"] + (["--turns", NET.replace(".gpkg", "_turns.npz")] if CONS else []),
            logfile=f"attrl/results/neat{V}_prepare.log")
    A = os.path.join(PROJ, "attrl")
    if a.stop_after == "data":
        log(f"==== neat-{V} pipeline stopped after data (--stop-after data)"); return
    if not ex("attrl", "runs", RUN, "DONE"):
        run(["train.py", "--name", RUN, "--model", "rl", "--data", DATA, "--lr-sys", "5e-3", "--epochs", "20",
             "--patience", "3", "--threads", str(a.threads), "--resume"], cwd=A)
    if not ex("attrl", "runs", RUN, "eval_test.json"):
        run(["evaluate.py", "--runs", RUN, "--split", "2", "--threads", str(a.threads)], cwd=A)
    if not ex("attrl", "runs", RUN, "overlap_test.npy"):
        run(["path_overlap.py", "--runs", RUN, "--threads", str(a.threads)], cwd=A,
            logfile=os.path.join(A, "results", f"neat{V}_overlap.log"))
    if not ex("attrl", "runs", RUN, "steps_test.npz"):
        run(["step_logp.py", "--runs", RUN, "--threads", str(a.threads)], cwd=A)
    log(f"==== neat-{V} pipeline done")


if __name__ == "__main__":
    main()

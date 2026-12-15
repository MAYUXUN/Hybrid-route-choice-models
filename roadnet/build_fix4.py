"""neat-fix4: the fix3 network (neatnet keeping dual carriageways, stage 2 with directions copied from OSM) where
neatnet's simplification is switched off, through its own exclusion mask, at the junctions where it changed the
available movements. Rounds:
  round 0   the fix3 network (roadnet/data/neat_fix3, sf_drive_car_neatfix3.gpkg)
  checks    validate_neat.py (OSM movements lost), check_movements.py (movements added, links running into another street)
  mask      neat_mask_faces.py: faces of neatnet's input within 30 m of a failure next to a line neatnet changed get a
            mask point (cumulative over rounds)
  round r   neat_stage1.py --keep-dual --keep-boxes --extra-mask <points>  ->  neat_stage2.py (fix3 options)
            -> neat_repair.py -> checks -> mask ...
Stops when a round adds no mask point (the failures left are not neatnet's, or masking does not remove them) or after
--max-rounds. The last network -> roadnet/data/sf_drive_car_neatfix4.gpkg; per-round summary in
roadnet/data/neat_fix4/rounds.json.
Run:  python roadnet/build_fix4.py
Variant fix5 (grade separation kept as well):  python roadnet/build_fix4.py --tag fix5 --grade-sep 30
      --start-mask roadnet/data/neat_fix4/extra_mask_r2.gpkg   (stage 1 --grade-sep 30; starts from fix4's final mask)
"""
import argparse, json, os, shutil, subprocess, time

PROJ = r"C:\PHd research\2026.11\cabspottingdata"
PY = "python"
PYN = "python"
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
D = os.path.join(PROJ, "roadnet", "data", "neat_fix4")
TAG = "fix4"
STAGE2 = ["--short-changed-only", "--node-tol", "4", "--near-miss-cluster", "--join-dangling", "25", "--orig-check", "25",
          "--orig-dir"]


def log(s):
    line = time.strftime("%m-%d %H:%M:%S ") + s
    print(line, flush=True)
    with open(os.path.join(D, "build.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args, py=PYN, logfile=None):
    log("RUN " + " ".join(args))
    t0 = time.time()
    with open(logfile, "a", encoding="utf-8") as fh:
        r = subprocess.run([py] + args, cwd=PROJ, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
    log(f"  exit {r.returncode} after {(time.time() - t0) / 60:.1f} min")
    if r.returncode:
        raise SystemExit(f"step failed: {args}")


def checks(W, NET, lf):
    if not os.path.exists(os.path.join(W, "validate.json")):
        run(["roadnet/validate_neat.py", "--net", NET, "--out", W], logfile=lf)
    if not os.path.exists(os.path.join(W, "movecheck", "movecheck.json")):
        run(["roadnet/check_movements.py", "--net", NET, "--out", os.path.join(W, "movecheck")], logfile=lf)
    v = json.load(open(os.path.join(W, "validate.json"))); m = json.load(open(os.path.join(W, "movecheck", "movecheck.json")))
    return {"lost_turns": v["turn_fail"], "lost_local": v["local_fail"], "added": m["added"], "two_street": m["two_street_links"],
            "global_p99": round(v["ratio_p99"], 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--tag", default="fix4")
    ap.add_argument("--grade-sep", type=float, default=0.0, help="stage 1 --grade-sep (fix5: 30)")
    ap.add_argument("--start-mask", default=None, help="extra mask of round 1 (skip round 0 = the fix3 checks)")
    a = ap.parse_args()
    global D, TAG
    TAG = a.tag
    D = os.path.join(PROJ, "roadnet", "data", f"neat_{TAG}")
    os.makedirs(D, exist_ok=True)
    rounds = []
    W, NET = os.path.join(PROJ, "roadnet", "data", "neat_fix3"), os.path.join(PROJ, "roadnet", "data", "sf_drive_car_neatfix3.gpkg")
    prev = None
    if a.start_mask:
        import shutil as _sh
        prev = os.path.join(D, "extra_mask_r1.gpkg")
        if not os.path.exists(prev):
            _sh.copy(a.start_mask, prev)
    for r in range(1 if a.start_mask else 0, a.max_rounds + 1):
        if r > 0:
            W = os.path.join(D, f"r{r}"); NET = os.path.join(W, "net.gpkg"); os.makedirs(W, exist_ok=True)
            lf = os.path.join(W, "build.log")
            if not os.path.exists(os.path.join(W, "neatify_out.gpkg")):
                run(["roadnet/neat_stage1.py", "--keep-dual", "--keep-boxes", "--extra-mask", prev, "--out", W]
                    + (["--grade-sep", str(a.grade_sep)] if a.grade_sep > 0 else []), logfile=lf)
            if not os.path.exists(os.path.join(W, "stage2.json")):
                run(["roadnet/neat_stage2.py", "--neat-dir", W, "--out", NET] + STAGE2, logfile=lf)
            if not os.path.exists(os.path.join(W, "repair.json")):
                run(["roadnet/neat_repair.py", "--net", NET, "--work", W], logfile=lf)
        lf = os.path.join(W, "build.log") if r > 0 else os.path.join(D, "r0_checks.log")
        res = checks(W, NET, lf)
        mask = os.path.join(D, f"extra_mask_r{r + 1}.gpkg")
        if not os.path.exists(mask):
            run(["roadnet/neat_mask_faces.py", "--work", W, "--net", NET, "--checks", os.path.join(W, "movecheck"), "--out", mask]
                + (["--prev", prev] if prev else []), py=PY, logfile=lf)
        mi = json.load(open(mask.replace(".gpkg", ".json")))
        res.update(round=r, net=NET, neatnet_failures=mi["neatnet_failures"], new_mask_points=mi["new_mask_points"],
                   mask_points_total=mi["mask_points_total"], other_failures=len(mi["other_failures"]))
        rounds.append(res); log(f"round {r}: {json.dumps(res)}")
        json.dump(rounds, open(os.path.join(D, "rounds.json"), "w"), indent=1)
        if r > 0 and mi["new_mask_points"] == 0:
            break
        prev = mask
    shutil.copy(NET, os.path.join(PROJ, "roadnet", "data", f"sf_drive_car_neat{TAG}.gpkg"))
    log(f"==== {TAG} network = {NET} (round {rounds[-1]['round']}) -> roadnet/data/sf_drive_car_neat{TAG}.gpkg")


if __name__ == "__main__":
    main()

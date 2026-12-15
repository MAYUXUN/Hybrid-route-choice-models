"""Job runner for the holdout experiments (user 2026-12-09): models RL, Res-RL, ResDGCN-RL (lambda 0.01, M = 2) on
the splits of make_holdout_splits.py (th, thr, dh42, dh1, dh2, dh3, dh4); RL-LS and NRL jobs are appended to the
queue file once their code is verified.

Queue file results/holdout/jobs.txt, one job per line (re-read whenever a slot frees, so jobs can be added while
running):     <job id> | <comma-separated job ids it waits for, or -> | <cmd> ;; <cmd> ;; ...
Each <cmd> is a python script + arguments run from attrl/ with the same interpreter; a job runs its commands in order
and is done when all exit 0 (marker results/holdout/done/<id>); a failed job is marked failed/<id> and its dependants
never start. Parallel jobs: results/holdout/parallel.txt (re-read, default 2; at most 3 by the user's rule).
Below-normal priority for this process and every child. Log: results/holdout/run.log
Run:  python run_holdout.py --init     (writes jobs.txt for the RL / Res models, then exits)
      python run_holdout.py            (runs until every job in jobs.txt is done or blocked)
"""
import argparse, ctypes, os, subprocess, sys, threading, time

A = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(A, "results", "holdout")
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
SPLITS = ["th", "thr", "dh42", "dh1"]              # user 12-09: destination holdout with 2 seeds only (dh2-dh4 data kept, not run)
lock = threading.Lock()


def log(s):
    line = time.strftime("%m-%d %H:%M:%S ") + s
    with lock:
        print(line, flush=True)
        with open(os.path.join(OUT, "run.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")


def eval_cmds(run, tag):
    return [f"evaluate.py --runs {run} --split 2 --threads 2",
            f"path_overlap.py --runs {run} --threads 2",
            f"ed_eval.py --runs {run} --threads 2",
            f"jsd_grouped.py --runs {run} --threads 2 --tag holdout_{tag}_{run.split('/')[-1]}"]


def init_jobs():
    lines = []
    for tag in SPLITS:                                    # all RL first (cheap; the other models start from them)
        pre, data = f"city_neatfix5c_{tag}", f"data_city_neatfix5c_{tag}"
        run = f"{pre}/rl"
        cmds = [f"train.py --name {run} --model rl --data {data} --epochs 50 --patience 5 --threads 2 --resume "
                f"--lr-sys 5e-3"] + eval_cmds(run, tag)
        lines.append(f"{tag}_rl | - | " + " ;; ".join(cmds))
    for tag in SPLITS:
        pre, data = f"city_neatfix5c_{tag}", f"data_city_neatfix5c_{tag}"
        for model, name in (("resrl", "resrl_lam0.01"), ("resdgcn", "resdgcn_lam0.01")):
            run = f"{pre}/{name}"
            cmds = [f"train.py --name {run} --model {model} --data {data} --res-m 2 --epochs 50 --patience 5 "
                    f"--threads 2 --resume --init-from runs/{pre}/rl/best.pt --lr-sys 1e-4 --lr-theta 3e-4 "
                    f"--lambda-ei 0.01"] + eval_cmds(run, tag)
            lines.append(f"{tag}_{model} | {tag}_rl | " + " ;; ".join(cmds))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "jobs.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    if not os.path.exists(os.path.join(OUT, "parallel.txt")):
        open(os.path.join(OUT, "parallel.txt"), "w").write("2\n")
    print(f"wrote {len(lines)} jobs to {os.path.join(OUT, 'jobs.txt')}")


def read_jobs():
    jobs = []
    for ln in open(os.path.join(OUT, "jobs.txt"), encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        jid, deps, cmds = (x.strip() for x in ln.split("|", 2))
        jobs.append((jid, [] if deps == "-" else [d.strip() for d in deps.split(",")],
                     [c.strip() for c in cmds.split(";;") if c.strip()]))
    return jobs


def mark(kind, jid):
    os.makedirs(os.path.join(OUT, kind), exist_ok=True)
    open(os.path.join(OUT, kind, jid), "w").write(time.strftime("%m-%d %H:%M:%S\n"))


def is_(kind, jid):
    return os.path.exists(os.path.join(OUT, kind, jid))


def worker(jid, cmds, running):
    try:
        for c in cmds:
            log(f"[{jid}] RUN {c}")
            with open(os.path.join(OUT, "logs", f"{jid}.log"), "a", encoding="utf-8") as fh:
                r = subprocess.run([PY] + c.split(), cwd=A, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
            if r.returncode:
                log(f"[{jid}] FAILED (exit {r.returncode}) at: {c}")
                mark("failed", jid)
                return
        mark("done", jid)
        log(f"[{jid}] DONE")
    finally:
        with lock:
            running.discard(jid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    a = ap.parse_args()
    if a.init:
        init_jobs(); return
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)          # BELOW_NORMAL, inherited by children
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    running, idle_since = set(), None
    log("==== runner start")
    while True:
        try:
            par = min(3, max(1, int(open(os.path.join(OUT, "parallel.txt")).read().strip())))
        except Exception:
            par = 2
        jobs = read_jobs()
        with lock:
            nrun = len(running)
        for jid, deps, cmds in jobs:
            if nrun >= par:
                break
            if is_("done", jid) or is_("failed", jid) or jid in running:
                continue
            if all(is_("done", d) for d in deps):
                with lock:
                    running.add(jid)
                nrun += 1
                threading.Thread(target=worker, args=(jid, cmds, running), daemon=False).start()
                log(f"[{jid}] started ({nrun}/{par} slots)")
        pending = [j for j, d, _ in jobs if not is_("done", j) and not is_("failed", j)]
        startable = [j for j, d, _ in jobs if j in pending and j not in running
                     and not any(is_("failed", x) for x in d)]
        with lock:
            nrun = len(running)
        if nrun == 0 and not startable:
            # nothing running and nothing that could ever start: wait a while for new jobs, then stop
            idle_since = idle_since or time.time()
            if time.time() - idle_since > 600:
                log(f"==== runner idle: done {sum(is_('done', j) for j, _, _ in jobs)}, "
                    f"failed {sum(is_('failed', j) for j, _, _ in jobs)}, blocked {len(pending)}")
                return
        else:
            idle_since = None
        time.sleep(30)


if __name__ == "__main__":
    main()

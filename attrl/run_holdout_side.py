"""Side runner for holdout jobs moved out of run_holdout.py's 3 slots (user 12-09: "你可以尽情加速", finish by 12-10
evening). Reads results/holdout/jobs_side.txt (same line format as jobs.txt; those lines are commented out in
jobs.txt so the main runner never starts them), uses the same done/failed markers and logs/<id>.log, and starts a job
only when its dependencies are done, fewer than --parallel side jobs run, and at least --min-free-gb of RAM is free.
Below-normal priority (inherited by children). Log: results/holdout/run_side.log
"""
import argparse, ctypes, os, subprocess, sys, threading, time
import psutil
from run_holdout import OUT, mark, is_, A, ENV


def read_jobs(path):
    jobs = []
    for ln in open(path, encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        jid, deps, cmds = (x.strip() for x in ln.split("|", 2))
        jobs.append((jid, [] if deps == "-" else [d.strip() for d in deps.split(",")],
                     [c.strip() for c in cmds.split(";;") if c.strip()]))
    return jobs

lock = threading.Lock()


def log(s):
    line = time.strftime("%m-%d %H:%M:%S ") + s
    with lock:
        print(line, flush=True)
        with open(os.path.join(OUT, "run_side.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")


def worker(jid, cmds, running):
    try:
        for c in cmds:
            log(f"[{jid}] RUN {c}")
            with open(os.path.join(OUT, "logs", f"{jid}.log"), "a", encoding="utf-8") as fh:
                r = subprocess.run([sys.executable] + c.split(), cwd=A, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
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
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    a = ap.parse_args()
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
    jobs = read_jobs(os.path.join(OUT, "jobs_side.txt"))
    running, waited = set(), {}
    log(f"==== side runner start: {[j for j, _, _ in jobs]}, parallel {a.parallel}, min free {a.min_free_gb} GB")
    while True:
        pending = [j for j in jobs if not is_("done", j[0]) and not is_("failed", j[0])]
        with lock:
            nrun = len(running)
        if not pending and nrun == 0:
            log("==== side runner end"); return
        for jid, deps, cmds in pending:
            if nrun >= a.parallel or jid in running or not all(is_("done", d) for d in deps):
                continue
            if any(is_("failed", d) for d in deps):
                continue
            free = psutil.virtual_memory().available / 1e9
            if free < a.min_free_gb:
                if time.time() - waited.get(jid, 0) > 1800:
                    log(f"[{jid}] waiting for RAM ({free:.2f} GB free < {a.min_free_gb})"); waited[jid] = time.time()
                continue
            with lock:
                running.add(jid)
            nrun += 1
            threading.Thread(target=worker, args=(jid, cmds, running)).start()
            log(f"[{jid}] started ({nrun}/{a.parallel} side slots, {free:.2f} GB free)")
            time.sleep(120)                                   # let the new job load its data before the next RAM check
            break
        if all(any(is_("failed", d) for d in deps) for jid, deps, _ in pending if jid not in running) and nrun == 0:
            log("==== side runner: remaining jobs blocked by failed dependencies"); return
        time.sleep(30)


if __name__ == "__main__":
    main()

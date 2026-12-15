"""
Train the PD-100 baselines NRL and RL-LS (baselines.py) on the SF data, with the train.py protocol:
batches = trips of one (date, hour) group (chunks of <= --batch, order shuffled each epoch), loss = sum of the
finite non-negative trip NLLs / chunk size, Adam, the start point is a model-selection candidate (best val NLL),
best.pt / last.pt / history.jsonl / DONE as train.py, --resume.

Long epochs (NRL: one epoch is hours) also write mid.pt every --mid-every minutes (parameters, optimizer, the
epoch's chunk list and position), so --resume continues inside the epoch.

Initialisation (--init-from <rl best.pt>): the RL weights [tt, spd, turn, const] are copied; NRL scale weights
q = 0 (mu = 1: the RL model with an absorbing destination), RL-LS link-size weight = 0 (the RL model itself).

  python train_baseline.py --model nrl  --name city_neatfix5c/nrl  --data data_city_neatfix5c --epochs 1 \
         --init-from runs/city_neatfix5c/rl/best.pt --lr-sys 5e-3
  python train_baseline.py --model rlls --name city_neatfix5c/rlls --data data_city_neatfix5c --epochs 50 \
         --patience 5 --init-from runs/city_neatfix5c/rl/best.pt --ls-base runs/city_neatfix5c/rl/best.pt --lr-sys 5e-3
"""
import argparse, ctypes, json, math, os, shutil, time
import numpy as np, torch as t
import rcm, baselines as B
from train import model_state, load_model_state

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate_nll(model, data, split, batch=2048, max_groups=0):
    tot, n, bad = 0.0, 0, 0
    groups = data.groups(split, batch)
    with t.no_grad():
        for di, h, ids in (groups[:max_groups] if max_groups else groups):
            nll = model.chunk(di, h, ids, need_grad=False)
            ok = t.isfinite(nll) & (nll >= 0)
            tot += float(nll[ok].double().sum()); n += int(ok.sum()); bad += int((~ok).sum())
    return tot / max(n, 1), n, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["nrl", "rlls"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data_city_neatfix5c")
    ap.add_argument("--ls-base", default="runs/city_neatfix5c/rl/best.pt", help="RL-LS: fixed RL used for LS")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--lr-sys", type=float, default=5e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mid-every", type=float, default=30.0, help="minutes between mid-epoch checkpoints")
    ap.add_argument("--mirror", default=None, help="copy the run's files here after every epoch, every mid-epoch "
                                                   "checkpoint and at the end (Colab -> Google Drive)")
    ap.add_argument("--bench", type=int, default=0, help="time N random training steps, estimate one epoch, exit")
    ap.add_argument("--max-chunks", type=int, default=0, help="smoke test only: N train chunks / val groups per epoch")
    a = ap.parse_args()
    if os.name == "nt":                                                # Windows only (not on Colab)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)          # below normal
    t.set_num_threads(a.threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads)
    t.manual_seed(a.seed); np.random.seed(a.seed)
    rdir = os.path.join(HERE, "runs", a.name); os.makedirs(rdir, exist_ok=True)
    logf = open(os.path.join(rdir, "train.log"), "a", encoding="utf-8")

    def log(s):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {s}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    if os.path.exists(os.path.join(rdir, "DONE")) and not a.bench:
        print(f"[skip] {rdir} already has DONE", flush=True)
        return
    log("args " + json.dumps(vars(a)))
    data = rcm.Data(a.data)
    model = B.build(a, data)
    log(f"model {type(model).__name__} | L={data.L} T={data.nT}")
    opt = t.optim.Adam(model.param_groups(dict(sys=a.lr_sys)))
    start_ep, best, bad_epochs = 0, {"val": math.inf, "epoch": -2}, 0
    last, midp = os.path.join(rdir, "last.pt"), os.path.join(rdir, "mid.pt")
    mid = None
    if a.resume and os.path.exists(last):
        ck = t.load(last, map_location="cpu", weights_only=False)
        load_model_state(model, ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep, best, bad_epochs = ck["epoch"] + 1, ck["best"], ck.get("bad_epochs", 0)
        log(f"[resume] from epoch {ck['epoch']} | best {best} | epochs without improvement {bad_epochs}")
    elif a.init_from:
        ck = t.load(a.init_from if os.path.isabs(a.init_from) else os.path.join(HERE, a.init_from),
                    map_location="cpu", weights_only=False)
        with t.no_grad():
            model.feature_weight[:4].copy_(ck["model"]["feature_weight"][:4])
        log(f"[init] from {a.init_from}: {model.describe()}")
    if a.resume and os.path.exists(midp):
        m = t.load(midp, map_location="cpu", weights_only=False)
        if m["epoch"] == start_ep:                                   # mid.pt of a finished epoch is renamed
            mid = m
            load_model_state(model, m["model"]); opt.load_state_dict(m["opt"]); best = m["best"]
            log(f"[resume] inside epoch {m['epoch']} at step {m['pos']}/{len(m['order'])}: {model.describe()}")

    def mirror(done_ep=None):
        """Copy the run's files to --mirror; after epoch done_ep the mirror's mid.pt is renamed like the local one."""
        if not a.mirror:
            return
        try:
            os.makedirs(a.mirror, exist_ok=True)
            for f in ("train.log", "history.jsonl", "best.pt", "last.pt", "mid.pt", "DONE"):
                if os.path.exists(os.path.join(rdir, f)):
                    shutil.copyfile(os.path.join(rdir, f), os.path.join(a.mirror, f))
            mm = os.path.join(a.mirror, "mid.pt")
            if done_ep is not None and os.path.exists(mm) and not os.path.exists(os.path.join(rdir, "mid.pt")):
                os.replace(mm, mm + f".ep{done_ep}.done")
        except OSError as e:                                           # a Drive hiccup must not stop training
            log(f"  [mirror] failed: {e!r}")

    def save(path, ep, with_opt):
        ck = {"model": model_state(model), "epoch": ep, "best": best, "bad_epochs": bad_epochs, "args": vars(a)}
        if with_opt:
            ck["opt"] = opt.state_dict()
        t.save(ck, path + ".tmp"); os.replace(path + ".tmp", path)

    rng = np.random.default_rng(a.seed + 1000 * start_ep)
    if a.bench:
        chunks = data.groups(0, a.batch, rng)
        times, nd = [], []
        for ci in rng.choice(len(chunks), min(a.bench, len(chunks)), replace=False):
            di, h, ids = chunks[ci]
            t0 = time.time(); opt.zero_grad()
            nll = model.chunk(di, h, ids, need_grad=True, scale=1.0 / len(ids))
            opt.step()
            times.append(time.time() - t0); nd.append(len(np.unique(data.dest[ids])))
            ok = t.isfinite(nll) & (nll >= 0)
            log(f"[bench] n={len(ids)} dests={nd[-1]} {times[-1]:.1f}s nll {float(nll[ok].mean()):.4f} "
                f"bad {int((~ok).sum())} | {model.describe()} | {getattr(model, 'stats', '')}")
        tot_d = sum(len(np.unique(data.dest[ids])) for _, _, ids in chunks)
        tot_od = sum(len({(int(data.origin[i]), int(data.dest[i])) for i in ids}) for _, _, ids in chunks)
        per = sum(times) / sum(nd)
        log(f"[bench] {len(chunks)} chunks, {tot_d:,} (chunk, dest) and {tot_od:,} (chunk, OD) pairs; "
            f"{per:.3f}s per dest -> one epoch ~ {per * tot_d / 3600:.1f} h (dest-proportional estimate)")
        return

    if start_ep == 0 and best["epoch"] == -2:
        t0 = time.time()
        v, n, bad = evaluate_nll(model, data, 1, max_groups=a.max_chunks)
        best = {"val": v, "epoch": -1}
        save(os.path.join(rdir, "best.pt"), -1, with_opt=False)
        log(f"[start] val_NLL={v:.6f} (n={n}, skipped={bad}) -> candidate ({time.time() - t0:.0f}s) | {model.describe()}")
    early, ep, errstep = False, start_ep - 1, 0
    for ep in range(start_ep, a.epochs):
        if mid is not None and mid["epoch"] == ep:
            chunks, order, pos = mid["chunks"], mid["order"], mid["pos"]
            s, cnt, skipped, nanstep = mid["acc"]
            t0 = time.time() - mid["elapsed"]
        else:
            chunks = data.groups(0, a.batch, rng)
            order = rng.permutation(len(chunks)); pos = 0
            if a.max_chunks:
                order = order[:a.max_chunks]
            s, cnt, skipped, nanstep, t0 = 0.0, 0, 0, 0, time.time()
        mid = None
        tmid = time.time()
        for bi in range(pos, len(order)):
            di, h, ids = chunks[order[bi]]
            opt.zero_grad()
            try:
                nll = model.chunk(di, h, ids, need_grad=True, scale=1.0 / len(ids))
            except RuntimeError as e:                                # SuperLU failure after the retries in lu()
                errstep += 1
                log(f"  [error] ep {ep} step {bi + 1}: chunk of {len(ids)} trips skipped ({errstep} so far): {e}")
                if errstep > 20:
                    raise
                skipped += len(ids); continue
            ok = t.isfinite(nll) & (nll >= 0)
            if int(ok.sum()) == 0:
                skipped += len(ids); continue
            if not all(t.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                nanstep += 1; continue
            opt.step()
            s += float(nll[ok].double().sum()); cnt += int(ok.sum()); skipped += int((~ok).sum())
            if bi % max(1, len(order) // 50) == 0:
                log(f"  ep {ep} step {bi + 1}/{len(order)} train_NLL={s / max(cnt, 1):.5f} "
                    f"skipped={skipped} nanstep={nanstep} {time.time() - t0:.0f}s | {model.describe()} | {model.stats}")
            if time.time() - tmid > a.mid_every * 60 and bi + 1 < len(order):
                m = {"model": model_state(model), "opt": opt.state_dict(), "epoch": ep, "pos": bi + 1,
                     "chunks": chunks, "order": order, "acc": (s, cnt, skipped, nanstep),
                     "elapsed": time.time() - t0, "best": best}
                t.save(m, midp + ".tmp"); os.replace(midp + ".tmp", midp); tmid = time.time()
                mirror()
        tv = time.time()
        v, n, bad = evaluate_nll(model, data, 1, max_groups=a.max_chunks)
        improved = v < best["val"] - a.tol
        bad_epochs = 0 if improved else bad_epochs + 1
        if v < best["val"]:
            best = {"val": v, "epoch": ep}
            save(os.path.join(rdir, "best.pt"), ep, with_opt=False)
        save(last, ep, with_opt=True)
        if os.path.exists(midp):
            os.replace(midp, midp + f".ep{ep}.done")                 # kept (renamed), not deleted
        log(f"[epoch {ep}] train_NLL={s / max(cnt, 1):.6f} val_NLL={v:.6f} (skipped {bad}) "
            f"best={best['val']:.6f}@{best['epoch']} time={time.time() - t0:.0f}s (val {time.time() - tv:.0f}s) "
            f"| {model.describe()} | {model.stats} | lu retries {B.CSCTemplate.retries}, error steps {errstep}")
        with open(os.path.join(rdir, "history.jsonl"), "a") as fh:
            fh.write(json.dumps({"epoch": ep, "train": s / max(cnt, 1), "val": v, "val_skipped": bad,
                                 "train_skipped": skipped, "nanstep": nanstep, "time": time.time() - t0,
                                 "desc": model.describe(), "stats": {k: float(x) for k, x in model.stats.items()}})
                     + "\n")
        mirror(done_ep=ep)
        if bad_epochs >= a.patience:
            log(f"[early stop] no val improvement for {a.patience} epochs")
            early = True
            break
    log(f"[done] best val_NLL={best['val']:.6f} at epoch {best['epoch']} | "
        f"{'early stop' if early else 'epoch limit'} after epoch {ep}")
    with open(os.path.join(rdir, "DONE"), "w") as fh:
        json.dump({**best, "last_epoch": ep, "stopped": "early" if early else "limit", "max_epochs": a.epochs}, fh)
    mirror()


if __name__ == "__main__":
    main()

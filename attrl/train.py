"""
Train RL / ResDGCN-RL / Att-RL (and the Att-RL ablations) on the SF taxi data.

Batches: trajectories of one (date, hour) group (split into chunks of <= --batch), so each
optimizer step needs a single sparse LU of (I - M_t). Chunk order is shuffled every epoch.
Loss = mean NLL of the chunk; trajectories with non-finite or negative NLL are skipped
(as PD-100 _ResRLBase). --lambda-ei > 0 adds the PD-100 EI penalty lambda * sum_m ||theta_m||_F once per
optimizer step (Res-RL / ResDGCN-RL); model selection uses the val NLL alone. Best-val checkpoint is kept (the start point is a candidate too,
as PD-100 --save-best val); last.pt allows --resume after an interruption.

Examples
  python train.py --model rl --name rl --lr-sys 5e-3
  python train.py --model resrl --init-from runs/rl/best.pt --name resrl
  python train.py --model resdgcn --init-from runs/rl/best.pt --name resdgcn
  python train.py --model att --init-from runs/resdgcn/best.pt --name att_full
  python train.py --model att --hist-T 0 --init-from runs/resdgcn/best.pt --name att_notraffic
  python train.py --model att --no-fixed-graph --init-from runs/resdgcn/best.pt --name att_nostatic
"""
import argparse, json, math, os, shutil, sys, time
import numpy as np, torch as t
import rcm

HERE = os.path.dirname(os.path.abspath(__file__))


def build(args, data):
    if args.model == "rl":
        return rcm.RL(data)
    if args.model == "resdgcn":
        if getattr(args, "abg_sum3", False):        # 12-15: alpha, beta, gamma >= 0, sum 3 (old runs: key absent)
            return rcm.ResDGCNSum3(data, M=args.res_m)
        return rcm.ResDGCN(data, M=args.res_m)
    if args.model == "resrl":
        return rcm.ResRL(data, M=args.res_m)
    return rcm.AttRL(data, M=args.res_m, att_radius=args.att_radius, att_dim=args.att_dim,
                     hist_T=args.hist_T, lam=args.lam, dist_decay=args.dist_decay,
                     use_fixed=not args.no_fixed_graph, seed=args.seed)


def ei_penalty(model):
    """PD-100 _ResRLBase.theta_ei_penalty: sum_m ||theta_m||_F (eps inside the sqrt: finite gradient at 0)."""
    return sum((th.pow(2).sum() + 1e-12).sqrt() for th in model.theta_layers)


def theta_keys(model):
    """(a', a) key of every theta entry, rebuilt from the contraction buffers."""
    L = model.net.L
    k = model.net.k; a = model.net.a
    c2_q, c2_p, c2_tau = (x.numpy() for x in (model.c2_q, model.c2_p, model.c2_tau))
    c1_q, c1_tau = model.c1_q.numpy(), model.c1_tau.numpy()
    qa = np.empty(model.nQ, np.int64); qa[c1_q] = a[c1_tau]          # a' of each Q entry
    keys = np.empty(model.nP, np.int64); keys[c2_p] = qa[c2_q] * L + a[c2_tau]
    return keys


def model_state(model):
    """Learned parameters only. Buffers (index arrays, fixed graphs, embeddings: ~90% of an Att-RL
    state_dict) are rebuilt deterministically from the data when the model is constructed."""
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def load_model_state(model, sd):
    """Load a checkpoint's "model" entry (parameters only, or a full state_dict from older runs)."""
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bufs = {n for n, _ in model.named_buffers()}
    bad = [k for k in missing if k not in bufs]
    if bad or unexpected:
        raise RuntimeError(f"checkpoint does not match the model: missing {bad}, unexpected {list(unexpected)}")


def load_init(model, path, log):
    ck = t.load(path, map_location="cpu", weights_only=False)
    sd, src_keys = ck["model"], ck.get("theta_keys")
    own = model.state_dict()
    with t.no_grad():
        for nm in ("feature_weight", "raw_alpha", "raw_beta", "raw_gamma"):
            if nm in sd and nm in own:
                own[nm].copy_(sd[nm])
        if hasattr(model, "theta_layers") and src_keys is not None:
            dst = theta_keys(model)
            pos = np.searchsorted(src_keys, dst)
            pos = np.minimum(pos, len(src_keys) - 1)
            hit = src_keys[pos] == dst
            for m in range(model.M):
                nm = f"theta_layers.{m}"
                if nm in sd:
                    v = t.zeros(model.nP); v[t.tensor(hit)] = sd[nm][t.tensor(pos[hit])]
                    model.theta_layers[m].copy_(v)
            log(f"[init] theta copied for {hit.mean():.4f} of entries ({hit.sum():,}/{len(dst):,}); "
                f"source entries covered {np.isin(src_keys, dst).mean():.4f}")
    log(f"[init] from {path}: {model.describe()}")


@t.no_grad()
def evaluate_nll(model, data, split, batch=2048):
    tot, n, bad = 0.0, 0, 0
    for di, h, ids in data.groups(split, batch):
        nll = rcm.chunk_nll(model, data, di, h, ids, need_grad=False)
        ok = t.isfinite(nll) & (nll >= 0)
        tot += float(nll[ok].double().sum()); n += int(ok.sum()); bad += int((~ok).sum())
    return tot / max(n, 1), n, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["rl", "resrl", "resdgcn", "att"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--res-m", type=int, default=2)
    ap.add_argument("--att-radius", type=int, default=3)
    ap.add_argument("--att-dim", type=int, default=128)
    ap.add_argument("--hist-T", type=int, default=12, help="0 = w/o traffic information")
    ap.add_argument("--lam", type=float, default=5.0, help="fixed attention scale (gamma-init 5, gamma-fixed)")
    ap.add_argument("--dist-decay", type=float, default=1.5)
    ap.add_argument("--no-fixed-graph", action="store_true", help="w/o static graph")
    ap.add_argument("--abg-sum3", action="store_true",
                    help="ResDGCN-RL with alpha, beta, gamma >= 0 and alpha + beta + gamma = 3 (user 12-15)")
    ap.add_argument("--lambda-ei", type=float, default=0.0,
                    help="EI penalty lambda * sum_m ||theta_m||_F per optimizer step (PD-100 --lambda-ei; 0 = none)")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--lr-sys", type=float, default=1e-5)
    ap.add_argument("--lr-theta", type=float, default=1e-6)
    ap.add_argument("--lr-gate", type=float, default=1.5e-4)
    ap.add_argument("--lr-att", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--continue-from", default=None,
                    help="continue an early-stopped run from its best.pt (weights, epoch, best val; fresh optimizer) "
                         "up to --epochs; used 12-14 for the holdout ResDGCN-RL runs (no early stop, best val epoch)")
    ap.add_argument("--mirror", default=None,
                    help="copy the run's files here every --mirror-every epochs and at the end (e.g. Google Drive); "
                         "last.pt is removed from the mirror once the run is done")
    ap.add_argument("--mirror-every", type=int, default=5)
    ap.add_argument("--bench", type=int, default=0, help="time N random training steps, estimate one epoch, exit")
    a = ap.parse_args()
    t.set_num_threads(a.threads)
    # numpy/scipy ship OpenBLAS with one thread per logical CPU; two runs side by side then
    # oversubscribe the 6 cores and stall (busy-waiting BLAS threads). Cap every pool.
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
    model = build(a, data)
    log(f"model {type(model).__name__} sizes {getattr(model, 'sizes', {})} | L={data.L} T={data.nT}")
    lr = dict(sys=a.lr_sys, theta=a.lr_theta, gate=a.lr_gate, att=a.lr_att)
    opt = t.optim.Adam(model.param_groups(lr))
    log("param groups " + ", ".join(f"{g['name']}: lr={g['lr']:g} n={sum(p.numel() for p in g['params']):,}"
                                    for g in opt.param_groups))
    start_ep, best, bad_epochs = 0, {"val": math.inf, "epoch": -2}, 0
    last = os.path.join(rdir, "last.pt")
    if a.resume and os.path.exists(last):
        ck = t.load(last, map_location="cpu", weights_only=False)
        load_model_state(model, ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep, best = ck["epoch"] + 1, ck["best"]
        bad_epochs = ck.get("bad_epochs", 0)
        log(f"[resume] from epoch {ck['epoch']} | best {best} | epochs without improvement {bad_epochs}")
    elif a.continue_from:
        ck = t.load(a.continue_from, map_location="cpu", weights_only=False)
        load_model_state(model, ck["model"])
        start_ep, best, bad_epochs = ck["epoch"] + 1, dict(ck["best"]), 0
        log(f"[continue] from {a.continue_from} epoch {ck['epoch']} | best {best} | fresh optimizer")
    elif a.init_from:
        load_init(model, a.init_from, log)
    tkeys = theta_keys(model) if hasattr(model, "theta_layers") else None

    def save(path, ep, with_opt):
        """best.pt: parameters + theta_keys (for --init-from); last.pt: parameters + optimizer (for --resume)."""
        ck = {"model": model_state(model), "epoch": ep, "best": best, "bad_epochs": bad_epochs, "args": vars(a)}
        if with_opt:
            ck["opt"] = opt.state_dict()
        else:
            ck["theta_keys"] = tkeys
        t.save(ck, path)

    def mirror(final=False):
        if not a.mirror:
            return
        os.makedirs(a.mirror, exist_ok=True)
        for f in ("train.log", "history.jsonl", "best.pt", "DONE") + (() if final else ("last.pt",)):
            if os.path.exists(os.path.join(rdir, f)):
                shutil.copyfile(os.path.join(rdir, f), os.path.join(a.mirror, f))
        if final and os.path.exists(os.path.join(a.mirror, "last.pt")):
            os.remove(os.path.join(a.mirror, "last.pt"))
        log(f"[mirror] -> {a.mirror}{' (final)' if final else ''}")

    rng = np.random.default_rng(a.seed + 1000 * start_ep)
    if a.bench:
        chunks = data.groups(0, a.batch, rng)
        times = []
        for ci in rng.choice(len(chunks), min(a.bench, len(chunks)), replace=False):
            di, h, ids = chunks[ci]
            t0 = time.time(); opt.zero_grad()
            nll = rcm.chunk_nll(model, data, di, h, ids); t1 = time.time()
            ok = t.isfinite(nll) & (nll >= 0)
            (nll[ok].sum() / len(ids)).backward(); t2 = time.time(); opt.step(); model.project()
            times.append(time.time() - t0)
            log(f"[bench] n={len(ids)} fwd {t1 - t0:.2f}s bwd {t2 - t1:.2f}s nll {float(nll[ok].mean()):.4f} bad {int((~ok).sum())}")
        vch = data.groups(1, 2048); nv = min(4, len(vch)); tv0 = time.time()
        with t.no_grad():
            for ci in rng.choice(len(vch), nv, replace=False):
                rcm.chunk_nll(model, data, vch[ci][0], vch[ci][1], vch[ci][2], need_grad=False)
        tv = (time.time() - tv0) / nv * len(vch)
        st = float(np.mean(times[1:] if len(times) > 1 else times))
        log(f"[bench] threads={a.threads}: {len(chunks)} train steps x {st:.2f}s + val {tv:.0f}s "
            f"-> one epoch ~ {(len(chunks) * st + tv) / 60:.1f} min")
        try:
            import psutil; log(f"[bench] rss {psutil.Process().memory_info().rss / 1e9:.2f} GB")
        except ImportError:
            pass
        return

    if start_ep == 0 and best["epoch"] == -2:
        v, n, bad = evaluate_nll(model, data, 1)
        best = {"val": v, "epoch": -1}
        save(os.path.join(rdir, "best.pt"), -1, with_opt=False)
        log(f"[start] val_NLL={v:.6f} (n={n}, skipped={bad}) -> candidate")
    early, ep = False, start_ep - 1
    for ep in range(start_ep, a.epochs):
        model.train()
        chunks = data.groups(0, a.batch, rng)
        order = rng.permutation(len(chunks))
        s, cnt, skipped, nanstep, t0 = 0.0, 0, 0, 0, time.time()
        for bi, ci in enumerate(order):
            di, h, ids = chunks[ci]
            opt.zero_grad()
            nll = rcm.chunk_nll(model, data, di, h, ids)
            ok = t.isfinite(nll) & (nll >= 0)
            if int(ok.sum()) == 0:
                skipped += len(ids); continue
            loss = nll[ok].sum() / len(ids)
            if a.lambda_ei:
                loss = loss + a.lambda_ei * ei_penalty(model)
            loss.backward()
            if not all(t.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                nanstep += 1; continue
            opt.step(); model.project()
            s += float(nll[ok].detach().double().sum()); cnt += int(ok.sum()); skipped += int((~ok).sum())
            if bi % max(1, len(order) // 10) == 0:
                log(f"  ep {ep} step {bi + 1}/{len(order)} train_NLL={s / max(cnt, 1):.5f} "
                    f"skipped={skipped} nanstep={nanstep} {time.time() - t0:.0f}s | {model.describe()}")
        v, n, bad = evaluate_nll(model, data, 1)
        improved = v < best["val"] - a.tol
        bad_epochs = 0 if improved else bad_epochs + 1
        if v < best["val"]:
            best = {"val": v, "epoch": ep}
            save(os.path.join(rdir, "best.pt"), ep, with_opt=False)
        save(last, ep, with_opt=True)
        ei = float(ei_penalty(model)) if hasattr(model, "theta_layers") else None
        log(f"[epoch {ep}] train_NLL={s / max(cnt, 1):.6f} val_NLL={v:.6f} (skipped {bad}) "
            f"best={best['val']:.6f}@{best['epoch']} time={time.time() - t0:.0f}s | {model.describe()}"
            + (f" EI={ei:.4f} lambda*EI={a.lambda_ei * ei:.4f}" if a.lambda_ei else ""))
        with open(os.path.join(rdir, "history.jsonl"), "a") as fh:
            fh.write(json.dumps({"epoch": ep, "train": s / max(cnt, 1), "val": v, "val_skipped": bad,
                                 "train_skipped": skipped, "time": time.time() - t0, "desc": model.describe(),
                                 "ei": ei, "lambda_ei": a.lambda_ei}) + "\n")
        if bad_epochs >= a.patience:
            log(f"[early stop] no val improvement for {a.patience} epochs")
            early = True
            break
        if (ep + 1) % a.mirror_every == 0:
            mirror()
    log(f"[done] best val_NLL={best['val']:.6f} at epoch {best['epoch']} | "
        f"{'early stop' if early else 'epoch limit'} after epoch {ep}")
    with open(os.path.join(rdir, "DONE"), "w") as fh:
        json.dump({**best, "last_epoch": ep, "stopped": "early" if early else "limit", "max_epochs": a.epochs}, fh)
    mirror(final=True)


if __name__ == "__main__":
    main()

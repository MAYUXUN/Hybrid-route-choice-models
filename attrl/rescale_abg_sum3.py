"""Rescale a lambda = 0 ResDGCN-RL run to the alpha + beta + gamma = 3 parametrisation (user 12-15), no retraining.

Every layer uses x_m = S h theta_m with S = alpha ZF + beta ZSin + gamma ZSout, so (c alpha, c beta, c gamma, theta_m / c)
gives exactly the same utility. With lambda = 0 (no penalty on theta) this is the same fitted model: c = 3 / (alpha +
beta + gamma), abg_logit = (log(alpha / gamma), log(beta / gamma)) of the ResDGCNSum3 model (train.py --abg-sum3).
Not valid for lambda > 0 (the penalty on theta is not scale invariant): those runs are retrained.

Writes runs/<prefix>/s3_<run>/best.pt (args abg_sum3 = True) + RESCALED_FROM; the source run is not changed.
Run from attrl/:  python rescale_abg_sum3.py --runs resdgcn resdgcn_m1 resdgcn_m3 resdgcn_m4 resdgcn_m5
"""
import argparse, json, math, os, shutil, time
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="city_neatfix5b")
ap.add_argument("--runs", nargs="+", required=True)
a = ap.parse_args()
for run in a.runs:
    src, dst = (os.path.join(HERE, "runs", a.prefix, r) for r in (run, f"s3_{run}"))
    if os.path.exists(dst):
        print(f"{dst} exists -> skipped"); continue
    ck = t.load(os.path.join(src, "best.pt"), map_location="cpu", weights_only=False)
    assert float(ck["args"].get("lambda_ei", 0.0) or 0.0) == 0.0, f"{run}: lambda > 0, rescaling is not exact"
    sd = dict(ck["model"])
    al, be, ga = (float(sd.pop(k)) for k in ("raw_alpha", "raw_beta", "raw_gamma"))
    assert min(al, be, ga) > 0, f"{run}: alpha/beta/gamma must be > 0 ({al}, {be}, {ga})"
    c = 3.0 / (al + be + ga)
    sd["abg_logit"] = t.tensor([math.log(al / ga), math.log(be / ga)], dtype=sd["feature_weight"].dtype)
    for k in list(sd):
        if k.startswith("theta_layers."):
            sd[k] = sd[k] / c
    ck2 = dict(ck, model=sd, args=dict(ck["args"], abg_sum3=True, name=f"{a.prefix}/s3_{run}"))
    os.makedirs(dst)
    t.save(ck2, os.path.join(dst, "best.pt"))
    for f in ("history.jsonl", "train.log", "DONE"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
    note = dict(source=f"runs/{a.prefix}/{run}/best.pt", epoch=ck["epoch"], c=c, abg_before=[al, be, ga],
                abg_after=[c * al, c * be, c * ga], time=time.strftime("%Y-%m-%d %H:%M"),
                why="user 12-15: lambda = 0 runs rescaled exactly to alpha + beta + gamma = 3 instead of retraining")
    json.dump(note, open(os.path.join(dst, "RESCALED_FROM"), "w"), indent=1)
    print(f"{run}: abg {al:.3f} {be:.3f} {ga:.3f} -> {c * al:.3f} {c * be:.3f} {c * ga:.3f} (c = {c:.4f}) -> {dst}")

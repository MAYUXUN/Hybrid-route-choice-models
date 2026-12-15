"""Holdout splits of the fix5c dataset, following the user's PD-100 scripts (ref_pd100/prepare_split_temporal.py,
ref_pd100/prepare_split_destination.py), on all 166,871 trips of data_city_neatfix5c (train + val + test of the date
split pooled; every trip already has >= 3 links, PD-100 MIN_LINKS).

  th     temporal:     train = departure hour < 12; val / test = hour >= 12, shuffled (seed 42), first / second half
  thr    temporal, reversed (user 2026-12-09): train = hour >= 12; val / test = hour < 12, same rule
  dh<s>  destination:  destination = last link; unique destinations in value_counts order, shuffled with
                       random.Random(s); greedily assigned by cumulative trip count: < 70 % -> train, < 90 % -> val,
                       rest -> test (destination sets disjoint). s = 42, 1, 2, 3, 4 (user: 5 draws)

Each split becomes a dataset directory data_city_neatfix5c_<tag>: net.npz, feats.npz, links.csv, line_emb.npz are
hard links to data_city_neatfix5c (identical files, no extra space); trajs.npz is the same file with the 'split'
array replaced (0 train / 1 val / 2 test); prep_info.json gets a 'holdout' entry. The date split is not touched.
Run:  python make_holdout_splits.py [--net fix5d --seeds 42 1]       -> prints counts and the checks
"""
import argparse, json, os, random, shutil
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NET = "fix5c"                                       # --net: dataset data_city_neat<net>
SRC = os.path.join(HERE, f"data_city_neat{NET}")
LINKED = ["net.npz", "feats.npz", "links.csv", "line_emb.npz"]


def temporal(hour, train_mask, seed=42):
    split = np.full(len(hour), -1, np.int8)
    split[train_mask] = 0
    pool = np.flatnonzero(~train_mask)
    pool = pool[np.random.default_rng(seed).permutation(len(pool))]
    half = len(pool) // 2
    split[pool[:half]] = 1
    split[pool[half:]] = 2
    return split


def destination(dest, seed, ratio=(0.7, 0.2, 0.1)):
    counts = pd.Series(dest).value_counts()
    dests = counts.index.tolist()
    random.Random(seed).shuffle(dests)
    total = len(dest)
    t_train, t_val = ratio[0] * total, (ratio[0] + ratio[1]) * total
    lab, cum = {}, 0
    for d in dests:
        lab[d] = 0 if cum < t_train else (1 if cum < t_val else 2)
        cum += counts[d]
    split = np.array([lab[d] for d in dest], np.int8)
    sets = [set(np.unique(dest[split == s])) for s in range(3)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]), "destination sets overlap"
    return split


def write(tag, split, desc, z, info):
    out = os.path.join(HERE, f"data_city_neat{NET}_{tag}")
    os.makedirs(out, exist_ok=True)
    for f in LINKED:
        dst = os.path.join(out, f)
        if not os.path.exists(dst):
            os.link(os.path.join(SRC, f), dst)
    arrs = {k: z[k] for k in z.files}
    assert (split >= 0).all()
    arrs["split"] = split
    np.savez_compressed(os.path.join(out, "trajs.npz"), **arrs)
    inf = dict(info)
    inf["holdout"] = dict(tag=tag, rule=desc, split_trips={nm: int((split == s).sum()) for s, nm in
                                                           enumerate(("train", "val", "test"))},
                          source=f"data_city_neat{NET} (date split pooled)")
    json.dump(inf, open(os.path.join(out, "prep_info.json"), "w"), indent=1)
    return out


def main():
    global NET, SRC
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="fix5c")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4], help="destination-holdout seeds")
    a = ap.parse_args()
    NET, SRC = a.net, os.path.join(HERE, f"data_city_neat{a.net}")
    z = np.load(os.path.join(SRC, "trajs.npz"), allow_pickle=True)
    info = json.load(open(os.path.join(SRC, "prep_info.json")))
    off, seq, hour = z["off"], z["seq"], z["hour"].astype(int)
    n = len(hour)
    nlinks = np.diff(off)
    assert nlinks.min() >= 3, "a trip with < 3 links"
    dest = seq[off[1:] - 1].astype(np.int64)
    rows = []
    specs = [("th", temporal(hour, hour < 12), "train hour < 12; val/test hour >= 12 shuffled (seed 42) 50/50"),
             ("thr", temporal(hour, hour >= 12), "train hour >= 12; val/test hour < 12 shuffled (seed 42) 50/50")]
    for s in a.seeds:
        specs.append((f"dh{s}", destination(dest, s), f"destinations shuffled with random.Random({s}); "
                                                      "greedy 70/20/10 by trip count; disjoint destination sets"))
    for tag, split, desc in specs:
        out = write(tag, split, desc, z, info)
        r = dict(tag=tag, n=n)
        for s, nm in enumerate(("train", "val", "test")):
            m = split == s
            r[nm] = int(m.sum()); r[nm + "_dest"] = len(np.unique(dest[m]))
            r[nm + "_hours"] = f"{hour[m].min()}-{hour[m].max()}"
        if tag.startswith("dh"):
            tr = set(np.unique(dest[split == 0]))
            r["test_dest_in_train"] = int(np.isin(dest[split == 2], list(tr)).sum())
        rows.append(r)
        z2 = np.load(os.path.join(out, "trajs.npz"), allow_pickle=True)
        assert all(np.array_equal(z2[k], z[k]) for k in z.files if k != "split")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

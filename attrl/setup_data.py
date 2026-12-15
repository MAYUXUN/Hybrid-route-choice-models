"""Rebuild the data folders after cloning (GitHub limits single files to 100 MB).

1. data_city_neatfix5b/feats.npz is stored as two parts (travel time TT, speed SPD); this joins them.
2. The holdout folders (data_city_neatfix5b_th, data_city_neatfix5b_dh42) contain only their own trajectory
   split (trajs.npz, prep_info.json); the network and link features are the same as in the main folder and are copied.

Run once from attrl/:  python setup_data.py
"""
import os, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "data_city_neatfix5b")
feats = os.path.join(MAIN, "feats.npz")
if not os.path.exists(feats):
    p1 = np.load(os.path.join(MAIN, "feats_part1_TT.npz"))
    p2 = np.load(os.path.join(MAIN, "feats_part2_SPD.npz"))
    np.savez_compressed(feats, **{k: p1[k] for k in p1.files}, SPD=p2["SPD"])
    print("wrote", feats)
for split in ("th", "dh42"):
    d = os.path.join(HERE, f"data_city_neatfix5b_{split}")
    for f in ("feats.npz", "line_emb.npz", "links.csv", "net.npz"):
        if not os.path.exists(os.path.join(d, f)):
            shutil.copy2(os.path.join(MAIN, f), os.path.join(d, f))
    print("ready:", d)

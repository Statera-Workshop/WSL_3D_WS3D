"""prep_p4det.py - KITTI object LiDAR + 3D boxes -> data/p4_det.npz (semi-supervised 3D detection). CPU.

    python p4/prep_p4det.py [--train 3000 --val 800]
Points as in prep_p4pts.py (x 0..51.2, y -25.6..25.6, z -3..1 m, 16384 per scan, cm). Boxes in the velodyne frame, padded to 40:
[class, x, y, z centre, length, width, height, yaw]; classes 0 vehicle (Car, Van), 1 pedestrian, 2 cyclist; -1 = padding. Boxes with
fewer than 5 points in the scan are dropped.
"""
import argparse
import sys

import numpy as np

from p4common import DATA, DS, make_run
from prep_p4pts import calib

CLS = {"Car": 0, "Van": 0, "Pedestrian": 1, "Cyclist": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=800)
    a = ap.parse_args()
    run = make_run("prep_p4det", "PREP", "prep", 120)
    root, sets = DS / "KITTI_Object" / "training", DS / "KITTI_5k" / "ImageSets"
    rng, out, nb = np.random.default_rng(777), {}, 0
    for split, n in (("train", a.train), ("val", a.val)):
        X, B = [], []
        for i in (sets / f"{split}.txt").read_text().split()[:n]:
            f = [root / d / f"{i}.{e}" for d, e in (("velodyne", "bin"), ("calib", "txt"), ("label_2", "txt"))]
            if not all(p.exists() for p in f):
                continue
            p = np.fromfile(f[0], np.float32).reshape(-1, 4)[:, :3]
            p = p[(p[:, 0] > 0) & (p[:, 0] < 51.2) & (np.abs(p[:, 1]) < 25.6) & (p[:, 2] > -3) & (p[:, 2] < 1)]
            if len(p) < 2000:
                continue
            inv, b, k = np.linalg.inv(calib(f[1])), np.full((40, 8), -1, np.float32), 0
            for line in f[2].read_text().splitlines():
                q = line.split()
                if not q or q[0] not in CLS or k == 40:
                    continue
                h, w, l_, x, y, z, ry = (float(v) for v in q[8:15])
                c = (inv @ np.array([x, y - h / 2, z, 1]))[:3]
                yaw = -ry - np.pi / 2
                if not (0 < c[0] < 51.2 and abs(c[1]) < 25.6):
                    continue
                d = p - c
                u, v = np.cos(yaw) * d[:, 0] + np.sin(yaw) * d[:, 1], -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]
                if ((np.abs(u) < l_ / 2) & (np.abs(v) < w / 2) & (np.abs(d[:, 2]) < h / 2)).sum() < 5:
                    continue
                b[k] = [CLS[q[0]], *c, l_, w, h, yaw]
                k += 1
            nb += k
            X.append(np.round(p[rng.choice(len(p), 16384, replace=len(p) < 16384)] * 100).astype(np.int16))
            B.append(b)
        if not X:
            sys.exit(f"STOP: no usable {split} frames under {root}")
        out[f"x_{split}"], out[f"b_{split}"] = np.stack(X), np.stack(B)
    np.savez(DATA / "p4_det.npz", **out)
    run.finish("pass", "written", "scans", sum(len(out[k]) for k in ("x_train", "x_val")), notes=f"{nb} boxes")
    print("PREP_P4DET: OK", nb, "boxes")


if __name__ == "__main__":
    main()

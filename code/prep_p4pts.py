"""prep_p4pts.py - KITTI object LiDAR -> data/p4_obj.npz (object crops) and data/p4_scene.npz (whole scans). CPU.

    python p4/prep_p4pts.py [--train 3000 --val 800]
Frames: KITTI_5k train / val lists. Object crops: points inside the labelled 3D box (>= 64 points), centred, scaled to
the unit sphere, 1024 points (resampled); classes Car, Van, Truck, Pedestrian, Cyclist, at most 5000 per class.
Scenes: points with x 0..51.2, y -25.6..25.6, z -3..1 m (velodyne frame), 16384 per scan (cm, int16), labelled
0 background, 1 car / van / truck, 2 pedestrian, 3 cyclist by the 3D boxes.
"""
import argparse
import sys

import numpy as np

from p4common import DATA, DS, make_run

CLS = ["Car", "Van", "Truck", "Pedestrian", "Cyclist"]
SEG = [1, 1, 1, 2, 3]


def calib(p):
    c = {}
    for line in p.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            c[k.strip()] = np.array([float(x) for x in v.split()])
    R0, Tr = np.eye(4), np.eye(4)
    R0[:3, :3] = c["R0_rect"].reshape(3, 3)
    Tr[:3] = c["Tr_velo_to_cam"].reshape(3, 4)
    return R0 @ Tr


def frame(root, i):
    """xyz in the velodyne frame, and [(class index, mask, box-frame points)]"""
    pts = np.fromfile(root / "velodyne" / f"{i}.bin", np.float32).reshape(-1, 4)[:, :3]
    cam = (calib(root / "calib" / f"{i}.txt") @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
    objs = []
    for line in (root / "label_2" / f"{i}.txt").read_text().splitlines():
        p = line.split()
        if not p or p[0] not in CLS:
            continue
        h, w, l_, x, y, z, ry = (float(v) for v in p[8:15])
        d = cam - np.array([x, y, z])
        c, s = np.cos(ry), np.sin(ry)
        bx, bz = c * d[:, 0] - s * d[:, 2], s * d[:, 0] + c * d[:, 2]
        m = (np.abs(bx) <= l_ / 2) & (np.abs(bz) <= w / 2) & (d[:, 1] <= 0) & (d[:, 1] >= -h)
        objs.append((CLS.index(p[0]), m, np.c_[bx, bz, -d[:, 1] - h / 2][m]))
    return pts, objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=800)
    a = ap.parse_args()
    run = make_run("prep_p4pts", "PREP", "prep", 120)
    root, sets = DS / "KITTI_Object" / "training", DS / "KITTI_5k" / "ImageSets"
    rng = np.random.default_rng(777)
    ob, sc = {}, {}
    for split, n in (("train", a.train), ("val", a.val)):
        ids = (sets / f"{split}.txt").read_text().split()[:n]
        O, L, S, Y, cnt = [], [], [], [], np.zeros(len(CLS), int)
        for i in ids:
            if not all((root / d / f"{i}.{e}").exists() for d, e in (("velodyne", "bin"), ("calib", "txt"), ("label_2", "txt"))):
                continue
            pts, objs = frame(root, i)
            lab = np.zeros(len(pts), np.uint8)
            for c, m, q in objs:
                lab[m] = SEG[c]
                if len(q) >= 64 and cnt[c] < 5000:
                    q = q[rng.choice(len(q), 1024, replace=len(q) < 1024)]
                    q = q - q.mean(0)
                    O.append((q / np.linalg.norm(q, axis=1).max()).astype(np.float32))
                    L.append(c)
                    cnt[c] += 1
            k = np.where((pts[:, 0] > 0) & (pts[:, 0] < 51.2) & (np.abs(pts[:, 1]) < 25.6) & (pts[:, 2] > -3) & (pts[:, 2] < 1))[0]
            if len(k) < 2000:
                continue
            k = rng.choice(k, 16384, replace=len(k) < 16384)
            S.append(np.round(pts[k] * 100).astype(np.int16))
            Y.append(lab[k])
        if not S or not O:
            sys.exit(f"STOP: no usable {split} frames under {root}")
        ob[f"x_{split}"], ob[f"y_{split}"] = np.stack(O), np.array(L)
        sc[f"x_{split}"], sc[f"y_{split}"] = np.stack(S), np.stack(Y)
        print(split, "objects per class", dict(zip(CLS, cnt.tolist())), "scans", len(S))
    np.savez(DATA / "p4_obj.npz", **ob)
    np.savez(DATA / "p4_scene.npz", **sc)
    run.finish("pass", "written", "scans", len(sc["x_train"]) + len(sc["x_val"]), notes=f"{len(ob['x_train'])} train objects")
    print("PREP_P4PTS: OK")


if __name__ == "__main__":
    main()

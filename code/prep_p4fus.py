"""prep_p4fus.py - KITTI object: image + LiDAR + projection + 3D / 2D boxes -> data/p4_fus.npz (camera-LiDAR jobs). CPU.

    python p4/prep_p4fus.py [--train 3000 --val 800]
Points and boxes as in prep_p4det.py (x 0..51.2, y -25.6..25.6, z -3..1 m, 16384 per scan, cm; boxes padded to 40, class -1 = padding).
Image: left colour camera resized to 128 x 416. P: 3 x 4 matrix, velodyne metres -> (u w, v w, w) with u, v in [-1, 1] over the image.
b2: the labelled 2D box of every 3D box, u1 v1 u2 v2 in [-1, 1].
"""
import argparse
import sys

import numpy as np

from p4common import DATA, DS, make_run
from prep_p4det import CLS
from prep_p4pts import calib

H, W = 128, 416


def proj(path, w, h):
    for line in path.read_text().splitlines():
        if line.startswith("P2:"):
            p2 = np.array([float(v) for v in line.split(":", 1)[1].split()]).reshape(3, 4)
    n = np.array([[2 / w, 0, -1], [0, 2 / h, -1], [0, 0, 1.0]])
    return n @ p2 @ calib(path)


def main():
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=800)
    a = ap.parse_args()
    run = make_run("prep_p4fus", "PREP", "prep", 120)
    root, sets = DS / "KITTI_Object" / "training", DS / "KITTI_5k" / "ImageSets"
    rng, out, nb = np.random.default_rng(777), {}, 0
    for split, n in (("train", a.train), ("val", a.val)):
        o = {k: [] for k in "xbipq"}
        for i in (sets / f"{split}.txt").read_text().split()[:n]:
            f = [root / d / f"{i}.{e}" for d, e in (("velodyne", "bin"), ("calib", "txt"), ("label_2", "txt"), ("image_2", "png"))]
            if not all(p.exists() for p in f):
                continue
            p = np.fromfile(f[0], np.float32).reshape(-1, 4)[:, :3]
            p = p[(p[:, 0] > 0) & (p[:, 0] < 51.2) & (np.abs(p[:, 1]) < 25.6) & (p[:, 2] > -3) & (p[:, 2] < 1)]
            if len(p) < 2000:
                continue
            im = Image.open(f[3]).convert("RGB")
            w0, h0 = im.size
            inv, b, q2, k = np.linalg.inv(calib(f[1])), np.full((40, 8), -1, np.float32), np.zeros((40, 4), np.float32), 0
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
                q2[k] = np.array([float(v) for v in q[4:8]]) * np.array([2 / w0, 2 / h0] * 2) - 1
                k += 1
            nb += k
            o["x"].append(np.round(p[rng.choice(len(p), 16384, replace=len(p) < 16384)] * 100).astype(np.int16))
            o["b"].append(b)
            o["i"].append(np.asarray(im.resize((W, H), Image.BILINEAR)).transpose(2, 0, 1))
            o["p"].append(proj(f[1], w0, h0).astype(np.float32))
            o["q"].append(q2)
        if not o["x"]:
            sys.exit(f"STOP: no usable {split} frames under {root}")
        for k, name in zip("xbipq", ("x", "b", "img", "P", "b2")):
            out[f"{name}_{split}"] = np.stack(o[k])
    # check of the projection: the centre of a 3D box has to fall into its 2D box
    b, P, q = out["b_train"], out["P_train"], out["b2_train"]
    c = np.einsum("nij,nkj->nki", P, np.concatenate([b[..., 1:4], np.ones_like(b[..., :1])], -1))
    u, v, ok = c[..., 0] / c[..., 2], c[..., 1] / c[..., 2], b[..., 0] >= 0
    ins = (u > q[..., 0] - 0.05) & (u < q[..., 2] + 0.05) & (v > q[..., 1] - 0.1) & (v < q[..., 3] + 0.1)
    r = float(ins[ok].mean())
    if r < 0.85:
        sys.exit(f"STOP: only {r:.2f} of the box centres project into their 2D box")
    np.savez(DATA / "p4_fus.npz", **out)
    run.finish("pass", "written", "scans", len(out["x_train"]) + len(out["x_val"]), notes=f"{nb} boxes; centre in 2D box {r:.3f}")
    print("PREP_P4FUS: OK", nb, "boxes, centre in 2D box", round(r, 3))


if __name__ == "__main__":
    main()

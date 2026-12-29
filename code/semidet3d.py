"""semidet3d.py - semi-supervised LiDAR 3D detection, first-pass check (S-train).

    python p4/semidet3d.py --model iou_match      # iou_match hssda proficient_teachers dds3d unbiased_teacher_3d
Data: data/p4_det.npz (KITTI object scans, prep_p4det.py); a fixed 10 % of the train scans is labelled. Detector: pillar encoder
(0.2 m) + 2D CNN + centre heatmap head at 0.4 m (offset, height, size, yaw, quality), written here in plain PyTorch.
Metric: mAP over vehicle / pedestrian / cyclist, a detection is correct within 1 m of the box centre in the ground plane (nuScenes-style
matching, not the KITTI IoU protocol). Reference: the same detector and number of steps on the labelled 10 % only.
Pass: loss decreased and mAP above the reference. All methods share an EMA teacher (0.999) after a burn-in of 1/3 of the steps.
Compact re-implementations of the main idea of each paper on this detector, not the authors' code.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed

NOTES = {
    "iou_match": "3DIoUMatch (Wang et al. 2021): pseudo boxes filtered by class score and by a predicted localisation quality, the lower "
                 "half by quality dropped. Workshop: quality = exp(-centre error) instead of 3D IoU",
    "hssda": "HSSDA (Liu et al. 2023): two dynamic thresholds; high boxes supervise, ambiguous boxes supervise with their score as weight, "
             "their surroundings are not used as background; strong view = shuffled ground patches",
    "proficient_teachers": "Proficient Teachers (Yin et al. 2022): teacher predictions of flipped views merged by averaging, boxes "
                           "re-weighted by their score instead of a threshold",
    "dds3d": "DDS3D (Li et al. 2023): dense pseudo labels, the whole teacher heatmap supervises the student without suppression, with "
             "a threshold that rises during training",
    "unbiased_teacher_3d": "Unbiased Teacher (Liu et al. 2021) applied to 3D detection: fixed threshold, focal classification loss on "
                           "pseudo labels, no unsupervised regression loss",
}
NC, S, CELL = 3, 128, 0.4


class Det(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.pt = nn.Sequential(nn.Linear(6, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU())

        def b(i, o, s=1): return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))  # noqa: E704,E501
        self.d1 = nn.Sequential(b(64, c, 2), b(c, c), b(c, c))
        self.d2 = nn.Sequential(b(c, 2 * c, 2), b(2 * c, 2 * c), b(2 * c, 2 * c), b(2 * c, 2 * c))
        self.d3 = nn.Sequential(b(2 * c, 4 * c, 2), b(4 * c, 4 * c), b(4 * c, 4 * c), b(4 * c, 4 * c))
        self.f = b(7 * c, 128)
        self.hm, self.rg = nn.Sequential(b(128, 64), nn.Conv2d(64, NC, 1)), nn.Sequential(b(128, 64), nn.Conv2d(64, 9, 1))
        nn.init.constant_(self.hm[-1].bias, -4.0)

    def forward(self, p):
        """p [B N 3] m, NaN-free; points outside the range are ignored -> heatmap logits, regression [B 9 128 128]"""
        B, G = len(p), 256
        ix, iy = (p[..., 0] / 0.2).floor().long(), ((p[..., 1] + 25.6) / 0.2).floor().long()
        ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
        k = (torch.arange(B, device=p.device)[:, None] * G * G + ix * G + iy)[ok]
        q = p[ok]
        f = torch.cat([q / torch.tensor([51.2, 25.6, 3.0], device=p.device), q[:, :1] / 0.2 - ix[ok][:, None],
                       (q[:, 1:2] + 25.6) / 0.2 - iy[ok][:, None], q[:, 2:] + 1.7], 1)
        h = self.pt(f).float()
        g = torch.zeros(B * G * G, 64, device=p.device).scatter_reduce(0, k[:, None].expand_as(h), h, "amax", include_self=True)
        x = self.d1(g.view(B, G, G, 64).permute(0, 3, 1, 2))
        y = self.d2(x)
        z = self.d3(y)
        up = lambda t: F.interpolate(t, size=(S, S), mode="bilinear", align_corners=False)                  # noqa: E731
        h = self.f(torch.cat([x, up(y), up(z)], 1))
        return self.hm(h).float(), self.rg(h).float()


def target(b, w):
    """b [B M 8] boxes, w [B M] weights -> heatmap target, index, regression target, valid"""
    B, M, _ = b.shape
    ok = b[..., 0] >= 0
    cx, cy = b[..., 1] / CELL, (b[..., 2] + 25.6) / CELL
    ok = ok & (cx >= 0) & (cx < S) & (cy >= 0) & (cy < S)
    ix, iy = cx.long().clamp(0, S - 1), cy.long().clamp(0, S - 1)
    g = torch.arange(S, device=b.device).float()
    sig = (b[..., 4].clamp_min(0.5) / CELL / 5).clamp_min(0.8)
    e = torch.exp(-(((g[None, None] - ix[..., None]) ** 2)[..., None] + ((g[None, None] - iy[..., None]) ** 2)[..., None, :])
                  / (2 * sig ** 2)[..., None, None]) * ok[..., None, None]
    hm = torch.zeros(B, NC, S, S, device=b.device)
    for c in range(NC):
        hm[:, c] = (e * (b[..., 0] == c)[..., None, None]).amax(1)
    r = torch.stack([cx - ix, cy - iy, b[..., 3] + 1, b[..., 4].clamp_min(0.1).log(), b[..., 5].clamp_min(0.1).log(),
                     b[..., 6].clamp_min(0.1).log(), torch.sin(b[..., 7]), torch.cos(b[..., 7])], -1)
    return hm, ix * S + iy, r, ok.float() * w


def focal(lo, hm, w=None):
    p = torch.sigmoid(lo).clamp(1e-4, 1 - 1e-4)
    pos = (hm > 0.999).float()
    l_ = -(pos * (1 - p) ** 2 * p.log() + (1 - pos) * (1 - hm) ** 4 * p ** 2 * (1 - p).log())
    return ((l_ if w is None else l_ * w).sum()) / pos.sum().clamp_min(1)


def reg_loss(rg, idx, r, w):
    o = rg.flatten(2).transpose(1, 2).gather(1, idx[..., None].expand(-1, -1, 9))
    n = w.sum().clamp_min(1)
    l_ = (F.smooth_l1_loss(o[..., :8], r, reduction="none").sum(-1) * w).sum() / n
    ql = torch.exp(-(o[..., :3] - r[..., :3]).detach().abs().sum(-1) * CELL * 2)                            # localisation quality
    return l_ + (F.binary_cross_entropy_with_logits(o[..., 8], ql, reduction="none") * w).sum() / n


def sup(net, x, b, w=None):
    w = torch.ones(b.shape[:2], device=b.device) if w is None else w
    lo, rg = net(x)
    hm, i, r, ww = target(b, w)
    return focal(lo, hm) + reg_loss(rg, i, r, ww)


def decode(hm, rg, k=40):
    """probability heatmap + regression -> boxes [B k 8], scores, quality (local maxima 3 x 3)"""
    B = len(hm)
    hm = hm * (F.max_pool2d(hm, 3, 1, 1) == hm)
    sc, i = hm.flatten(1).topk(k)
    c, j = i // (S * S), i % (S * S)
    o = rg.flatten(2).transpose(1, 2).gather(1, j[..., None].expand(-1, -1, 9))
    x, y = (j // S + o[..., 0]) * CELL, (j % S + o[..., 1]) * CELL - 25.6
    b = torch.stack([c.float(), x, y, o[..., 2] - 1, *(o[..., n].clamp(-3, 3).exp() for n in (3, 4, 5)),
                     torch.atan2(o[..., 6], o[..., 7])], -1)
    return b.view(B, k, 8), sc, torch.sigmoid(o[..., 8])


def move(p, b, a, s, f):
    """rotate (rad) about the sensor, scale, flip y; points and boxes"""
    c, d = a.cos(), a.sin()
    R = torch.stack([c, d, -d, c], 1).view(-1, 2, 2)                                                        # row vectors
    fl = torch.stack([torch.ones_like(f), f], 1)[:, None]
    q = torch.cat([(p[..., :2] @ R) * fl, p[..., 2:]], -1) * s[:, None, None]
    z = b.clone()
    z[..., 1:3], z[..., 3:7] = (b[..., 1:3] @ R) * fl * s[:, None, None], b[..., 3:7] * s[:, None, None]
    z[..., 7] = (b[..., 7] + a[:, None]) * f[:, None]
    z[..., 0] = b[..., 0]
    return q, z


def aug(p, b, strong=False):
    n, u = len(p), lambda lo, hi: torch.empty(len(p), device=p.device).uniform_(lo, hi)
    q, z = move(p, b, u(-0.4, 0.4), u(0.95, 1.05), torch.where(torch.rand(n, device=p.device) < 0.5, -1.0, 1.0))
    if strong:
        q = torch.where((torch.rand(q.shape[:2], device=p.device) < 0.2)[..., None], torch.full_like(q, -99.0), q)      # point dropout
    return q, z


def shuffle_patches(p, b):
    """swap the two halves of the scan along y (HSSDA: ground patches in another order); boxes on the seam are dropped"""
    hi = p[..., 1] >= 0
    q = p.clone()
    q[..., 1] = torch.where(hi, p[..., 1] - 25.6, p[..., 1] + 25.6)
    z = b.clone()
    z[..., 2] = torch.where(b[..., 2] >= 0, b[..., 2] - 25.6, b[..., 2] + 25.6)
    r = b[..., 4] / 2
    z[..., 0] = torch.where((b[..., 2].abs() < r) | (b[..., 2].abs() > 25.6 - r), torch.full_like(r, -1.0), b[..., 0])
    return q, z


def pseudo(m, tea, p, t):
    """teacher -> pseudo boxes, weights, soft heatmap (or None), ignore boxes; t = training progress 0..1"""
    lo, rg = tea(p)
    hm = torch.sigmoid(lo)
    if m == "proficient_teachers":
        l2, r2 = tea(p * torch.tensor([1.0, -1.0, 1.0], device=p.device))
        l2, r2 = l2.flip(-1), r2.flip(-1).clone()
        r2[:, 1], r2[:, 6] = 1 - r2[:, 1], -r2[:, 6]
        hm, rg = (hm + torch.sigmoid(l2)) / 2, (rg + r2) / 2
    b, s, q = decode(hm, rg)
    none = torch.full_like(b[..., 0], -1.0)
    keep, w, ign = s > 0.3, torch.ones_like(s), None
    if m == "iou_match":
        keep = keep & (q > 0.3)
        med = torch.stack([v[k].median() if k.any() else v.new_tensor(0.0) for v, k in zip(q, keep)])
        keep = keep & (q >= med[:, None])
    elif m == "hssda":
        k = s > 0.1
        hi = torch.quantile(s[k], 0.75).clamp(0.3, 0.7) if k.sum() > 4 else s.new_tensor(0.4)
        lo_ = (hi * 0.5).clamp_min(0.15)
        keep, w = s > lo_, torch.where(s > hi, torch.ones_like(s), s)
        ign = torch.cat([torch.where((s > 0.08) & (s <= hi), b[..., 0], none)[..., None], b[..., 1:]], -1)
    elif m == "proficient_teachers":
        keep, w = s > 0.1, s
    elif m == "dds3d":
        keep = s > 0.1 + 0.25 * t
    b = torch.cat([torch.where(keep, b[..., 0], none)[..., None], b[..., 1:]], -1)
    return b, w * keep, hm if m == "dds3d" else None, ign


def evaluate(net, d, amp):
    """mAP, centre distance < 1 m"""
    net.eval()
    D, ng = [[] for _ in range(NC)], np.zeros(NC)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for i in range(0, len(d["x_val"]), 16):
            lo, rg = net(d["x_val"][i:i + 16].float() / 100)
            b, s, _ = decode(torch.sigmoid(lo), rg)
            for bb, ss, g in zip(b.float().cpu().numpy(), s.float().cpu().numpy(), d["b_val"][i:i + 16].cpu().numpy()):
                for c in range(NC):
                    gt = g[g[:, 0] == c][:, 1:3]
                    ng[c] += len(gt)
                    used = np.zeros(len(gt), bool)
                    for x, y in sorted(((v, u[1:3]) for v, u in zip(ss, bb) if u[0] == c and v > 0.02), key=lambda t: -t[0]):
                        r = np.where(used, 9, np.hypot(*(gt - y).T)) if len(gt) else np.array([9.0])
                        tp = r.min() < 1.0
                        if tp:
                            used[r.argmin()] = True
                        D[c].append((x, tp))
    net.train()
    ap = []
    for c in range(NC):
        if not ng[c]:
            continue
        if not D[c]:
            ap.append(0.0)
            continue
        t = np.array([v for _, v in sorted(D[c], key=lambda t: -t[0])], float)
        rc, pr = np.cumsum(t) / ng[c], np.cumsum(t) / np.arange(1, len(t) + 1)
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        ap.append(float(np.sum(np.diff(np.r_[0, rc]) * pr)))
    return float(np.mean(ap)), [round(v, 3) for v in ap]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["iou_match", "hssda", "proficient_teachers", "dds3d", "unbiased_teacher_3d"])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=240)
    a = ap.parse_args()
    run = make_run(f"semi3d_{a.model}", "P4_SEMI3D", "S-train", a.max_min)
    m = a.model

    def go():
        s = seed()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp = dev.type == "cuda"
        z = np.load(DATA / "p4_det.npz")
        d = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
        n = len(d["x_train"])
        lab = np.random.default_rng(777).choice(n, max(2, n // 10), replace=False)
        unl = np.setdiff1d(np.arange(n), lab)

        def fit(semi, key):
            torch.manual_seed(s)
            rng = np.random.default_rng(s)
            net, tea = Det().to(dev), None
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps + 1, pct_start=0.1)
            get = lambda pool: torch.from_numpy(rng.choice(pool, a.bs)).to(dev)                                     # noqa: E731
            burn, cnt, unsup = a.steps // 3, 0, 0.0
            for step in range(a.steps):
                i = get(lab)
                x, b = aug(d["x_train"][i].float() / 100, d["b_train"][i])
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    ls = sup(net, x, b)
                    loss = ls
                    if semi and step >= burn:
                        if tea is None:
                            tea = copy.deepcopy(net).eval().requires_grad_(False)
                        xu = d["x_train"][get(unl)].float() / 100
                        with torch.no_grad():
                            pb, w, soft, ign = pseudo(m, tea, xu, (step - burn) / max(1, a.steps - burn))
                        cnt += int((pb[..., 0] >= 0).sum())
                        if m == "hssda":
                            xs, both = shuffle_patches(xu, torch.cat([pb, ign], 1))
                            xs, both = aug(xs, both, True)
                            pb, ign = both[:, :40], both[:, 40:]
                        elif soft is None:
                            xs, pb = aug(xu, pb, True)
                        else:                                                          # dense labels: the grid must stay aligned
                            xs = torch.where((torch.rand(xu.shape[:2], device=dev) < 0.2)[..., None], torch.full_like(xu, -99.0), xu)
                        lo, rg = net(xs)
                        hm, idx, r, ww = target(pb, w)
                        if soft is not None:
                            lu = F.binary_cross_entropy_with_logits(lo, soft, reduction="none") * (torch.sigmoid(lo) - soft).abs() ** 2
                            lu = lu.sum() / soft.sum().clamp_min(1) + reg_loss(rg, idx, r, ww)
                        else:
                            mask = None
                            if ign is not None:
                                mask = 1 - (target(ign, torch.ones_like(ign[..., 0]))[0] > 0.1).float() * (hm < 0.999)
                            lu = focal(lo, hm, mask)
                            if m != "unbiased_teacher_3d":
                                lu = lu + reg_loss(rg, idx, r, ww)
                        loss, unsup = ls + lu, lu.item()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10)
                opt.step()
                sch.step()
                if tea is not None:
                    with torch.no_grad():
                        for t, q in zip(tea.state_dict().values(), net.state_dict().values()):
                            t.mul_(0.999).add_(q, alpha=0.001) if t.is_floating_point() else t.copy_(q)
                if step % 25 == 0:
                    run.log(step, **{key: ls.item(), key + "_unsup": unsup})                                  # labelled loss = S rule
                if run.out_of_time():
                    break
            return evaluate(net, d, amp), step + 1, cnt
        (ref, rc), _, _ = fit(False, "loss_ref")
        if run.out_of_time():
            return finish(run, "blocked", "time cap reached in the reference", notes=NOTES[m])
        (val, vc), ns, cnt = fit(True, "loss")
        conv = loss_decreased(run)
        ok = conv and val > ref
        return finish(run, "pass" if ok else "fail", "converged, above the 10 % supervised reference" if ok else
                      ("no loss decrease" if not conv else "not above the 10 % supervised reference"),
                      "val mAP (3 classes, centre distance < 1 m)", round(val, 4), round(ref, 4),
                      f"{NOTES[m]}; class AP {vc}, reference {rc}; {len(lab)} labelled / {len(unl)} unlabelled scans, {ns} steps, "
                      f"{cnt} pseudo boxes{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()

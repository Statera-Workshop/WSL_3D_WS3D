"""fusion3d.py - camera-LiDAR 3D detection, first-pass check (S-train).

    python p4/fusion3d.py --model pointpainting
    # pointpainting mvx_net epnet epnet_pp autoalign cvf3d mv3d avod
Data: data/p4_fus.npz (KITTI object, prep_p4fus.py; image 128 x 416, 16384 points). LiDAR branch: the pillar detector of semidet3d.py;
image branch: ResNet-18 (ImageNet) + FPN. Metric: mAP over vehicle / pedestrian / cyclist, box centre within 1 m in the ground plane
(nuScenes-style matching, not the KITTI IoU protocol).
Reference: the same network evaluated with the sensor data of another frame (what the box positions alone give). Pass: loss decreased
and mAP above the reference + 0.05. For information only: LiDAR-only detector with the same steps, and the trained model with the image
of another frame. Compact re-implementations of the fusion idea of each paper on one detector, not the authors' code.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import semidet3d as D
from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed
from semidet3d import CELL, NC, S, Det, decode, focal, reg_loss, target

NOTES = {
    "pointpainting": "PointPainting (Vora et al. 2020): class scores of an image segmentation head are appended to the LiDAR points. "
                     "Workshop: the head learns from projected points inside the 3D boxes",
    "mvx_net": "MVX-Net PointFusion (Sindagi et al. 2019): image features at the projected points joined to the point features before "
               "voxelisation",
    "epnet": "EPNet (Huang et al. 2020): LI-Fusion with a learned gate per point at two image scales and a loss that ties the class "
             "score to the localisation quality",
    "epnet_pp": "EPNet++ (Liu et al. 2022): EPNet with fusion in both directions (points also refine the image features) and a "
                "consistency loss between image and point class predictions",
    "autoalign": "AutoAlign (Chen et al. 2022): bird's-eye-view cells attend to image tokens without the projection matrix, plus an "
                 "instance contrast between both sensors during training",
    "cvf3d": "3D-CVF (Yoo et al. 2020): image features lifted to the bird's-eye view through the calibration, adaptive gated fusion "
             "and a second fusion inside the proposals",
    "mv3d": "MV3D (Chen et al. 2017): proposals from the bird's-eye view, region features of bird's-eye view, front view and image "
            "joined by deep fusion (element-wise mean after every layer)",
    "avod": "AVOD (Ku et al. 2018): image and bird's-eye-view features fused already for the proposals and again in the second stage",
    "lidar": "LiDAR only",
}
TWO, C = ("cvf3d", "mv3d", "avod"), 64


class Img(nn.Module):
    """ResNet-18 + FPN -> stride 4 (C channels), stride 16 (C channels)"""
    def __init__(self, pre=True):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pre else None)
        self.s = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.l2, self.l3 = r.layer2, r.layer3
        self.a, self.b, self.c = nn.Conv2d(64, C, 1), nn.Conv2d(128, C, 1), nn.Conv2d(256, C, 1)
        self.o = nn.Sequential(nn.Conv2d(C, C, 3, 1, 1), nn.BatchNorm2d(C), nn.ReLU())
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("d", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = self.s((x.float() / 255 - self.m) / self.d)
        y = self.l2(x)
        z = self.c(self.l3(y))
        up = lambda t, r: F.interpolate(t, size=r.shape[-2:], mode="bilinear", align_corners=False)              # noqa: E731
        return self.o(self.a(x) + up(self.b(y) + up(z, y), x)), z


def uv(q, P):
    """metres [B N 3] -> image coordinates in [-1, 1], visible"""
    h = torch.cat([q, torch.ones_like(q[..., :1])], -1) @ P.transpose(1, 2)
    t = h[..., :2] / h[..., 2:].clamp_min(0.1)
    return t, (h[..., 2] > 0.1) & (t.abs() <= 1).all(-1)


def pick(f, t, ok):
    """bilinear image features at t [B N 2], zero outside"""
    v = F.grid_sample(f.float(), t[:, :, None].clamp(-2, 2), align_corners=False)[..., 0].transpose(1, 2)
    return v * ok[..., None]


class Aug:
    """rotation about the sensor, scale, flip y; back() returns to the calibrated frame"""
    def __init__(self, n, dev, on=True):
        u = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)                                              # noqa: E731
        self.a, self.s = (u(-0.4, 0.4), u(0.95, 1.05)) if on else (torch.zeros(n, device=dev), torch.ones(n, device=dev))
        self.f = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0) if on else torch.ones(n, device=dev)

    def fwd(self, p, b):
        return D.move(p, b, self.a, self.s, self.f)

    def back(self, q):
        c, d = self.a.cos(), self.a.sin()
        R = torch.stack([c, d, -d, c], 1).view(-1, 2, 2)
        q = q / self.s[:, None, None]
        xy = q[..., :2] * torch.stack([torch.ones_like(self.f), self.f], 1)[:, None]
        return torch.cat([xy @ R.transpose(1, 2), q[..., 2:]], -1)


def inside(p, b):
    """class of the box around every point, NC = background; p [B N 3], b [B M 8]"""
    lab = torch.full(p.shape[:2], NC, device=p.device)
    for m in range(int((b[..., 0] >= 0).sum(1).max().clamp_min(1))):
        q, d = b[:, m], p - b[:, m, None, 1:4]
        c, s = q[:, 7].cos()[:, None], q[:, 7].sin()[:, None]
        u, v = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
        k = (u.abs() < q[:, 4, None] / 2) & (v.abs() < q[:, 5, None] / 2) & (d[..., 2].abs() < q[:, 6, None] / 2) & (q[:, 0, None] >= 0)
        lab = torch.where(k, q[:, 0, None].long().expand_as(lab), lab)
    return lab


class Net(nn.Module):
    def __init__(self, m, pre=True):
        super().__init__()
        self.m, e = m, {"pointpainting": NC + 1, "mvx_net": 16, "epnet": 32, "epnet_pp": 32}.get(m, 0)
        self.det = Det()
        self.det.pt[0] = nn.Linear(6 + e, 64)
        if m == "lidar":
            return
        self.img = Img(pre)
        lin = lambda i, o: nn.Sequential(nn.Linear(i, o), nn.ReLU())                                                # noqa: E731
        c2 = lambda i, o, k=1: nn.Sequential(nn.Conv2d(i, o, k, 1, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU())   # noqa: E731
        if m in ("pointpainting", "epnet_pp"):
            self.seg = nn.Conv2d(C, NC + 1, 1)
        if m == "mvx_net":
            self.red = lin(C, 16)
        if m.startswith("epnet"):
            self.pf = nn.ModuleList([lin(4, 32), lin(32, 32)])
            self.im, self.g1 = nn.ModuleList([nn.Linear(C, 32), nn.Linear(C, 32)]), nn.ModuleList([nn.Linear(32, 32), nn.Linear(32, 32)])
            self.g2, self.mix = nn.ModuleList([nn.Linear(32, 1), nn.Linear(32, 1)]), nn.ModuleList([lin(64, 32), lin(64, 32)])
        if m == "epnet_pp":
            self.toim, self.pseg = c2(C + 4, C, 3), nn.Linear(32, NC + 1)
        if m == "autoalign":
            self.q, self.at = nn.Conv2d(128, C, 1), nn.MultiheadAttention(C, 4, batch_first=True)
            self.pos_i, self.pos_b = nn.Parameter(torch.randn(1, C, 8, 26) * 0.02), nn.Parameter(torch.randn(1, C, 32, 32) * 0.02)
            self.back = c2(128 + C, 128, 3)
        if m in ("cvf3d", "avod"):
            self.lift = c2(3 * C, 128, 3)
        if m == "cvf3d":
            self.gl, self.gi, self.fu = nn.Conv2d(256, 1, 3, 1, 1), nn.Conv2d(256, 1, 3, 1, 1), c2(256, 128, 3)
        if m == "mv3d":
            self.fv = nn.Sequential(c2(3, 32, 3), nn.MaxPool2d((1, 2)), c2(32, C, 3), c2(C, C, 3))
        if m in TWO:
            self.v = nn.ModuleList([lin(k * 25, 128) for k in ([128, C, C] if m == "mv3d" else [128, C])])
            self.w = nn.ModuleList([nn.ModuleList([lin(128, 128) for _ in self.v]) for _ in range(2)])
            self.out = nn.Linear(128, 1 + 8)

    # ------------------------------------------------------------------ bird's-eye-view feature
    def bev(self, p, ext=None):
        d, B, G = self.det, len(p), 256
        ix, iy = (p[..., 0] / 0.2).floor().long(), ((p[..., 1] + 25.6) / 0.2).floor().long()
        ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
        k, q = (torch.arange(B, device=p.device)[:, None] * G * G + ix * G + iy)[ok], p[ok]
        f = torch.cat([q / torch.tensor([51.2, 25.6, 3.0], device=p.device), q[:, :1] / 0.2 - ix[ok][:, None],
                       (q[:, 1:2] + 25.6) / 0.2 - iy[ok][:, None], q[:, 2:] + 1.7] + ([ext[ok]] if ext is not None else []), 1)
        h = d.pt(f).float()
        g = torch.zeros(B * G * G, 64, device=p.device).scatter_reduce(0, k[:, None].expand_as(h), h, "amax", include_self=True)
        x = d.d1(g.view(B, G, G, 64).permute(0, 3, 1, 2))
        y = d.d2(x)
        up = lambda t: F.interpolate(t, size=(S, S), mode="bilinear", align_corners=False)                          # noqa: E731
        return d.f(torch.cat([x, up(y), up(d.d3(y))], 1))

    def lifted(self, f, aug, P):
        """image features at three heights over every second bird's-eye-view cell"""
        B, n = len(P), S // 2
        g = (torch.arange(n, device=P.device) + 0.5) * 2 * CELL
        x, y = torch.meshgrid(g, g - 25.6, indexing="ij")
        o = []
        for z in (-1.6, -0.9, 0.0):
            q = torch.stack([x, y, torch.full_like(x, z)], -1).view(1, -1, 3).expand(B, -1, -1)
            o.append(pick(f, *uv(aug.back(q), P)).transpose(1, 2).reshape(B, C, n, n))
        return F.interpolate(self.lift(torch.cat(o, 1)), size=(S, S), mode="bilinear", align_corners=False)

    def rois(self, b, h, f, fv, aug, P):
        """5 x 5 region features of the boxes b [B K 8] from bird's-eye view (rotated grid), front view and image (box face grid)"""
        B, K = b.shape[:2]
        t = torch.linspace(-0.5, 0.5, 5, device=b.device)
        a, c = (v.reshape(-1) for v in torch.meshgrid(t, t, indexing="ij"))
        co, si = b[..., 7].cos()[..., None], b[..., 7].sin()[..., None]
        l_, w = b[..., 4:5] * 1.5, b[..., 5:6] * 1.5
        x, y = b[..., 1:2] + co * a * l_ - si * c * w, b[..., 2:3] + si * a * l_ + co * c * w
        g = torch.stack([y / 25.6, x / 25.6 - 1], -1)                                                     # grid_sample order: last axis = y
        out = [F.grid_sample(h.float(), g, align_corners=False).permute(0, 2, 1, 3).flatten(2)]
        r = torch.maximum(b[..., 4:5], b[..., 5:6]) / 2 * 1.2                                             # plane facing the sensor
        d = F.normalize(b[..., 1:3], dim=-1)
        q = torch.stack([b[..., 1:2] - d[..., 1:2] * a * 2 * r, b[..., 2:3] + d[..., :1] * a * 2 * r,
                         b[..., 3:4] + c * b[..., 6:7] * 1.2], -1).reshape(B, -1, 3)
        if fv is not None:
            u = torch.stack([torch.atan2(q[..., 1], q[..., 0].clamp_min(0.1)) / 0.8, self.elev(q)], -1)
            out.append(pick(fv, u, u.abs().amax(-1) <= 1).reshape(B, K, -1))
        out.append(pick(f, *uv(aug.back(q), P)).reshape(B, K, -1))
        x = torch.stack([v(o) for v, o in zip(self.v, out)]).mean(0)
        for ly in self.w:
            x = torch.stack([v(x) for v in ly]).mean(0)
        return self.out(x).float()

    @staticmethod
    def elev(q):
        return (torch.atan2(q[..., 2], q[..., :2].norm(dim=-1).clamp_min(0.5)) + 0.19) / 0.24                       # -24.6 .. +2.9 deg

    def front(self, p):
        """front view of the scan: range, height, occupied; 32 x 256 cells"""
        B = len(p)
        j = ((torch.atan2(p[..., 1], p[..., 0].clamp_min(0.1)) / 0.8 + 1) * 128).long()
        i = ((self.elev(p) + 1) * 16).long()
        ok = (i >= 0) & (i < 32) & (j >= 0) & (j < 256)
        k = (torch.arange(B, device=p.device)[:, None] * 32 * 256 + i * 256 + j)[ok]
        v = torch.stack([1 - p[..., 0] / 51.2, p[..., 2] / 3 + 1, torch.ones_like(p[..., 0])], -1)[ok]
        g = torch.zeros(B * 32 * 256, 3, device=p.device).scatter_reduce(0, k[:, None].expand_as(v), v, "amax", include_self=True)
        return self.fv(g.view(B, 32, 256, 3).permute(0, 3, 1, 2))

    # ------------------------------------------------------------------ whole network
    def forward(self, p, im, P, aug, b0=None):
        """p, b0 in the calibrated frame -> heatmap logits, regression, extras (dict; "loss" = losses of the method)"""
        m, q, x = self.m, aug.fwd(p, torch.zeros(len(p), 1, 8, device=p.device))[0], {"loss": 0.0}
        if m == "lidar":
            h = self.bev(q)
            return self.det.hm(h).float(), self.det.rg(h).float(), x
        f, z = self.img(im)
        t, vis = uv(p, P)
        lab = inside(p, b0) if b0 is not None and m in ("pointpainting", "epnet_pp") else None
        cw = torch.tensor([1.0, 3.0, 3.0, 0.2], device=p.device)
        ext = None
        if m == "pointpainting":
            sc = pick(self.seg(f), t, vis)
            ext = sc.softmax(-1).detach() * vis[..., None]
            if lab is not None:
                x["loss"] = F.cross_entropy(sc[vis], lab[vis], weight=cw)
        elif m == "mvx_net":
            ext = self.red(pick(f, t, vis))
        elif m.startswith("epnet"):
            a = torch.cat([p / torch.tensor([51.2, 25.6, 3.0], device=p.device), torch.ones_like(p[..., :1])], -1)
            if m == "epnet_pp":                                                                          # points -> image
                hh, ww = f.shape[-2:]
                i, j = ((t[..., 1] + 1) / 2 * hh).long().clamp(0, hh - 1), ((t[..., 0] + 1) / 2 * ww).long().clamp(0, ww - 1)
                k = (torch.arange(len(p), device=p.device)[:, None] * hh * ww + i * ww + j)[vis]
                g = torch.zeros(len(p) * hh * ww, 4, device=p.device).scatter_reduce(0, k[:, None].expand(-1, 4), a[vis], "amax",
                                                                                      include_self=True)
                f = f + self.toim(torch.cat([f, g.view(len(p), hh, ww, 4).permute(0, 3, 1, 2)], 1))
            h = a
            for n, im_f in enumerate((f, z)):
                h, v = self.pf[n](h), self.im[n](pick(im_f, t, vis))
                w = torch.sigmoid(self.g2[n](torch.tanh(self.g1[n](h) + v)))
                h = self.mix[n](torch.cat([h, w * v], -1))
            ext = h
            if lab is not None:
                si, sp = pick(self.seg(f), t, vis)[vis].float(), self.pseg(h)[vis].float()
                pi, pp = si.softmax(-1), sp.softmax(-1)
                kl = lambda u, v: (u.detach() * (u.detach().clamp_min(1e-5).log() - v.clamp_min(1e-5).log())).sum(-1)     # noqa: E731
                hi, hp = pi.amax(-1) > 0.6, pp.amax(-1) > 0.6
                x["loss"] = F.cross_entropy(si, lab[vis], weight=cw) + F.cross_entropy(sp, lab[vis], weight=cw) + \
                    (kl(pi, pp) * (hi & (pi.amax(-1) >= pp.amax(-1)))).mean() + (kl(pp, pi) * (hp & (pp.amax(-1) > pi.amax(-1)))).mean()
        h = self.bev(q, ext)
        if m == "autoalign":
            c = F.avg_pool2d(self.q(h), 4) + self.pos_b
            k = (z + F.interpolate(self.pos_i, size=z.shape[-2:])).flatten(2).transpose(1, 2)
            o, _ = self.at(c.flatten(2).transpose(1, 2), k, z.flatten(2).transpose(1, 2), need_weights=False)
            o = o.transpose(1, 2).reshape(len(p), C, 32, 32)
            h2 = self.back(torch.cat([h, F.interpolate(o, size=(S, S), mode="bilinear", align_corners=False)], 1))
            if b0 is not None and (ok := b0[..., 0] >= 0).any():                                        # instance contrast
                ce = aug.fwd(p[:, :1], b0)[1][..., 1:3]
                g = torch.stack([ce[..., 1] / 25.6, ce[..., 0] / 25.6 - 1], -1)
                u = F.normalize(pick(self.q(h), g, torch.ones_like(ok))[ok], dim=-1)
                v = F.normalize(pick(f, *uv(b0[..., 1:4], P))[ok], dim=-1)
                x["loss"] = 0.1 * F.cross_entropy(u @ v.T / 0.1, torch.arange(len(u), device=u.device))
            h = h2
        elif m == "cvf3d":
            c = self.lifted(f, aug, P)
            y = torch.cat([h, c], 1)
            h = self.fu(torch.cat([h * torch.sigmoid(self.gl(y)), c * torch.sigmoid(self.gi(y))], 1))
        elif m == "avod":
            h = (h + self.lifted(f, aug, P)) / 2
        lo, rg = self.det.hm(h).float(), self.det.rg(h).float()
        if m in TWO:
            x["roi"] = lambda b: self.rois(b, h, f, self.front(q) if m == "mv3d" else None, aug, P)
        return lo, rg, x


# ---------------------------------------------------------------------- second stage
def roi_loss(net_roi, lo, rg, b):
    """proposals of the first stage + jittered true boxes; score target exp(-centre distance), box residual when closer than 1.5 m"""
    with torch.no_grad():
        pb, _, _ = decode(torch.sigmoid(lo), rg, 32)
        j = b[:, :16].clone()
        j[..., 1:3] += 0.5 * torch.randn_like(j[..., 1:3])
        j[..., 7] += 0.2 * torch.randn_like(j[..., 7])
        j[..., 4:7] = j[..., 4:7].clamp_min(0.3)
        pb = torch.cat([pb, torch.where(b[:, :16, :1] >= 0, j, pb[:, :16])], 1)
        d = torch.cdist(pb[..., 1:3], b[..., 1:3]) + 99 * (b[:, None, :, 0] < 0) + 99 * (pb[..., :1] != b[:, None, :, 0])
        dm, k = d.min(-1)
        g = b.gather(1, k[..., None].expand(-1, -1, 8))
        pos = dm < 1.5
        a = pb[..., 7]
        da = g[..., 7] - a
        t = torch.cat([g[..., 1:4] - pb[..., 1:4], (g[..., 4:7].clamp_min(0.1) / pb[..., 4:7].clamp_min(0.1)).log(),
                       da.sin()[..., None], da.cos()[..., None]], -1)
    o = net_roi(pb)
    y = torch.where(dm < 3, torch.exp(-dm), torch.zeros_like(dm))
    ls = F.binary_cross_entropy_with_logits(o[..., 0], y)
    return ls + (F.smooth_l1_loss(o[..., 1:], t, reduction="none").sum(-1) * pos).sum() / pos.sum().clamp_min(1)


def boxes(lo, rg, x):
    b, s, _ = decode(torch.sigmoid(lo), rg)
    if "roi" not in x:
        return b, s
    o = x["roi"](b)
    r = b.clone()
    r[..., 1:4] += o[..., 1:4].clamp(-1.5, 1.5)
    r[..., 4:7] *= o[..., 4:7].clamp(-1, 1).exp()
    r[..., 7] += torch.atan2(o[..., 7], o[..., 8])
    return r, (s * torch.sigmoid(o[..., 0])).sqrt()


def mean_ap(pred, gts):
    """pred: list of (boxes [K 8], scores [K]) per scan; AP at 1 m centre distance"""
    ap = []
    for c in range(NC):
        L, ng = [], 0
        for (b, s), g in zip(pred, gts):
            gt = g[g[:, 0] == c][:, 1:3]
            ng += len(gt)
            used = np.zeros(len(gt), bool)
            k = np.where((b[:, 0] == c) & (s > 0.02))[0]
            for i in k[np.argsort(-s[k])]:
                r = np.where(used, 9, np.hypot(*(gt - b[i, 1:3]).T)) if len(gt) else np.array([9.0])
                tp = r.min() < 1.0
                if tp:
                    used[r.argmin()] = True
                L.append((s[i], tp))
        if not ng:
            continue
        t = np.array([v for _, v in sorted(L, key=lambda t: -t[0])], float)
        if not len(t):
            ap.append(0.0)
            continue
        rc, pr = np.cumsum(t) / ng, np.cumsum(t) / np.arange(1, len(t) + 1)
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        ap.append(float(np.sum(np.diff(np.r_[0, rc]) * pr)))
    return float(np.mean(ap)), [round(v, 3) for v in ap]


def evaluate(net, d, amp, other=False, other_img=False):
    net.eval()
    n, pred = len(d["x_val"]), []
    j = torch.arange(n, device=d["x_val"].device)
    r = j.roll(n // 2)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for i in range(0, n, 16):
            a, c = j[i:i + 16], r[i:i + 16]
            ps, im = (c, c) if other else (a, c if other_img else a)
            lo, rg, x = net(d["x_val"][ps].float() / 100, d["img_val"][im], d["P_val"][ps], Aug(len(a), a.device, False))
            b, s = boxes(lo, rg, x)
            pred += list(zip(b.float().cpu().numpy(), s.float().cpu().numpy()))
    net.train()
    return mean_ap(pred, d["b_val"].cpu().numpy())


def load(dev, name="p4_fus.npz"):
    z = np.load(DATA / name)
    return {k: torch.from_numpy(z[k]).to(dev) for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=[k for k in NOTES if k != "lidar"])
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=240)
    ap.add_argument("--no-pre", action="store_true", help="random image encoder, for testing the code")
    a = ap.parse_args()
    run = make_run(f"fus4_{a.model}", "P4_FUSION3D", "S-train", a.max_min)

    def go():
        s = seed()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, d = dev.type == "cuda", load(dev)

        def fit(m, key):
            torch.manual_seed(s)
            rng, net = np.random.default_rng(s), Net(m, not a.no_pre).to(dev)
            enc = list(net.img.s.parameters()) + list(net.img.l2.parameters()) + list(net.img.l3.parameters()) if m != "lidar" else []
            ids = {id(p) for p in enc}
            opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in ids]}]
                                    + ([{"params": enc}] if enc else []), 1e-3, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-3] + ([2e-4] if enc else []), total_steps=a.steps + 1, pct_start=0.1)
            for step in range(a.steps):
                i = torch.from_numpy(rng.integers(len(d["x_train"]), size=a.bs)).to(dev)
                p, b0, g = d["x_train"][i].float() / 100, d["b_train"][i], Aug(a.bs, dev)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    lo, rg, x = net(p, d["img_train"][i], d["P_train"][i], g, b0)
                    b = g.fwd(p[:, :1], b0)[1]
                    hm, idx, r, w = target(b, torch.ones_like(b[..., 0]))
                    loss = focal(lo, hm) + reg_loss(rg, idx, r, w)
                    if m.startswith("epnet"):                                                            # score tied to localisation quality
                        o = rg.flatten(2).transpose(1, 2).gather(1, idx[..., None].expand(-1, -1, 9))
                        q = torch.exp(-(o[..., :3] - r[..., :3]).abs().sum(-1) * CELL * 2)
                        k = b[..., 0].long().clamp_min(0) * S * S + idx
                        loss = loss - 0.2 * ((torch.sigmoid(lo.flatten(1).gather(1, k)) * q).clamp_min(1e-4).log() * w).sum() / w.sum().clamp_min(1)
                    if "roi" in x:
                        loss = loss + roi_loss(x["roi"], lo, rg, b)
                    ex = x["loss"]
                opt.zero_grad()
                (loss + ex).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10)
                opt.step()
                sch.step()
                if step % 25 == 0:
                    run.log(step, **{key: loss.item(), key + "_method": float(ex)})
                if run.out_of_time():
                    break
            return net, step + 1
        net, n = fit(a.model, "loss")
        val, vc = evaluate(net, d, amp)
        ref, _ = evaluate(net, d, amp, other=True)
        swap, _ = evaluate(net, d, amp, other_img=True)
        note = f"{NOTES[a.model]}; class AP {vc}; with the image of another frame {swap:.4f}; {n} steps, batch {a.bs}"
        if not run.out_of_time():
            net, _ = fit("lidar", "loss_lidar")
            li, lc = evaluate(net, d, amp)
            note += f"; LiDAR only, same steps {li:.4f} {lc} (information, not part of the verdict)"
        conv = loss_decreased(run)
        ok = conv and val > ref + 0.05
        return finish(run, "pass" if ok else "fail", "converged, above the wrong-frame reference" if ok else
                      ("no loss decrease" if not conv else "not above the wrong-frame reference + 0.05"),
                      "val mAP (3 classes, centre distance < 1 m)", round(val, 4), round(ref, 4), note + gpu_note())
    guarded(run, NOTES[a.model], go)


if __name__ == "__main__":
    main()

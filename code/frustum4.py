"""frustum4.py - 3D boxes from 2D boxes: fusion and weakly supervised methods on KITTI, first-pass check (S-train).

    python p4/frustum4.py --model f_pointnet      # f_pointnet pointfusion fgr ws3d
Data: data/p4_fus.npz. The labelled 2D box of every object is given (jittered by up to 10 %) in training and in the test, as in the
"ground-truth 2D box" setting; no 2D detector is part of this check. Metric: share of val objects whose predicted box centre is within
0.5 m of the true centre in the ground plane, mean over vehicle / pedestrian / cyclist.
References: f_pointnet, pointfusion - median of the points inside the 2D box; fgr, ws3d - the same median (no 3D box is used by it).
Pass: loss decreased and metric above the reference. fgr trains without any 3D label; ws3d uses clicked centres of 500 scans and
3D boxes of 5 % of the objects. Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fusion3d import Img, load, uv
from p4common import finish, gpu_note, guarded, loss_decreased, make_run, seed

NOTES = {
    "f_pointnet": "Frustum PointNets v1 (Qi et al. 2018): points of the 2D box rotated to its axis, instance segmentation, T-Net centre, "
                  "amodal box with heading bins and class size residuals",
    "pointfusion": "PointFusion (Xu et al. 2018): image features of the crop (ResNet-18) joined to global and point features, every point "
                   "predicts its offset to the box and a confidence, best point wins",
    "fgr": "FGR (Wei et al. 2021): 3D pseudo boxes from the 2D boxes by geometry alone (ground removal, region growing, tightest box "
           "consistent with the 2D box edges), then a Frustum PointNet trained on them",
    "ws3d": "WS3D (Meng et al. 2020): cylinders around clicked bird's-eye-view centres train the proposal stage, few exact boxes "
            "train the refinement stage",
}
NP, NH = 512, 8
SIZE = torch.tensor([[3.9, 1.65, 1.55], [0.8, 0.65, 1.75], [1.75, 0.6, 1.72]])                       # length, width, height


def crops(d, sp, rng):
    """one entry per object: points of the jittered 2D box in the frustum frame"""
    X, B, Q, A, I, M = [], [], [], [], [], []
    for i in range(len(d[f"x_{sp}"])):
        p = d[f"x_{sp}"][i].float() / 100
        t, vis = uv(p[None], d[f"P_{sp}"][i:i + 1])
        t = t[0]
        for b, q in zip(d[f"b_{sp}"][i], d[f"b2_{sp}"][i]):
            if b[0] < 0:
                break
            wh = q[2:] - q[:2]
            j = torch.from_numpy(rng.uniform(-0.1, 0.1, 4).astype(np.float32)).to(p.device)
            q = q + j * torch.cat([wh, wh])
            k = torch.where(vis[0] & (t[:, 0] > q[0]) & (t[:, 0] < q[2]) & (t[:, 1] > q[1]) & (t[:, 1] < q[3]))[0]
            if len(k) < 5:
                continue
            k = k[torch.from_numpy(rng.choice(len(k), NP, replace=len(k) < NP)).to(p.device)]
            a = torch.atan2(p[k, 1].median(), p[k, 0].median())
            c, s = a.cos(), a.sin()
            R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])                               # row vectors, rotation by -a
            g = b.clone()
            z = p[k].clone()
            z[:, :2], g[1:3], g[7] = z[:, :2] @ R, g[1:3] @ R, g[7] - a
            X.append(z)
            B.append(g)
            Q.append(q)
            A.append(a)
            I.append(i)
            M.append(t[k])
    return dict(x=torch.stack(X), b=torch.stack(B), q=torch.stack(Q), a=torch.stack(A), i=torch.tensor(I, device=X[0].device), uv=torch.stack(M))


def in_box(x, b):
    e = x - b[:, None, 1:4]
    c, s = b[:, 7].cos()[:, None], b[:, 7].sin()[:, None]
    u, v = c * e[..., 0] + s * e[..., 1], -s * e[..., 0] + c * e[..., 1]
    return (u.abs() < b[:, 4, None] / 2) & (v.abs() < b[:, 5, None] / 2) & (e[..., 2].abs() < b[:, 6, None] / 2)


def mlp(i, *o):
    ly = []
    for k in o:
        ly += [nn.Conv1d(i, k, 1), nn.BatchNorm1d(k), nn.ReLU()]
        i = k
    return nn.Sequential(*ly)


class FPN(nn.Module):
    """segmentation -> T-Net -> box"""
    def __init__(self):
        super().__init__()
        self.a, self.b = mlp(3, 64, 64), mlp(64, 128, 512)
        self.s = nn.Sequential(mlp(64 + 512 + 3, 256, 128), nn.Conv1d(128, 1, 1))
        self.t, self.th = mlp(3, 64, 128, 256), nn.Sequential(nn.Linear(259, 128), nn.ReLU(), nn.Linear(128, 3))
        self.c, self.ch = mlp(3, 128, 256, 512), nn.Sequential(nn.Linear(515, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 3 + 3 + 2 * NH))

    def forward(self, x, k):
        o1 = F.one_hot(k, 3).float()
        m0 = x.mean(1, keepdim=True)
        y = self.a((x - m0).transpose(1, 2))
        g = torch.cat([self.b(y).amax(2), o1], 1)
        seg = self.s(torch.cat([y, g[..., None].expand(-1, -1, x.shape[1])], 1))[:, 0].float()
        w = torch.sigmoid(seg)
        w = torch.where((w > 0.5).any(1, keepdim=True), (w > 0.5).float(), torch.ones_like(w))
        c = (x * w[..., None]).sum(1) / w.sum(1, keepdim=True)
        far = ((1 - w) * 1e2)[:, None]

        def pool(net, z):
            return (net(z.transpose(1, 2)) - far).amax(2)
        t = c + self.th(torch.cat([pool(self.t, x - c[:, None]), o1], 1)).float()
        o = self.ch(torch.cat([pool(self.c, x - t[:, None].detach()), o1], 1)).float()
        return dict(seg=seg, t=t, c=t + o[:, :3], s=o[:, 3:6], h=o[:, 6:6 + NH], r=o[:, 6 + NH:])


class PF(nn.Module):
    """dense fusion: point + global + image feature"""
    def __init__(self, pre):
        super().__init__()
        self.im = Img(pre)
        self.a, self.b = mlp(3, 64, 128), mlp(128, 256, 512)
        self.o = nn.Sequential(mlp(128 + 512 + 128 + 3, 512, 128), nn.Conv1d(128, 1 + 3 + 3 + 2 * NH, 1))

    def forward(self, x, k, im):
        f, z = self.im(im)
        v = torch.cat([f.mean((2, 3)), z.mean((2, 3))], 1)
        y = self.a((x - x.mean(1, keepdim=True)).transpose(1, 2))
        g = torch.cat([self.b(y).amax(2), v, F.one_hot(k, 3).float()], 1)
        return self.o(torch.cat([y, g[..., None].expand(-1, -1, x.shape[1])], 1)).float().transpose(1, 2)


def heading(o_h, o_r, yaw):
    """heading modulo pi (front / back is not scored): bins over [0, pi)"""
    a = yaw % np.pi
    k = (a / (np.pi / NH)).long().clamp(0, NH - 1)
    r = a / (np.pi / NH) - k - 0.5
    return F.cross_entropy(o_h, k) + F.smooth_l1_loss(o_r.gather(1, k[:, None])[:, 0], r)


def yaw_of(h, r):
    k = h.argmax(-1, keepdim=True)
    return (k[..., 0] + 0.5 + r.gather(-1, k)[..., 0]) * np.pi / NH


def box_loss(o, x, b, w=None):
    k, sz = b[:, 0].long(), SIZE.to(x.device)
    y = in_box(x, b).float()
    ls = F.binary_cross_entropy_with_logits(o["seg"], y)
    return ls + F.smooth_l1_loss(o["t"], b[:, 1:4]) * 2 + F.smooth_l1_loss(o["c"], b[:, 1:4]) * 4 + \
        F.smooth_l1_loss(o["s"], (b[:, 4:7].clamp_min(0.1) / sz[k]).log()) + 0.2 * heading(o["h"], o["r"], b[:, 7])


def fgr_labels(c, P):
    """pseudo boxes in the frustum frame; NaN where no box is found. c: crops on the CPU"""
    from scipy import ndimage
    out, sz = [], SIZE.numpy()
    P = P.cpu().numpy()
    for x, b, q, a, i in zip(c["x"].cpu().numpy(), c["b"].cpu().numpy(), c["q"].cpu().numpy(), c["a"].cpu().numpy(), c["i"].cpu().numpy()):
        k, bad = int(b[0]), np.full(8, np.nan, np.float32)
        g = np.percentile(x[:, 2], 2)
        p = x[x[:, 2] > g + 0.25]
        if len(p) < 5:
            out.append(bad)
            continue
        r = 0.6 if k == 0 else 0.3                                                                     # region growing on a grid
        u = np.floor(p[:, :2] / r).astype(int)
        u -= u.min(0)
        n = u.max(0) + 1
        if n.max() > 400:
            u, n = u.clip(0, 399), np.minimum(n, 400)
        m = np.zeros(n, int)
        np.add.at(m, (u[:, 0], u[:, 1]), 1)
        lab, nl = ndimage.label(m > 0, np.ones((3, 3)))
        cnt = np.bincount(lab[u[:, 0], u[:, 1]], minlength=nl + 1)
        p = p[lab[u[:, 0], u[:, 1]] == cnt.argmax()]
        if len(p) < 5:
            out.append(bad)
            continue
        best = None
        co, si = np.cos(a), np.sin(a)
        for th in np.arange(0, np.pi / 2, np.pi / 36):
            e = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            z = p[:, :2] @ e
            lo, hi = np.percentile(z, 2, 0), np.percentile(z, 98, 0)
            near = np.minimum(z - lo, hi - z).min(1).clip(0, 0.5).mean()                                # points close to the box edges
            for sw in (0, 1):                                                                         # which side is the length
                l_, w = sz[k, 0], sz[k, 1]
                L = np.array([w, l_] if sw else [l_, w])
                L = np.maximum(L, hi - lo)
                s0 = np.where(np.abs(lo) < np.abs(hi), lo + L / 2, hi - L / 2)                          # keep the side facing the sensor
                ctr = e @ s0
                yaw = th + (np.pi / 2 if sw else 0)
                top = p[:, 2].max()
                h = max(sz[k, 2], top - g) if k else np.clip(top - g, 1.3, 2.2)
                # consistency with the left / right edge of the 2D box
                d = np.array([[u, v] for u in (-.5, .5) for v in (-.5, .5)]) * [max(L[1] if sw else L[0], l_), L[0] if sw else L[1]]
                f = d @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]) + ctr
                f = f @ np.array([[co, si], [-si, co]])                                                 # back to the velodyne frame
                pc = np.concatenate([np.c_[f, np.full(4, g)], np.c_[f, np.full(4, g + h)]])
                t = np.c_[pc, np.ones(8)] @ P[i].T
                t = t[:, 0] / np.maximum(t[:, 2], 0.1)
                cost = near + 1.0 * (abs(t.min().clip(-1, 1) - max(q[0], -1)) + abs(t.max().clip(-1, 1) - min(q[2], 1)))
                if best is None or cost < best[0]:
                    ln = max(l_, L[1] if sw else L[0])
                    best = (cost, np.array([k, *ctr, g + h / 2, ln, L[0] if sw else L[1], h, yaw], np.float32))
        out.append(best[1])
    return torch.from_numpy(np.stack(out)).to(c["x"].device)


def hit(c, b):
    ok = (c[:, :2] - b[:, 1:3]).norm(dim=1) < 0.5
    r = [ok[b[:, 0] == k].float().mean().item() for k in range(3) if (b[:, 0] == k).any()]
    return float(np.mean(r)), [round(v, 3) for v in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-min", type=float, default=240)
    ap.add_argument("--no-pre", action="store_true")
    a = ap.parse_args()
    run, m = make_run(f"fru4_{a.model}", "P4_FRUSTUM", "S-train", a.max_min), a.model

    def go():
        s = seed()
        rng, dev = np.random.default_rng(s), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, d = dev.type == "cuda", load(dev)
        T, V = crops(d, "train", np.random.default_rng(777)), crops(d, "val", np.random.default_rng(778))
        ref, rc = hit(V["x"].median(1).values, V["b"])
        lab, info, use = T["b"].clone(), "", torch.arange(len(T["x"]), device=dev)
        if m == "fgr":
            lab = fgr_labels(T, d["P_train"])
            ok = ~torch.isnan(lab).any(1)
            use = torch.where(ok)[0]
            ph, _ = hit(lab[ok][:, 1:4], T["b"][ok])
            info = f"; pseudo boxes for {ok.float().mean().item():.2f} of the objects, {ph:.3f} of them within 0.5 m (checked only, not used)"
        exact = torch.zeros(len(T["x"]), dtype=torch.bool, device=dev)
        if m == "ws3d":
            g = np.random.default_rng(777)
            sc = torch.from_numpy(np.isin(T["i"].cpu().numpy(), g.choice(len(d["x_train"]), min(500, max(2, len(d["x_train"]) // 2)), replace=False)))
            use = torch.where(sc.to(dev))[0]
            exact = torch.from_numpy(g.random(len(exact)) < 0.05).to(dev)
            if not exact[use].any():
                exact[use[:2]] = True
            lab[:, 1:3] += 0.1 * torch.from_numpy(g.normal(size=(len(lab), 2)).astype(np.float32)).to(dev) * (~exact)[:, None]     # click noise
            info = f"; {len(use)} clicked objects, {int(exact[use].sum())} exact boxes"
        net = (PF(not a.no_pre) if m == "pointfusion" else FPN()).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps + 1, pct_start=0.1)
        cw = torch.bincount(lab[use, 0].long(), minlength=3).float().clamp_min(1)
        w = (1 / cw.sqrt())[lab[use, 0].long()].cpu().numpy()
        w = w / w.sum()
        sz = SIZE.to(dev)

        def image(D, sp, j):
            q = D["q"][j]
            u = torch.linspace(-1, 1, 64, device=dev)
            c, h = (q[:, :2] + q[:, 2:]) / 2, (q[:, 2:] - q[:, :2]) / 2 * 1.1
            gy, gx = torch.meshgrid(u, u, indexing="ij")
            g = torch.stack([gx, gy], -1)[None] * h[:, None, None] + c[:, None, None]
            return F.grid_sample(d[f"img_{sp}"][D["i"][j]].float(), g, align_corners=False)
        for step in range(a.steps):
            j = use[torch.from_numpy(rng.choice(len(use), a.bs, p=w)).to(dev)]
            x, b = T["x"][j].clone(), lab[j].clone()
            f = torch.where(torch.rand(a.bs, device=dev) < 0.5, -1.0, 1.0)                                  # flip, shift in depth
            sh = torch.randn(a.bs, device=dev).clamp(-2, 2) * 0.5
            if m != "pointfusion":
                x[..., 1], b[:, 2], b[:, 7] = x[..., 1] * f[:, None], b[:, 2] * f, b[:, 7] * f
            x[..., 0], b[:, 1] = x[..., 0] + sh[:, None], b[:, 1] + sh
            k = b[:, 0].long()
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                if m == "pointfusion":
                    o = net(x, k, image(T, "train", j))
                    e = b[:, None, 1:4] - x
                    y = in_box(x, b)
                    ql = torch.exp(-(o[..., 1:4] - e).detach().norm(dim=-1))                                  # confidence = how good the offset is
                    n = y.sum().clamp_min(1)
                    h = o[y] if y.any() else o[:, 0]
                    bb = b[:, None].expand(-1, NP, -1)[y] if y.any() else b
                    loss = (F.smooth_l1_loss(o[..., 1:4], e, reduction="none").sum(-1) * y).sum() / n + \
                        F.binary_cross_entropy_with_logits(o[..., 0], ql * y) + \
                        F.smooth_l1_loss(h[:, 4:7], (bb[:, 4:7].clamp_min(0.1) / sz[bb[:, 0].long()]).log()) + \
                        0.2 * heading(h[:, 7:7 + NH], h[:, 7 + NH:], bb[:, 7])
                else:
                    o = net(x, k)
                    if m == "ws3d":
                        ex = exact[j]
                        cy = ((x[..., :2] - b[:, None, 1:3]).norm(dim=-1) < sz[k, 0][:, None] / 2 * 1.1).float()     # cylinder of the click
                        loss = F.binary_cross_entropy_with_logits(o["seg"], cy) + 4 * F.smooth_l1_loss(o["t"][:, :2], b[:, 1:3]) + \
                            2 * F.smooth_l1_loss(o["c"][:, :2], b[:, 1:3])
                        if ex.any():
                            loss = loss + box_loss({q: v[ex] for q, v in o.items()}, x[ex], b[ex])
                    else:
                        loss = box_loss(o, x, b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10)
            opt.step()
            sch.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        net.eval()
        C, Yw = [], []
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            for i in range(0, len(V["x"]), 64):
                j = torch.arange(i, min(i + 64, len(V["x"])), device=dev)
                x, k = V["x"][j], V["b"][j, 0].long()
                if m == "pointfusion":
                    o = net(x, k, image(V, "val", j))
                    t = o[..., 0].argmax(1)[:, None, None]
                    C.append((x + o[..., 1:4]).gather(1, t.expand(-1, 1, 3))[:, 0])
                    o = o.gather(1, t.expand(-1, 1, o.shape[-1]))[:, 0]
                    Yw.append(yaw_of(o[:, 7:7 + NH], o[:, 7 + NH:]))
                else:
                    o = net(x, k)
                    C.append(o["c"])
                    Yw.append(yaw_of(o["h"], o["r"]))
        val, vc = hit(torch.cat(C), V["b"])
        e = (torch.cat(Yw) - V["b"][:, 7]) % np.pi
        ya = torch.minimum(e, np.pi - e).median().item() * 180 / np.pi
        conv = loss_decreased(run)
        ok = conv and val > ref
        return finish(run, "pass" if ok else "fail", "converged, above the median of the frustum points" if ok else
                      ("no loss decrease" if not conv else "not above the median of the frustum points"),
                      "val objects with centre error < 0.5 m (class mean, given 2D boxes)", round(val, 4), round(ref, 4),
                      f"{NOTES[m]}; class values {vc}, reference {rc}; median heading error {ya:.1f} deg (modulo 180); "
                      f"{len(use)} train / {len(V['x'])} val objects, {step + 1} steps, batch {a.bs}{info}{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()

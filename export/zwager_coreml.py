"""Core ML package of the second FCW model (Zwager two-frame + time horizons, fcw_zoo.MultiHorizon) for the phone.

The network alone needs a 6-channel input that the benchmark builds with OpenCV (Farneback optical flow) and a
YOLOv8m-seg vehicle mask (eval/fcw/fcw_lab.decode_clip / add_vehicles / prepare). A phone has no OpenCV, so the
package here does everything after the vehicle mask INSIDE the graph:

    previous  image 640 x 360 RGB   the frame 0.1 s before `current` (only its gray is used)
    current   image 640 x 360 RGB
    mask      image 256 x 144 gray  vehicles: > 0 where a vehicle is (the phone supplies it, e.g. its detector's boxes)
      -> gray (cv2 BGR2GRAY arithmetic) -> Farneback flow (a port of OpenCV's CPU code, same parameters)
      -> magnitude / angle, resized as fcw_lab does -> fcw_lab.prepare -> two ResNet18 -> 4 horizon logits
    risk      [1]        mean of the four sigmoids (what fcw_zoo.score_system averages before its 3-frame smoothing)
    horizons  [4]        P(collision within 0.5 / 1.0 / 1.5 / 2.0 s)
    heat      [1,18,32]  the site's map for this model (the demo-data exporter (not included) two_stream_cam + to_grid), closed
                         form: ReLU of the class-activation map of the mean horizon logit, on the frame's 18 x 32 grid

Steps (export/zwager_coreml.sh runs them; one container at a time):
    features  perception env (arm64, has ultralytics): last frames of official test clips + the demo clips ->
              640 x 360 frames, YOLOv8m-seg mask, box mask, the benchmark's own uint8 features (cv2)
    check     edge env (arm64): the in-graph pipeline (PyTorch) vs the benchmark pipeline (cv2 + fcw_lab.prepare),
              AP by mask kind, heat vs autograd, reference outputs for the Mac check
    export    coreml env (amd64): Core ML FP32 and FP16 (flow and preprocessing stay FP32 in both)
The Mac check (Core ML predictions, contract file, golden windows) is export/zwager_check_mac.py.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

sys.path.insert(0, "src/fcw")
sys.path.insert(0, "export")
import fcw_lab as L  # noqa: E402, N812
import fcw_zoo as Z  # noqa: E402, N812

OUT = Path("work/export/zwager")
NEXAR = Path("data/nexar-test")
DEMO = Path("docs/data")
DEMO_CLIPS = ["00132", "00546", "01969"]
FH, FW = L.FLOW_H, L.FLOW_W  # 360, 640
H, W = L.H, L.W  # 144, 256
GH, GW = 18, 32
SMOOTH = (0.2, 0.3, 0.5)


def load_horizons():
    """fcw_zoo.MultiHorizon with the saved weights (ResNet18 built without downloading ImageNet weights)."""
    import torchvision

    original = torchvision.models.resnet18
    torchvision.models.resnet18 = lambda weights=None, **kw: original(weights=None, **kw)
    try:
        m = Z.MultiHorizon()
    finally:
        torchvision.models.resnet18 = original
    m.load_state_dict(torch.load("release/horizons.pt", map_location="cpu"))
    return m.eval()


# ----------------------------------------------------------------------------- Farneback flow as a network


def _area_matrix(n_out, n_in):
    """cv2.resize INTER_AREA along one axis as a matrix (n_out x n_in): overlap of each output cell with the inputs."""
    scale, a = n_in / n_out, np.zeros((n_out, n_in), np.float64)
    for i in range(n_out):
        lo, hi = i * scale, (i + 1) * scale
        for j in range(int(np.floor(lo)), min(n_in, int(np.ceil(hi)))):
            a[i, j] = (min(hi, j + 1) - max(lo, j)) / scale
    return torch.tensor(a, dtype=torch.float32)


def _nearest_matrix(n_out, n_in):
    """cv2.resize INTER_NEAREST along one axis: source index = floor(i * n_in / n_out)."""
    a = np.zeros((n_out, n_in), np.float32)
    for i in range(n_out):
        a[i, min(n_in - 1, int(np.floor(i * n_in / n_out)))] = 1
    return torch.tensor(a)


class Farneback(nn.Module):
    """cv2.calcOpticalFlowFarneback(prev, next, None, 0.5, 3, 15, 3, 5, 1.2, 0) on 360 x 640 grays (float, 0..255),
    a port of OpenCV's CPU implementation (optflowgf.cpp): four pyramid levels (1/8 .. 1), polynomial expansion
    (n = 5, sigma = 1.2), three box-filter (15 x 15) iterations per level. Output 1 x 2 x 360 x 640 (dx, dy)."""

    def __init__(self, h=FH, w=FW, levels=3, win=15, iters=3, n=5, sigma=1.2):
        super().__init__()
        self.levels, self.win, self.iters, self.n = levels, win, iters, n
        # FarnebackPrepareGaussian.
        x = np.arange(-n, n + 1)
        g = np.exp(-x * x / (2 * sigma * sigma)).astype(np.float32)
        g = (g * (1.0 / float(g.astype(np.float64).sum()))).astype(np.float32)
        xg, xxg = (x * g).astype(np.float32), (x * x * g).astype(np.float32)
        gm = np.zeros((6, 6))
        for yy in x:
            for xx in x:
                gg = float(g[yy + n]) * float(g[xx + n])
                gm[0, 0] += gg
                gm[1, 1] += gg * xx * xx
                gm[3, 3] += gg * xx * xx * xx * xx
                gm[5, 5] += gg * xx * xx * yy * yy
        gm[2, 2] = gm[0, 3] = gm[0, 4] = gm[3, 0] = gm[4, 0] = gm[1, 1]
        gm[4, 4] = gm[3, 3]
        gm[3, 4] = gm[4, 3] = gm[5, 5]
        inv = np.linalg.inv(gm)
        self.ig = [float(inv[1, 1]), float(inv[0, 3]), float(inv[3, 3]), float(inv[5, 5])]
        k = torch.tensor(np.stack([g, xg, xxg]))  # 3 x 11
        self.register_buffer("kv", k.view(3, 1, 2 * n + 1, 1))  # vertical: smooth, y, yy
        # Horizontal, on the three vertical results t0, t1, t2 -> b1, b2, b4 (from t0), b3, b6 (from t1), b5 (from t2).
        kh = torch.zeros(6, 3, 1, 2 * n + 1)
        for out, (src, which) in enumerate([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)]):
            kh[out, src, 0] = k[which]
        self.register_buffer("kh", kh)
        border = [0.14, 0.14, 0.4472, 0.4472, 0.4472]
        for lv in range(levels + 1):
            f = 2**lv
            sg = (1.0 / (0.5**lv) - 1) * 0.5
            size = max(int(np.round(sg * 5)) | 1, 3)  # cvRound: half to even, as numpy
            gk = torch.tensor(cv2.getGaussianKernel(size, sg, cv2.CV_32F).ravel())
            self.register_buffer(f"gauss{lv}", gk)
            hh, ww = h // f, w // f
            ys, xs = torch.meshgrid(torch.arange(hh).float(), torch.arange(ww).float(), indexing="ij")
            self.register_buffer(f"xs{lv}", xs[None])
            self.register_buffer(f"ys{lv}", ys[None])
            sx, sy = torch.ones(ww), torch.ones(hh)
            for i in range(5):
                sx[i] *= border[i]
                sx[ww - 1 - i] *= border[i]
                sy[i] *= border[i]
                sy[hh - 1 - i] *= border[i]
            self.register_buffer(f"edge{lv}", (sy[:, None] * sx[None, :])[None, None])

    def level_image(self, img, lv):
        """GaussianBlur (reflect-101 border) at full size, then cv2.resize INTER_LINEAR by 1 / 2^lv."""
        g = getattr(self, f"gauss{lv}")
        p = len(g) // 2
        x = F.conv2d(F.pad(img, (0, 0, p, p), mode="reflect"), g.view(1, 1, -1, 1))
        x = F.conv2d(F.pad(x, (p, p, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
        f = 2**lv
        if f > 1:  # Linear at exactly 1 / f: the mean of the two middle pixels of every f, along each axis.
            a, b = f // 2 - 1, f // 2
            x = (x[:, :, a::f] + x[:, :, b::f]) * 0.5
            x = (x[:, :, :, a::f] + x[:, :, :, b::f]) * 0.5
        return x

    def poly_exp(self, img):
        """FarnebackPolyExp: 5 coefficients per pixel (y, x, yy, xx, xy), replicated borders."""
        n = self.n
        t = F.conv2d(F.pad(img, (0, 0, n, n), mode="replicate"), self.kv)
        b = F.conv2d(F.pad(t, (n, n, 0, 0), mode="replicate"), self.kh)
        b1, b2, b4, b3, b6, b5 = (b[:, i : i + 1] for i in range(6))
        ig11, ig03, ig33, ig55 = self.ig
        return torch.cat([b3 * ig11, b2 * ig11, b1 * ig03 + b5 * ig33, b1 * ig03 + b4 * ig33, b6 * ig55], 1)

    def matrices(self, r0, r1, flow, lv):
        """FarnebackUpdateMatrices: 5 values per pixel (G11, G12, G22, h1, h2)."""
        hh, ww = int(r0.shape[2]), int(r0.shape[3])  # constants in the traced graph
        dx, dy = flow[:, 0:1], flow[:, 1:2]
        fx, fy = getattr(self, f"xs{lv}")[None] + dx, getattr(self, f"ys{lv}")[None] + dy
        inside = ((fx >= 0) & (fx < ww - 1) & (fy >= 0) & (fy < hh - 1)).float()
        grid = torch.cat([fx * (2.0 / (ww - 1)) - 1, fy * (2.0 / (hh - 1)) - 1], 1).permute(0, 2, 3, 1)
        s = F.grid_sample(r1, grid, mode="bilinear", padding_mode="zeros", align_corners=True) * inside
        r2 = (r0[:, 0:1] - s[:, 0:1]) * 0.5
        r3 = (r0[:, 1:2] - s[:, 1:2]) * 0.5
        half = 1 - 0.5 * inside  # inside: (R0 + R1) / 2 (xy: / 4); outside: R0 (xy: R0 / 2)
        r4 = (r0[:, 2:3] + s[:, 2:3]) * half
        r5 = (r0[:, 3:4] + s[:, 3:4]) * half
        r6 = (r0[:, 4:5] + s[:, 4:5]) * half * 0.5
        r2 = r2 + r4 * dy + r6 * dx
        r3 = r3 + r6 * dy + r5 * dx
        e = getattr(self, f"edge{lv}")
        r2, r3, r4, r5, r6 = r2 * e, r3 * e, r4 * e, r5 * e, r6 * e
        return torch.cat([r4 * r4 + r6 * r6, (r4 + r5) * r6, r5 * r5 + r6 * r6, r4 * r2 + r6 * r3, r6 * r2 + r5 * r3], 1)

    def solve(self, m):
        """FarnebackUpdateFlow_Blur: 15 x 15 box mean (replicated border), then the 2 x 2 solve per pixel."""
        p = self.win // 2
        b = F.avg_pool2d(F.pad(m, (0, 0, p, p), mode="replicate"), (self.win, 1), 1)  # separable: 15 x 1, then 1 x 15
        b = F.avg_pool2d(F.pad(b, (p, p, 0, 0), mode="replicate"), (1, self.win), 1)
        g11, g12, g22, h1, h2 = (b[:, i : i + 1] for i in range(5))
        idet = 1.0 / (g11 * g22 - g12 * g12 + 1e-3)
        return torch.cat([(g11 * h2 - g12 * h1) * idet, (g22 * h1 - g12 * h2) * idet], 1)

    def forward(self, prev, cur):  # 1 x 1 x 360 x 640 each
        flow = None
        for lv in range(self.levels, -1, -1):
            r0, r1 = self.poly_exp(self.level_image(prev, lv)), self.poly_exp(self.level_image(cur, lv))
            if flow is None:
                flow = torch.zeros_like(r0[:, :2])
            else:
                flow = F.interpolate(flow, scale_factor=2.0, mode="bilinear", align_corners=False) * 2.0
            m = self.matrices(r0, r1, flow, lv)
            for i in range(self.iters):
                flow = self.solve(m)
                if i < self.iters - 1:
                    m = self.matrices(r0, r1, flow, lv)
        return flow


# ----------------------------------------------------------------------------- the whole phone graph


def site_grid_matrix():
    """export_demo.to_grid(cam, 'crop224') as a matrix (576 x 49): 7 x 7 over the 224 crop -> 18 x 32 over the frame."""
    basis = torch.eye(49).view(49, 1, 7, 7)
    cam = F.interpolate(basis, size=(224, 224), mode="bilinear", align_corners=False)[:, :, 40:184]
    cam = F.pad(cam, (16, 16))
    return F.interpolate(cam, size=(GH, GW), mode="bilinear", align_corners=False).reshape(49, GH * GW).t().contiguous()


def trunk(net, x):
    """ResNet18 up to its last feature map (B x 512 x 7 x 7)."""
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    return net.layer4(net.layer3(net.layer2(net.layer1(x))))


class Network(nn.Module):
    """fcw_lab.prepare's output (B x 6 x 224 x 224) -> risk, horizons, heat. Same arithmetic as MultiHorizon.forward
    (the pooling written out, so the last feature maps are available for the heat map)."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        w = model.head.weight.detach().mean(0)  # the weight of each pooled feature on the mean horizon logit
        self.register_buffer("w_image", (w[:512] @ model.image.fc.weight.detach()).view(1, 512, 1, 1))
        self.register_buffer("w_motion", w[512:].clone().view(1, 512, 1, 1))
        self.register_buffer("grid", site_grid_matrix())

    def forward(self, features):
        a_i, a_m = trunk(self.model.image, features[:, :3]), trunk(self.model.motion, features[:, 3:])
        pooled = torch.cat([self.model.image.fc(a_i.mean((2, 3))), a_m.mean((2, 3))], 1)
        horizons = torch.sigmoid(self.model.head(pooled))
        cam = F.relu((a_i * self.w_image).sum(1) + (a_m * self.w_motion).sum(1))  # B x 7 x 7
        heat = (cam.reshape(-1, 49) @ self.grid.t()).reshape(-1, GH, GW)
        return horizons.mean(1), horizons.reshape(-1), heat


class Features(nn.Module):
    """Two 640 x 360 RGB frames (0..255) and a 256 x 144 vehicle mask -> fcw_lab.prepare's 1 x 6 x 224 x 224.
    Follows fcw_lab.decode_clip (flow at 640 x 360, magnitude x 8 clipped, angle in half degrees, the uint8 store)
    and fcw_lab.prepare (mask, pad to a square, centre crop 224, ImageNet statistics on all six channels)."""

    def __init__(self):
        super().__init__()
        self.flow = Farneback()
        self.register_buffer("gray", torch.tensor([9798.0, 19235.0, 3735.0]).view(1, 3, 1, 1))  # cv2 RGB2GRAY, 15 bits
        self.register_buffer("area_h", _area_matrix(H, FH))  # 144 x 360
        self.register_buffer("area_w", _area_matrix(W, FW)[16:240].t().contiguous())  # 640 x 224 (centre columns)
        self.register_buffer("near_h", _nearest_matrix(H, FH))
        self.register_buffer("near_w", _nearest_matrix(W, FW)[16:240].t().contiguous())
        mean, std = L.MEAN.view(1, 3, 1, 1), L.STD.view(1, 3, 1, 1)
        self.register_buffer("mean", torch.cat([mean, mean], 1))
        self.register_buffer("std", torch.cat([std, std], 1))

    def to_gray(self, rgb):
        return torch.floor(((rgb * self.gray).sum(1, keepdim=True) + 16384.0) / 32768.0)

    def forward(self, previous, current, mask):
        flow = self.flow(self.to_gray(previous), self.to_gray(current))
        fx, fy = flow[:, 0:1], flow[:, 1:2]
        mag = torch.sqrt(fx * fx + fy * fy)
        ang = torch.atan2(fy, fx)
        ang = torch.where(ang < 0, ang + 2 * np.pi, ang) * (90.0 / np.pi)  # half degrees, 0..180
        small = torch.round(self.area_h @ current @ self.area_w)  # 1 x 3 x 144 x 224, uint8 values
        mag = torch.floor(self.area_h @ torch.clamp(mag * L.MAG_SCALE, 0.0, 255.0) @ self.area_w)
        ang = torch.floor(self.near_h @ ang @ self.near_w)
        m = (mask[:, :, :, 16:240] > 0).float()
        x = torch.cat([small * m, mag * m, ang * m, m * 255.0], 1) / 255.0
        x = F.pad(x, (0, 0, 40, 40))  # 144 rows in the middle of 224
        return (x - self.mean) / self.std


class Phone(nn.Module):
    """The shipped graph: previous, current (1 x 3 x 360 x 640, RGB 0..255), mask (1 x 1 x 144 x 256, 0..255)."""

    def __init__(self, model):
        super().__init__()
        self.features = Features()
        self.network = Network(model)

    def forward(self, previous, current, mask):
        return self.network(self.features(previous, current, mask))


# ----------------------------------------------------------------------------- reference pipeline (the benchmark's)


def cv_features(frames_bgr):
    """fcw_lab.decode_clip's features for consecutive 640 x 360 BGR frames (uint8): n - 1 rows of 144 x 256 x 6,
    mask channel left at 0."""
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    out = np.zeros((len(frames_bgr) - 1, H, W, 6), np.uint8)
    for i in range(1, len(frames_bgr)):
        flow = cv2.calcOpticalFlowFarneback(gray[i - 1], gray[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        out[i - 1, ..., :3] = cv2.cvtColor(cv2.resize(frames_bgr[i], (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        out[i - 1, ..., 3] = cv2.resize(np.clip(mag * L.MAG_SCALE, 0, 255), (W, H), interpolation=cv2.INTER_AREA)
        out[i - 1, ..., 4] = cv2.resize(ang * 180 / np.pi / 2, (W, H), interpolation=cv2.INTER_NEAREST)
    return out


def masks(yolo, frames_bgr):
    """YOLOv8m-seg on 640 x 360 frames as fcw_lab.add_vehicles: (polygon mask, box mask), each n x 144 x 256 uint8,
    and the vehicle boxes (640 x 360 pixels)."""
    seg, box, boxes_all = [], [], []
    for result in yolo.predict(frames_bgr, imgsz=640, conf=0.25, verbose=False):
        a, b, boxes = np.zeros((FH, FW), np.uint8), np.zeros((FH, FW), np.uint8), []
        if result.boxes is not None and len(result.boxes):
            classes = result.boxes.cls.int().tolist()
            polygons = result.masks.xy if result.masks is not None else [None] * len(classes)
            for cls, xyxy, polygon in zip(classes, result.boxes.xyxy.tolist(), polygons):
                if yolo.names[cls] not in L.VEHICLES:
                    continue
                boxes.append([round(v, 1) for v in xyxy])
                x0, y0, x1, y1 = (int(round(v)) for v in xyxy)
                b[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = 255
                if polygon is not None and len(polygon) >= 3:
                    cv2.fillPoly(a, [np.round(polygon).astype(np.int32)], 255)
        seg.append(cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST))
        box.append(cv2.resize(b, (W, H), interpolation=cv2.INTER_NEAREST))
        boxes_all.append(boxes)
    return np.stack(seg), np.stack(box), boxes_all


def smooth_last(raw):
    """fcw_lab.smooth at the last of three frames."""
    return float(np.dot(raw[-3:], SMOOTH))


def test_clip_list(which):
    """Official test clips: (id, part, label, path). which: 'subset' = every 3rd test-private clip by id (the student
    export's subset, edge/bench/bench.py), 'all' = the 1,344 clips."""
    rows = []
    for part in ("test-public", "test-private"):
        for label, name in ((1, "positive"), (0, "negative")):
            for p in sorted((NEXAR / part / name).glob("*.mp4")):
                rows.append((p.stem, part, label, str(p)))
    if which == "subset":
        rows = sorted((r for r in rows if r[1] == "test-private"), key=lambda r: r[0])[::3]
    return rows


def last_frames(path, count):
    """The last `count` frames at 10 fps that fcw_lab.decode_clip keeps for a test clip (the clip's end and every
    `step`-th frame before it), resized to 640 x 360 (INTER_AREA), BGR. Oldest first."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / L.FPS_OUT))
    end = n - 1
    start = max(0, end - L.T_MAX * step)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    kept, at = [], start
    while at <= end:
        ok, frame = cap.read()
        if not ok:
            break
        if (end - at) % step == 0:
            kept.append(cv2.resize(frame, (FW, FH), interpolation=cv2.INTER_AREA))
            kept = kept[-count:]
        at += 1
    cap.release()
    return kept, fps


def features():
    """Inputs for the checks, one .npz per clip in work/export/zwager/inputs (skips clips already there)."""
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--clips", default="subset", choices=["subset", "all"])
    args = ap.parse_args()
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    (OUT / "inputs").mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(OUT / "weights" / "yolov8m-seg.pt"))
    subset = {r[0] for r in test_clip_list("subset")}
    rows, t0 = test_clip_list(args.clips), time.time()
    for k, (cid, part, label, path) in enumerate(rows):
        dest = OUT / "inputs" / f"test_{cid}.npz"
        if dest.exists():
            continue
        frames, _ = last_frames(path, 4)
        if len(frames) < 4:
            print("skipped (too short)", cid, flush=True)
            continue
        feats = cv_features(frames)
        seg, box, boxes = masks(yolo, frames[1:])
        keep = {"frames": np.stack(frames)[..., ::-1]} if cid in subset else {}  # RGB; only the Core ML subset
        np.savez(dest, feats=feats, seg=seg, box=box, label=label, part=part, boxes=json.dumps(boxes), **keep)
        if (k + 1) % 20 == 0 or k + 1 == len(rows):
            print(f"{k + 1}/{len(rows)} test clips, {time.time() - t0:.0f} s", flush=True)
    # The demo clips of the site, whole: every 10 fps frame pair (for the phone parity tool's reference traces).
    for cid in DEMO_CLIPS:
        dest = OUT / "inputs" / f"demo_{cid}.npz"
        if dest.exists():
            continue
        cap = cv2.VideoCapture(str(DEMO / f"clip_{cid}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step, frames, at_all, at = max(1, round(fps / L.FPS_OUT)), [], [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if at % step == 0:
                frames.append(cv2.resize(frame, (FW, FH), interpolation=cv2.INTER_AREA))
                at_all.append(at)
            at += 1
        cap.release()
        feats = cv_features(frames)
        seg, box, boxes = masks(yolo, frames[1:])
        np.savez(
            dest,
            frames=np.stack(frames)[..., ::-1],
            feats=feats,
            seg=seg,
            box=box,
            t=np.array(at_all[1:]) / fps,
            fps=fps,
            boxes=json.dumps(boxes),
        )
        print("demo", cid, len(frames), "frames at 10 fps,", fps, "fps source", flush=True)


def with_mask(feats, mask):
    x = feats.copy()
    x[..., 5] = mask
    return x


def check():
    """PyTorch only: the phone graph against the benchmark pipeline, AP by mask kind, heat against autograd.
    Writes work/export/zwager/reference.npz (for the Mac check) and work/results/raw/zwager_coreml_check.json."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    torch.set_num_threads(4)
    model = load_horizons()
    net, phone = Network(model).eval(), Phone(model).eval()
    report, t0 = {"date": time.strftime("%Y-%m-%d"), "torch": torch.__version__, "opencv": cv2.__version__}, time.time()

    def risks(x_u8):
        with torch.no_grad():
            return net(L.prepare(torch.from_numpy(x_u8), False).float())

    # 1. The wrapper's arithmetic = the benchmark's (MultiHorizon.forward -> sigmoid -> mean).
    files = sorted((OUT / "inputs").glob("test_*.npz"))
    d0 = np.load(files[0])
    x0 = L.prepare(torch.from_numpy(with_mask(d0["feats"], d0["seg"])), False).float()
    with torch.no_grad():
        a, b = torch.sigmoid(model(x0)).mean(1), net(x0)[0]
    report["wrapper_vs_benchmark_code_max_abs_diff"] = float((a - b).abs().max())

    # 2. Heat: closed form = autograd gradient x activation of the mean logit on the two last feature maps.
    x = x0[:1].clone().requires_grad_(True)  # the image trunk is frozen: gradients need a differentiable input
    a_i, a_m = trunk(model.image, x[:, :3]), trunk(model.motion, x[:, 3:])
    a_i.retain_grad(), a_m.retain_grad()
    pooled = torch.cat([model.image.fc(a_i.mean((2, 3))), a_m.mean((2, 3))], 1)
    model.head(pooled).mean().backward()
    auto = F.relu((a_i.grad * a_i).sum(1) + (a_m.grad * a_m).sum(1)) * 49
    with torch.no_grad():
        closed = F.relu((a_i * net.w_image).sum(1) + (a_m * net.w_motion).sum(1))
        grid = F.interpolate(closed[:, None], size=(224, 224), mode="bilinear", align_corners=False)[:, :, 40:184]
        grid = F.interpolate(F.pad(grid, (16, 16)), size=(GH, GW), mode="bilinear", align_corners=False)[:, 0]
        report["heat"] = {
            "closed_form_vs_autograd_rel_max": float((auto - closed).abs().max() / closed.abs().max().clamp(min=1e-9)),
            "grid_matrix_vs_site_to_grid_max_abs": float((net(x)[2] - grid.clamp(min=0)).abs().max()),
        }
    print("heat", report["heat"], flush=True)

    # 3. Scores by mask kind on every test clip built (smoothed over the last three frames, as the benchmark).
    saved = np.load("release/report_zoo_scores.npz")
    system = "3rd place + time horizons (NeurIPS 2025)"
    rows = []
    for f in files:
        d = np.load(f)
        cid, part = f.stem[5:], str(d["part"])
        row = {"id": cid, "part": part, "label": int(d["label"]), "subset": "frames" in d.files}
        for kind, mask in (("seg", d["seg"]), ("box", d["box"]), ("whole", np.full_like(d["seg"], 255))):
            row[kind] = smooth_last(risks(with_mask(d["feats"], mask))[0].numpy())
        key = f"{system}|{part}|{cid}_0"
        row["saved"] = float(saved[key][-1]) if key in saved.files else None
        rows.append(row)
    y = np.array([r["label"] for r in rows])

    def metric(sel, kind):
        yy, s = y[sel], np.array([r[kind] for r in rows])[sel]
        pos, neg = s[yy == 1], s[yy == 0]
        return {
            "clips": int(sel.sum()),
            "collisions": int(yy.sum()),
            "AP": float(average_precision_score(yy, s)),
            "AUC": float(roc_auc_score(yy, s)),
            "warn_80_recall": float(np.quantile(pos, 0.2)),
            "danger_5_false": float(np.quantile(neg, 0.95)),
            "false_rate_at_80_recall": float((neg >= np.quantile(pos, 0.2)).mean()),
            "recall_at_5_false": float((pos > np.quantile(neg, 0.95)).mean()),
        }

    everything, sub = np.ones(len(rows), bool), np.array([r["subset"] for r in rows])
    have = np.array([r["saved"] is not None for r in rows])
    report["masks"] = {
        "what": "risk of a clip = fcw_lab.smooth at its last frame (weights 0.2, 0.3, 0.5 over the last three 10 fps "
        "frames); seg = YOLOv8m-seg polygons (the benchmark's input), box = the same detections as filled boxes "
        "(what a phone detector can give), whole = mask everywhere; saved = the Colab scores of the benchmark",
        "built_clips": {k: metric(everything, k) for k in ("seg", "box", "whole")},
        "subset": {k: metric(sub, k) for k in ("seg", "box", "whole")},
        "saved_same_clips": metric(have, "saved") if have.any() else None,
        "saved_subset": metric(sub & have, "saved") if (sub & have).any() else None,
        "seg_vs_saved_mean_abs": float(np.mean([abs(r["seg"] - r["saved"]) for r in rows if r["saved"] is not None])),
        "seg_vs_saved_max_abs": float(np.max([abs(r["seg"] - r["saved"]) for r in rows if r["saved"] is not None])),
        "box_vs_seg_mean_abs": float(np.mean([abs(r["box"] - r["seg"]) for r in rows])),
        "box_vs_seg_max_abs": float(np.max([abs(r["box"] - r["seg"]) for r in rows])),
    }
    print(json.dumps(report["masks"], indent=1), flush=True)

    # 4. The phone graph (in-graph flow and preprocessing, PyTorch FP32) against the benchmark pipeline, on the
    #    subset: every one of its 3 x 226 frame pairs. Also the reference outputs for the Mac check.
    ref = {"id": [], "label": [], "pair": [], "risk_cv": [], "risk_graph": [], "horizons_graph": [], "heat_graph": []}
    flow_err, feat_err = [], []
    sub_files = [f for f in files if "frames" in np.load(f).files]
    for n, f in enumerate(sub_files):
        d = np.load(f)
        frames = torch.from_numpy(np.ascontiguousarray(d["frames"])).permute(0, 3, 1, 2).float()  # 4 x 3 x 360 x 640
        want = L.prepare(torch.from_numpy(with_mask(d["feats"], d["seg"])), False).float()
        r_cv = risks(with_mask(d["feats"], d["seg"]))[0].numpy()
        for i in range(3):
            mask = torch.from_numpy(d["seg"][i])[None, None].float()
            with torch.no_grad():
                got = phone.features(frames[i : i + 1], frames[i + 1 : i + 2], mask)
                risk, hz, heat = phone.network(got)
            feat_err.append(float((got - want[i : i + 1]).abs().mean()))
            if n < 20 and i == 2:  # the flow itself, against OpenCV
                bgr = [np.ascontiguousarray(d["frames"][j][..., ::-1]) for j in (2, 3)]
                g = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in bgr]
                cvf = cv2.calcOpticalFlowFarneback(g[0], g[1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
                with torch.no_grad():
                    mine = phone.features.flow(*(torch.from_numpy(v)[None, None].float() for v in g))[0].permute(1, 2, 0)
                e = np.abs(mine.numpy() - cvf)
                flow_err.append((float(e.mean()), float(e.max()), float(np.abs(cvf).mean())))
            ref["id"].append(f.stem[5:])
            ref["label"].append(int(d["label"]))
            ref["pair"].append(i)
            ref["risk_cv"].append(float(r_cv[i]))
            ref["risk_graph"].append(float(risk[0]))
            ref["horizons_graph"].append(hz.numpy())
            ref["heat_graph"].append(heat[0].numpy())
        if (n + 1) % 40 == 0:
            print(f"graph vs benchmark {n + 1}/{len(sub_files)} clips, {time.time() - t0:.0f} s", flush=True)
    diff = np.abs(np.array(ref["risk_graph"]) - np.array(ref["risk_cv"]))
    ids = sorted(set(ref["id"]))
    by = {c: [k for k, v in enumerate(ref["id"]) if v == c] for c in ids}
    lab = np.array([ref["label"][by[c][0]] for c in ids])
    s_graph = np.array([smooth_last(np.array(ref["risk_graph"])[by[c]]) for c in ids])
    s_cv = np.array([smooth_last(np.array(ref["risk_cv"])[by[c]]) for c in ids])
    report["graph_vs_benchmark_pipeline"] = {
        "what": "the shipped graph in PyTorch FP32 (flow, resizes and prepare inside) against cv2 Farneback + "
        "fcw_lab.prepare + the network, same frames and YOLOv8m-seg mask",
        "frame_pairs": len(diff),
        "risk_max_abs_diff": float(diff.max()),
        "risk_mean_abs_diff": float(diff.mean()),
        "risk_p99_abs_diff": float(np.quantile(diff, 0.99)),
        "features_mean_abs_diff_normalised_units": float(np.mean(feat_err)),
        "flow_vs_opencv_px": {
            "pairs": len(flow_err),
            "mean_abs": float(np.mean([e[0] for e in flow_err])),
            "max_abs": float(np.max([e[1] for e in flow_err])),
            "mean_flow_size": float(np.mean([e[2] for e in flow_err])),
        },
        "AP_graph": float(average_precision_score(lab, s_graph)),
        "AP_benchmark_pipeline": float(average_precision_score(lab, s_cv)),
        "AUC_graph": float(roc_auc_score(lab, s_graph)),
        "AUC_benchmark_pipeline": float(roc_auc_score(lab, s_cv)),
        "clips": len(ids),
    }
    print(json.dumps(report["graph_vs_benchmark_pipeline"], indent=1), flush=True)
    np.savez(
        OUT / "reference.npz",
        id=np.array(ref["id"]),
        label=np.array(ref["label"]),
        pair=np.array(ref["pair"]),
        risk_cv=np.array(ref["risk_cv"], np.float32),
        risk_graph=np.array(ref["risk_graph"], np.float32),
        horizons_graph=np.stack(ref["horizons_graph"]).astype(np.float32),
        heat_graph=np.stack(ref["heat_graph"]).astype(np.float32),
    )

    # 5. The demo clips: per-frame risk (benchmark pipeline; seg and box masks) for the phone parity tool.
    demo = {}
    for cid in DEMO_CLIPS:
        d = np.load(OUT / "inputs" / f"demo_{cid}.npz")
        demo[cid] = {"t": [round(float(v), 3) for v in d["t"]]}
        for kind in ("seg", "box"):
            raw = np.concatenate([risks(with_mask(d["feats"][s : s + 32], d[kind][s : s + 32]))[0].numpy() for s in range(0, len(d["feats"]), 32)])
            demo[cid][f"raw_{kind}"] = [round(float(v), 4) for v in raw]
            demo[cid][f"smooth_{kind}"] = [round(float(v), 4) for v in L.smooth(raw)]
    (OUT / "demo_traces_torch.json").write_text(json.dumps(demo))
    report["seconds"] = round(time.time() - t0, 1)
    Path("work/results/raw").mkdir(parents=True, exist_ok=True)
    Path("work/results/raw/zwager_coreml_check.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "clip_scores.json").write_text(json.dumps(rows))
    print("wrote work/results/raw/zwager_coreml_check.json", flush=True)


# ----------------------------------------------------------------------------- Core ML


def export():
    """Core ML FP32 and FP16 mlprogram (iOS 16). In the FP16 package only the two ResNet18 and what follows them are
    FP16: optical flow solves a 2 x 2 system per pixel from products of image derivatives and warps with sub-pixel
    coordinates, which half precision cannot hold."""
    import coremltools as ct

    torch.set_num_threads(4)
    model = Phone(load_horizons()).eval()
    d = np.load(sorted((OUT / "inputs").glob("demo_*.npz"))[0])
    fr = torch.from_numpy(np.ascontiguousarray(d["frames"][:2])).permute(0, 3, 1, 2).float()
    example = (fr[0:1], fr[1:2], torch.from_numpy(d["seg"][0])[None, None].float())
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    memo = {}

    def after_resnet(op):
        """True for the ResNet18 stems (a 64 x 3 x 7 x 7 convolution) and every op that depends on one."""
        stack, seen = [op], []
        while stack:
            o = stack.pop()
            if o.name in memo:
                if memo[o.name]:
                    break
                continue
            seen.append(o)
            if o.op_type == "conv" and tuple(o.weight.shape) == (64, 3, 7, 7):
                memo[o.name] = True
                break
            for v in o.inputs.values():
                for var in v if isinstance(v, (list, tuple)) else [v]:
                    if getattr(var, "op", None) is not None:
                        stack.append(var.op)
        else:
            for o in seen:
                memo.setdefault(o.name, False)
            return False
        memo[op.name] = True
        return True

    report = {"coremltools": ct.__version__, "torch": torch.__version__, "packages": {}}
    for name, precision in (
        ("fp32", ct.precision.FLOAT32),
        ("fp16", ct.transform.FP16ComputePrecision(op_selector=after_resnet)),
    ):
        t, memo = time.time(), {}
        m = ct.convert(
            traced,
            inputs=[
                ct.ImageType(name="previous", shape=(1, 3, FH, FW), color_layout=ct.colorlayout.RGB),
                ct.ImageType(name="current", shape=(1, 3, FH, FW), color_layout=ct.colorlayout.RGB),
                ct.ImageType(name="mask", shape=(1, 1, H, W), color_layout=ct.colorlayout.GRAYSCALE),
            ],
            outputs=[ct.TensorType(name="risk"), ct.TensorType(name="horizons"), ct.TensorType(name="heat")],
            convert_to="mlprogram",
            compute_precision=precision,
            minimum_deployment_target=ct.target.iOS16,
        )
        m.short_description = (
            "FCW risk from two frames 0.1 s apart + a vehicle mask: Zwager two-frame network with four time-horizon "
            "heads. Farneback optical flow and all preprocessing are inside the graph."
        )
        m.input_description["previous"] = "frame 0.1 s before `current`, 640 x 360, RGB"
        m.input_description["current"] = "newest frame, 640 x 360, RGB"
        m.input_description["mask"] = "vehicle mask 256 x 144, gray: > 0 where a vehicle is"
        m.output_description["risk"] = "mean of the four horizon probabilities, shape [1]; smooth outside (0.2, 0.3, 0.5)"
        m.output_description["horizons"] = "P(collision within 0.5, 1.0, 1.5, 2.0 s), shape [4]"
        m.output_description["heat"] = "evidence map [1,18,32] >= 0 over the whole frame, row 0 = top"
        path = OUT / f"zwager_horizons_{name}.mlpackage"
        m.save(str(path))
        spec = ct.models.MLModel(str(path), skip_model_load=True).get_spec()
        report["packages"][name] = {
            "file": path.name,
            "bytes": sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
            "inputs": [i.name for i in spec.description.input],
            "outputs": [(o.name, list(o.type.multiArrayType.shape)) for o in spec.description.output],
            "spec_version": spec.specificationVersion,
            "seconds": round(time.time() - t, 1),
        }
        print("saved", json.dumps(report["packages"][name]), flush=True)
    (OUT / "export_spec.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    torch.manual_seed(0)
    {"features": features, "check": check, "export": export}[sys.argv[1]]()

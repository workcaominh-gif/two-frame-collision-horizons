"""FCW lab: early collision prediction on the Nexar dashcam dataset.

Hypothesis (research project):
  1. Model  - Nexar 3rd place "Two Frames Is All You Need" (M. Zwager): vehicle mask + motion + image,
              two ResNet18 branches, one linear head. Small enough for a phone.
  2. Training - RiskProp (CVPR 2026, arXiv 2603.27165): label only the collision frame; risk spreads back
              through "next frame is the target" and "risk rises over time" rules.
  3. Scoring - false alarms capped (NeurIPS 2025, arXiv 2510.22260): partial AUC up to a false-alarm rate,
              plus false alarms per hour against catches at least 1 s early.
  Compared with: time to collision from box growth (the app's rule), and both combined.

This file is our own implementation written from the papers and the write-up, not the authors' code.
Deviations from the 3rd-place write-up are marked "DEVIATION".
"""

import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

FPS_OUT = 10  # Frames kept per second (source is 30 fps: every 3rd frame, so flow spans 0.1 s as in the write-up).
T_MAX = 50  # 5 s per clip.
W, H = 256, 144  # Stored picture size (16:9). Padded to 256 x 256, cropped to 224 for ResNet18.
FLOW_W, FLOW_H = 640, 360
MAG_SCALE = 8.0  # DEVIATION: flow magnitude kept absolute (32 px at 640 wide = 255), not min-max per frame.
VEHICLES = {
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
}  # COCO names (the write-up's "motorbike" matches nothing in COCO).
PATH_FRACTION = 0.18  # Lead vehicle: box centre within this share of the width from the middle (fcw/ttc.py).
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------- metadata and split


def _number(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_metadata(data_dir):
    """Rows for train/positive and train/negative (Hugging Face videofolder: a metadata.csv in each folder)."""
    import pandas as pd

    rows = []
    for label, name in ((1, "positive"), (0, "negative")):
        folder = Path(data_dir) / "train" / name
        meta = pd.read_csv(folder / "metadata.csv")
        column = "file_name" if "file_name" in meta.columns else meta.columns[0]
        for r in meta.to_dict("records"):
            rows.append(
                dict(
                    id=Path(str(r[column])).stem,
                    path=str(folder / str(r[column])),
                    label=label,
                    event=_number(r.get("time_of_event")),
                    alert=_number(r.get("time_of_alert")),
                    light=r.get("light_conditions"),
                    weather=r.get("weather"),
                    scene=r.get("scene"),
                )
            )
    df = pd.DataFrame(rows)
    assert df.id.is_unique, "duplicate video ids"
    assert df[df.label == 1].event.notna().all(), "a positive video has no time_of_event"
    return df


def make_split(df, seed=42, val=0.1, test=0.2):
    """By video, stratified by label. Fixed once: the test part is scored only for the final table."""
    rng = random.Random(seed)
    split = {}
    for label in (0, 1):
        ids = sorted(df[df.label == label].id)
        rng.shuffle(ids)
        n_test, n_val = round(len(ids) * test), round(len(ids) * val)
        for i, x in enumerate(ids):
            split[x] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split


# ----------------------------------------------------------------------------- time to collision (the app's rule)


class TTCEstimator:
    """Same as ios/DistanceCamera/WarningRules.swift: TTC = 1 / slope of log(box height), least squares over
    the last 0.6 s of one vehicle, minus the fit's age. None = unknown, inf = not closing."""

    WINDOW, MIN_SPAN, MIN_SAMPLES = 0.6, 0.3, 4

    def __init__(self):
        self.samples = []

    def reset(self):
        self.samples = []

    def update(self, height, now):
        self.samples = [s for s in self.samples if now - s[0] <= self.WINDOW + 1e-6]
        if height is None or height <= 1:
            return None
        self.samples.append((now, math.log(height)))
        if len(self.samples) < self.MIN_SAMPLES or now - self.samples[0][0] < self.MIN_SPAN - 1e-6:
            return None
        ts = np.array([s[0] for s in self.samples])
        ys = np.array([s[1] for s in self.samples])
        mt, my = ts.mean(), ys.mean()
        den = ((ts - mt) ** 2).sum()
        if den < 1e-9:
            return None
        slope = ((ts - mt) * (ys - my)).sum() / den
        return max(0.05, 1 / slope - (now - mt)) if slope > 1e-3 else math.inf


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def lead_box(boxes, width):
    """The vehicle ahead: centre near the middle of the picture, the lowest box wins (nearest)."""
    best = None
    for b in boxes:
        if abs((b[0] + b[2]) / 2 - width / 2) <= PATH_FRACTION * width and (best is None or b[3] > best[3]):
            best = b
    return best


def ttc_series(boxes_per_frame, times, width):
    """TTC per frame from detections only (no tracker): the lead is the same vehicle while its box overlaps
    the previous lead's (IoU >= 0.3). Encoded as in the app's replay output: -1 unknown, 999 not closing."""
    estimator, previous, out = TTCEstimator(), None, []
    for boxes, t in zip(boxes_per_frame, times):
        lead = lead_box(boxes, width)
        if lead is not None and previous is not None and _iou(lead, previous) < 0.3:
            estimator.reset()
        value = estimator.update(None if lead is None else lead[3] - lead[1], t)
        if lead is not None:
            previous = lead
        out.append(-1.0 if value is None else 999.0 if math.isinf(value) else float(value))
    return out


def ttc_risk(ttc, warn=2.5, softness=0.5):
    """Score in [0, 1] from TTC, for ranking against the learned models (fcw/ttc.py)."""
    ttc = np.asarray(ttc, dtype=np.float64)
    risk = 1 / (1 + np.exp(-(warn - np.clip(ttc, 0, 50)) / softness))
    return np.where((ttc < 0) | (ttc >= 999), 0.0, risk)


# ----------------------------------------------------------------------------- features (3rd-place inputs)


def _window_end(path_id, n_frames, step, index, count):
    """Negative clips: `count` windows spread over the video, each at a position fixed by the video's id."""
    rng = random.Random(int(hashlib.sha256(f"{path_id}:{index}".encode()).hexdigest()[:8], 16))
    need = T_MAX * step + step
    part = n_frames // count
    lo, hi = index * part + need, (index + 1) * part - 1
    return min(n_frames - 1, rng.randint(lo, hi) if hi > lo else max(need, hi))


def decode_clip(path, label, event, index=0, count=1):
    """Frames at 10 fps for one clip, with flow to the frame 0.1 s earlier.
    Positive: the 5 s that end at the collision. Negative: a 5 s window of normal driving.
    Returns None when the video cannot give at least 1 s."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / FPS_OUT))
    end = min(n - 1, int(round(event * fps))) if label == 1 else _window_end(Path(path).stem, n, step, index, count)
    start = max(0, end - T_MAX * step)  # One extra frame before the first kept one, for its flow.
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    kept, at = [], start
    while at <= end:
        ok, frame = cap.read()
        if not ok:
            break
        if (end - at) % step == 0:
            kept.append((at, frame))
        at += 1
    cap.release()
    if len(kept) < FPS_OUT + 1:
        return None
    last = kept[-1][0]
    small = [cv2.resize(f, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA) for _, f in kept]
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in small]
    features = np.zeros((len(kept) - 1, H, W, 6), np.uint8)  # RGB, flow magnitude, flow angle, vehicle mask.
    for i in range(1, len(kept)):
        flow = cv2.calcOpticalFlowFarneback(gray[i - 1], gray[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        features[i - 1, ..., :3] = cv2.cvtColor(
            cv2.resize(small[i], (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )
        features[i - 1, ..., 3] = cv2.resize(np.clip(mag * MAG_SCALE, 0, 255), (W, H), interpolation=cv2.INTER_AREA)
        features[i - 1, ..., 4] = cv2.resize(ang * 180 / np.pi / 2, (W, H), interpolation=cv2.INTER_NEAREST)
    times = [(at - last) / fps for at, _ in kept[1:]]  # Seconds before the clip's end (0 = the collision).
    return dict(features=features, frames=small[1:], times=times, fps=fps)


def add_vehicles(clip, yolo, batch=25):
    """Vehicle mask (YOLO segmentation) into channel 5, and TTC of the vehicle ahead from the boxes."""
    names, boxes_per_frame = yolo.names, []
    for s in range(0, len(clip["frames"]), batch):
        for k, result in enumerate(yolo.predict(clip["frames"][s : s + batch], imgsz=640, conf=0.25, verbose=False)):
            mask = np.zeros((FLOW_H, FLOW_W), np.uint8)
            boxes = []
            if result.boxes is not None and len(result.boxes):
                classes = result.boxes.cls.int().tolist()
                polygons = result.masks.xy if result.masks is not None else [None] * len(classes)
                for cls, box, polygon in zip(classes, result.boxes.xyxy.tolist(), polygons):
                    if names[cls] not in VEHICLES:
                        continue
                    boxes.append(box)
                    if polygon is not None and len(polygon) >= 3:
                        cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)
            clip["features"][s + k, ..., 5] = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
            boxes_per_frame.append(boxes)
    clip["ttc"] = ttc_series(boxes_per_frame, clip["times"], FLOW_W)
    clip["vehicles"] = [len(b) for b in boxes_per_frame]


def build_features(df, split, feat_dir, yolo, negative_windows=2, workers=4, log=print):
    """One .npy (frames x 144 x 256 x 6, uint8) and one .json per clip. Skips clips already done."""
    feat_dir = Path(feat_dir)
    feat_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for r in df.itertuples():
        for index in range(1 if r.label == 1 else negative_windows):
            if not (feat_dir / f"{r.id}_{index}.json").exists():
                tasks.append((r, index))
    log(f"clips to build: {len(tasks)}")
    started, done = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(tasks), 16):
            chunk = tasks[s : s + 16]
            decoded = pool.map(
                lambda t: decode_clip(
                    t[0].path, t[0].label, t[0].event, t[1], 1 if t[0].label == 1 else negative_windows
                ),
                chunk,
            )
            for (r, index), clip in zip(chunk, decoded):
                done += 1
                meta = dict(id=r.id, index=index, label=int(r.label), split=split[r.id], frames=0)
                if clip is not None:
                    add_vehicles(clip, yolo)
                    np.save(feat_dir / f"{r.id}_{index}.npy", clip["features"])
                    known = r.label == 1 and r.alert is not None and r.alert == r.alert  # Not missing (NaN).
                    alert = float(r.alert - r.event) if known else None  # Seconds before the collision.
                    meta.update(
                        frames=len(clip["times"]),
                        times=clip["times"],
                        ttc=clip["ttc"],
                        vehicles=clip["vehicles"],
                        alert=alert,
                        light=str(r.light),
                        weather=str(r.weather),
                        scene=str(r.scene),
                    )
                (feat_dir / f"{r.id}_{index}.json").write_text(json.dumps(meta))
            rate = done / (time.time() - started)
            log(
                f"{done}/{len(tasks)} clips, {rate:.2f} clips/s, {(len(tasks) - done) / max(rate, 1e-9) / 60:.0f} min left"
            )


def load_clips(feat_dir, part):
    clips = []
    for path in sorted(Path(feat_dir).glob("*.json")):
        meta = json.loads(path.read_text())
        if meta["split"] == part and meta["frames"] >= FPS_OUT:
            meta["array"] = str(path.with_suffix(".npy"))
            clips.append(meta)
    return clips


# ----------------------------------------------------------------------------- model (3rd place)


class TwoStream(nn.Module):
    """Image branch: ResNet18 (ImageNet), frozen except a new 512 -> 512 layer; it sees the frame only where
    vehicles are. Motion branch: ResNet18 on (flow magnitude, flow angle, mask), flow only where vehicles are.
    Head: linear (512 + 512) -> 1 logit per frame."""

    def __init__(self):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT
        self.image = torchvision.models.resnet18(weights=weights)
        for p in self.image.parameters():
            p.requires_grad = False
        self.image.fc = nn.Linear(512, 512)
        self.motion = torchvision.models.resnet18(weights=weights)
        self.motion.fc = nn.Identity()
        self.head = nn.Linear(1024, 1)

    def train(self, mode=True):
        super().train(mode)
        for m in self.image.modules():  # Frozen trunk: keep its batch-norm statistics.
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):  # x: N x 6 x 224 x 224 (prepare()).
        return self.head(torch.cat([self.image(x[:, :3]), self.motion(x[:, 3:])], 1)).squeeze(1)


def prepare(batch, train, flip=None, offset=None):
    """uint8 N x 144 x 256 x 6 (on the device) -> float N x 6 x 224 x 224: masked, padded to a square,
    cropped, normalised (ImageNet statistics on both branches, as in the write-up)."""
    x = batch.float()
    if flip is not None:  # Per sample; the flow direction is mirrored with the picture.
        mirrored = torch.flip(x, dims=[2])
        mirrored[..., 4] = torch.remainder(90 - mirrored[..., 4], 180)
        x = torch.where(flip.view(-1, 1, 1, 1), mirrored, x)
    mask = (x[..., 5:6] > 0).float()
    image = x[..., :3] / 255 * mask
    motion = torch.cat([x[..., 3:5] / 255 * mask, mask], -1)
    x = torch.cat([image, motion], -1).permute(0, 3, 1, 2)
    x = F.pad(x, (0, 0, (W - H) // 2, W - H - (W - H) // 2))  # 256 x 256, picture in the middle.
    oy, ox = offset if offset is not None else ((W - 224) // 2, (W - 224) // 2)
    x = x[:, :, oy : oy + 224, ox : ox + 224]
    mean, std = MEAN.to(x.device), STD.to(x.device)
    return torch.cat([(x[:, :3] - mean) / std, (x[:, 3:] - mean) / std], 1)


def _arrays(clips):
    return {c["array"]: np.load(c["array"], mmap_mode="r") for c in clips}


def _augment(n, device, train):
    if not train:
        return None, None
    return torch.rand(n, device=device) < 0.5, (random.randint(0, W - 224), random.randint(0, W - 224))


# ----------------------------------------------------------------------------- training


def _optimizer(model, lr):
    return torch.optim.AdamW(
        [
            {"params": model.image.fc.parameters(), "lr": lr * 0.1},
            {"params": model.motion.parameters(), "lr": lr * 0.1},
            {"params": model.head.parameters(), "lr": lr},
        ],
        lr=lr,
    )


def train_binary(model, clips, device, epochs=15, batch=32, per_clip=4, lr=1e-3, log=print, each_epoch=None):
    """The write-up's training: frames between the alert and the collision are 1, normal driving is 0,
    frames before the alert are not used. DEVIATION: 4 random frames per clip per epoch (the write-up: 1)."""
    arrays, opt = _arrays(clips), _optimizer(model, lr)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    eligible = []
    for c in clips:
        alert = c.get("alert") if c.get("alert") is not None else -1.5
        frames = [i for i, t in enumerate(c["times"]) if c["label"] == 0 or t >= alert]
        if frames:
            eligible.append((c, frames))
    for epoch in range(epochs):
        model.train()
        samples = [(c, random.choice(frames)) for c, frames in eligible for _ in range(per_clip)]
        random.shuffle(samples)
        total = 0.0
        for s in range(0, len(samples), batch):
            part = samples[s : s + batch]
            x = torch.from_numpy(np.stack([arrays[c["array"]][i] for c, i in part])).to(device)
            y = torch.tensor([float(c["label"]) for c, _ in part], device=device)
            flip, offset = _augment(len(part), device, True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(prepare(x, True, flip, offset)).float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(part)
        log(f"binary epoch {epoch + 1}/{epochs} loss {total / len(samples):.4f}")
        if each_epoch:
            each_epoch(epoch)


def riskprop_loss(z, labels, times, anchor0, lambda_reg=1.5, lambda_mono=1.1, delta0=0.01):
    """z: B x K logits of K frames in time order. labels: B (1 = the clip ends at a collision).
    times: B x K seconds before the clip's end. anchor0: B, the first frame is known to be safe.
    - BCE only at anchors: collision frame = 1, first frame = 0; every frame of normal driving = 0.
    - Future-frame regularisation: each logit is pulled to the next frame's (held fixed), so risk flows back.
    - Adaptive monotonic constraint: risk should not fall over time; the margin grows with the time gap and
      with how far the two scores are from the batch's mean risk."""
    a = torch.sigmoid(z)
    positive = labels > 0.5
    bce = z.new_zeros(())
    if (~positive).any():
        bce = bce + F.binary_cross_entropy_with_logits(z[~positive], torch.zeros_like(z[~positive]))
    reg = mono = z.new_zeros(())
    if positive.any():
        zp, ap, tp = z[positive], a[positive], times[positive]
        bce = bce + F.binary_cross_entropy_with_logits(zp[:, -1], torch.ones_like(zp[:, -1]))
        first = anchor0[positive]
        if first.any():
            bce = bce + F.binary_cross_entropy_with_logits(zp[first, 0], torch.zeros_like(zp[first, 0]))
        reg = ((zp[:, 1:].detach() - zp[:, :-1]) ** 2).mean()
        k = zp.shape[1]
        i, j = torch.triu_indices(k, k, 1, device=z.device)
        c = (2 * (ap - ap.mean()).abs()).detach()
        delta = delta0 * (tp[:, j] - tp[:, i]) * (c[:, i] + c[:, j]) / 2
        mono = F.relu(ap[:, i] - ap[:, j] + delta).mean()
    return bce + lambda_reg * reg + lambda_mono * mono, dict(bce=bce.item(), reg=reg.item(), mono=mono.item())


def _clip_frames(n, k):
    """K frame indices in time order: always the first and the last, the rest at random."""
    if n <= k:
        return sorted(random.choices(range(n), k=k - 2) + [0, n - 1])
    return sorted(random.sample(range(1, n - 1), k - 2) + [0, n - 1])


def train_riskprop(model, clips, device, epochs=15, batch=8, k=12, lr=1e-3, log=print, each_epoch=None):
    arrays, opt = _arrays(clips), _optimizer(model, lr)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    for epoch in range(epochs):
        model.train()
        order = random.sample(clips, len(clips))
        sums, steps = {}, 0
        for s in range(0, len(order), batch):
            part = order[s : s + batch]
            picks = [_clip_frames(c["frames"], k) for c in part]
            x = torch.from_numpy(np.stack([arrays[c["array"]][p] for c, p in zip(part, picks)])).to(device)
            b = len(part)
            labels = torch.tensor([float(c["label"]) for c in part], device=device)
            times = torch.tensor([[c["times"][i] for i in p] for c, p in zip(part, picks)], device=device)
            # The first frame is a safe anchor unless the annotator's alert is already earlier than it.
            anchor0 = torch.tensor(
                [c.get("alert") is None or c["times"][0] < c["alert"] - 0.5 for c in part], device=device
            )
            flip, offset = _augment(b, device, True)
            flip = flip.repeat_interleave(k)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z = model(prepare(x.view(b * k, H, W, 6), True, flip, offset)).float().view(b, k).clamp(-12, 12)
                loss, parts = riskprop_loss(z, labels, times, anchor0)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            for name, value in parts.items():
                sums[name] = sums.get(name, 0.0) + value
            steps += 1
        log(f"riskprop epoch {epoch + 1}/{epochs} " + " ".join(f"{n} {v / steps:.4f}" for n, v in sums.items()))
        if each_epoch:
            each_epoch(epoch)


# ----------------------------------------------------------------------------- scoring


@torch.no_grad()
def score_clips(model, clips, device, batch=128):
    """Risk per frame (0..1) for every clip."""
    model.eval()
    out = {}
    for c in clips:
        array, scores = np.load(c["array"], mmap_mode="r"), []
        for s in range(0, c["frames"], batch):
            x = torch.from_numpy(np.ascontiguousarray(array[s : s + batch])).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                scores.append(torch.sigmoid(model(prepare(x, False)).float()).cpu().numpy())
        out[f"{c['id']}_{c['index']}"] = np.concatenate(scores)
    return out


def smooth(scores, weights=(0.2, 0.3, 0.5)):
    """The write-up's average of the last three frames (latest counts most), applied causally."""
    s = np.asarray(scores, dtype=np.float64)
    out = s.copy()
    for i in range(len(s)):
        w = weights[-(i + 1) :] if i < 2 else weights
        out[i] = np.dot(s[max(0, i - 2) : i + 1], w) / sum(w)
    return out


def _segments(clips, scores, tau):
    """Half-second pieces, each scored by its highest frame.
    Positives: the half second that ends `tau` s before the collision, in collision clips.
    Negatives: every half second of normal-driving clips."""
    pos, neg = [], []
    for c in clips:
        s, t = scores[f"{c['id']}_{c['index']}"], np.asarray(c["times"])
        if c["label"] == 1:
            inside = (t > -tau - 0.5 - 1e-6) & (t <= -tau + 1e-6)
            if inside.sum() >= 3:
                pos.append(s[inside].max())
        else:
            for k in range(0, len(s) - 4, 5):
                neg.append(s[k : k + 5].max())
    return np.array(pos), np.array(neg)


def partial_auc(pos, neg, far):
    """Area under the ROC curve up to a false-alarm rate `far`, divided by `far` (1 = perfect)."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    grid = np.linspace(0, far, 200)
    values = np.interp(grid, fpr, tpr)
    return float(((values[1:] + values[:-1]) / 2 * np.diff(grid)).sum() / far)


def alarm_times(scores, times, threshold, confirm=3, refractory=3.0):
    """When the app would sound: the score at or above the threshold for `confirm` frames in a row (0.3 s),
    then quiet for `refractory` seconds (the app repeats every 3 s)."""
    out, run, last = [], 0, -1e9
    for s, t in zip(scores, times):
        run = run + 1 if s >= threshold else 0
        if run >= confirm and t - last >= refractory:
            out.append(t)
            last = t
    return out


def alarm_table(clips, scores, thresholds, lead=1.0):
    """Per threshold: false alarms per hour, and the share of collisions warned at least `lead` s ahead.
    A warning before the annotator's alert time (danger not yet visible) counts as a false alarm."""
    rows = []
    for th in thresholds:
        false, hours, caught, total = 0, 0.0, 0, 0
        for c in clips:
            s, t = scores[f"{c['id']}_{c['index']}"], np.asarray(c["times"])
            alarms = alarm_times(s, t, th)
            if c["label"] == 0:
                false += len(alarms)
                hours += (t[-1] - t[0]) / 3600
            else:
                onset = c["alert"] if c.get("alert") is not None else t[0]
                false += sum(a < onset for a in alarms)
                hours += max(0.0, min(onset, t[-1]) - t[0]) / 3600
                if onset <= -lead:  # Only collisions that could be seen at least `lead` s ahead.
                    total += 1
                    caught += any(onset <= a <= -lead for a in alarms)
        rows.append(
            dict(
                threshold=float(th),
                false_per_hour=false / max(hours, 1e-9),
                catch=caught / max(total, 1),
                collisions=total,
                hours=hours,
            )
        )
    return rows


def evaluate(clips, scores, fars=(0.1, 0.01), taus=(0.5, 1.0, 1.5)):
    from sklearn.metrics import average_precision_score

    out = {}
    for tau in taus:
        pos, neg = _segments(clips, scores, tau)
        y, s = np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]
        out[f"AP@{tau}"] = float(average_precision_score(y, s))
        for far in fars:
            out[f"AUC{far}@{tau}"] = partial_auc(pos, neg, far)
        out["positives"], out["negatives"] = len(pos), len(neg)
    out["mAP"] = float(np.mean([out[f"AP@{t}"] for t in taus]))
    for far in fars:
        out[f"mAUC{far}"] = float(np.mean([out[f"AUC{far}@{t}"] for t in taus]))
    return out


def catch_at_budget(val_clips, val_scores, test_clips, test_scores, budgets=(10, 60)):
    """The threshold is chosen on validation to stay within a false-alarm budget, then used once on test."""
    thresholds = np.unique(
        np.round(np.quantile(np.concatenate(list(val_scores.values())), np.linspace(0.5, 0.999, 120)), 4)
    )
    table = alarm_table(val_clips, val_scores, thresholds)
    out = {}
    for budget in budgets:
        ok = [r for r in table if r["false_per_hour"] <= budget]
        best = max(ok, key=lambda r: (r["catch"], -r["threshold"])) if ok else table[-1]
        test = alarm_table(test_clips, test_scores, [best["threshold"]])[0]
        out[f"budget_{budget}_per_hour"] = dict(
            threshold=best["threshold"],
            val_false_per_hour=best["false_per_hour"],
            val_catch=best["catch"],
            test_false_per_hour=test["false_per_hour"],
            test_catch=test["catch"],
            test_collisions=test["collisions"],
            test_hours=test["hours"],
        )
    return out


def ttc_scores(clips):
    return {f"{c['id']}_{c['index']}": ttc_risk(c["ttc"]) for c in clips}


def fuse(val_clips, val_a, val_b, test_a, test_b):
    """Both together: a logistic regression on the two scores per frame, fitted on validation frames.
    A frame is positive when it lies between the alert and the collision."""
    from sklearn.linear_model import LogisticRegression

    xs, ys = [], []
    for c in val_clips:
        key = f"{c['id']}_{c['index']}"
        alert = c.get("alert") if c.get("alert") is not None else -1.5
        for i, t in enumerate(c["times"]):
            if c["label"] == 1 and t < alert:
                continue
            xs.append([val_a[key][i], val_b[key][i]])
            ys.append(c["label"])
    model = LogisticRegression().fit(np.array(xs), np.array(ys))

    def apply(a, b):
        return {k: model.predict_proba(np.c_[a[k], b[k]])[:, 1] for k in a}

    return (
        apply(val_a, val_b),
        apply(test_a, test_b),
        dict(weights=model.coef_[0].tolist(), bias=float(model.intercept_[0])),
    )

"""FCW zoo: several ways to train a phone-size collision-warning model, compared on the same data.

Goal (research project): choose the approach with the fewest false alarms that can run on a phone.
Every system is scored the same way: on our held-out split, and on the official Nexar public and private test sets.

Systems (each from a different paper or write-up; all are our own scaled-down implementations):
  naive     - one RGB frame, ResNet18, yes/no labels. No motion, no vehicle mask. The naive baseline.
  ttc       - the app's rule: time to collision from the growth of the lead vehicle's box (fcw_lab).
  binary    - Nexar 3rd place "Two Frames Is All You Need" (Zwager): mask + flow + image, yes/no labels (fcw_lab).
  riskprop  - the same network trained with RiskProp (CVPR 2026, arXiv 2603.27165) (fcw_lab).
  horizons  - the same network with one output per time horizon: "collision within 0.5 / 1.0 / 1.5 / 2.0 s"
              (after Temporal Occurrence Prediction, NeurIPS 2025, arXiv 2510.22260). Needs only the collision time.
  gru       - the same per-frame features into a GRU, trained with the exponential anticipation loss of
              DSA (Chan et al., ACCV 2016), the CNN + RNN family (Nexar 9th place used ResNet18 + GRU).
  video     - BADAS-style (arXiv 2510.14876): a video network fine-tuned end to end on raw frames, 16-frame
              window, 1.5 s label window, positives sampled twice, photometric augmentation. BADAS uses
              V-JEPA2 ViT-L, far too large for a phone; we use X3D-S (3.8 M parameters).
"""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fcw_lab as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

H, W = L.H, L.W
HORIZONS = (0.5, 1.0, 1.5, 2.0)


def key(c):
    return f"{c['id']}_{c['index']}"


# ----------------------------------------------------------------------------- official Nexar test sets


def _vid(v):
    s = Path(str(v)).stem
    try:
        return str(int(float(s)))
    except ValueError:
        return s


def load_test_metadata(data_dir):
    """test-public and test-private: the label is the folder; time_to_accident says how long before the
    collision a clip ends (0.5 / 1.0 / 1.5 s)."""
    import pandas as pd

    data_dir, tte = Path(data_dir), {}

    def absorb(path):
        if not path.exists():
            return
        t = pd.read_csv(path)
        id_col = next((c for c in t.columns if c.lower() in ("id", "file_name", "video_id", "video")), t.columns[0])
        t_col = next((c for c in t.columns if "time_to" in c.lower() or c.lower() in ("tte", "tta")), None)
        if t_col is None:
            return
        for r in t.to_dict("records"):
            v = L._number(r[t_col])
            if v is not None:
                tte[_vid(r[id_col])] = v / 1000 if v > 10 else v

    absorb(data_dir / "time_to_accident_test_map.csv")
    rows = []
    for part in ("test-public", "test-private"):
        for label, name in ((1, "positive"), (0, "negative")):
            folder = data_dir / part / name
            absorb(folder / "metadata.csv")
            for p in sorted(folder.glob("*.mp4")):
                rows.append(dict(id=p.stem, path=str(p), label=label, part=part, tte=tte.get(_vid(p.stem))))
    df = pd.DataFrame(rows)
    assert len(df) and df.id.is_unique, "no test videos, or duplicate ids"
    return df


def build_test_features(df, feat_dir, yolo, workers=4, log=print):
    """Same features as training, for the last 5 s of each test clip (it ends before the collision)."""
    feat_dir = Path(feat_dir)
    feat_dir.mkdir(parents=True, exist_ok=True)
    tasks = [r for r in df.itertuples() if not (feat_dir / f"{r.id}_0.json").exists()]
    log(f"test clips to build: {len(tasks)}")
    started, done = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(tasks), 16):
            chunk = tasks[s : s + 16]
            for r, clip in zip(chunk, pool.map(lambda r: L.decode_clip(r.path, 1, 1e6), chunk)):
                done += 1
                tte = None if r.tte is None or r.tte != r.tte else float(r.tte)
                meta = dict(id=r.id, index=0, label=int(r.label), split=r.part, frames=0, tte=tte, alert=None)
                if clip is not None:
                    L.add_vehicles(clip, yolo)
                    np.save(feat_dir / f"{r.id}_0.npy", clip["features"])
                    meta.update(
                        frames=len(clip["times"]), times=clip["times"], ttc=clip["ttc"], vehicles=clip["vehicles"]
                    )
                (feat_dir / f"{r.id}_0.json").write_text(json.dumps(meta))
            rate = done / (time.time() - started)
            if done % 160 == 0 or done == len(tasks):
                log(
                    f"{done}/{len(tasks)} clips, {rate:.2f} clips/s, {(len(tasks) - done) / max(rate, 1e-9) / 60:.0f} min left"
                )


def nexar_map(clips, scores):
    """The challenge's score: average precision for clips that end 0.5, 1.0 and 1.5 s before the collision,
    then the mean. A clip's score is the model's risk at its last frame. Also false-alarm-limited numbers."""
    from sklearn.metrics import average_precision_score

    def final(c):
        return float(scores[key(c)][-1])

    pos_all = np.array([final(c) for c in clips if c["label"] == 1])
    neg_all = np.array([final(c) for c in clips if c["label"] == 0])
    groups = sorted({c["tte"] for c in clips if c["label"] == 1 and c.get("tte") is not None})
    neg_grouped = any(c.get("tte") is not None for c in clips if c["label"] == 0)
    out = {}
    for g in groups:
        pos = [final(c) for c in clips if c["label"] == 1 and c.get("tte") == g]
        neg = [final(c) for c in clips if c["label"] == 0 and (not neg_grouped or c.get("tte") == g)]
        out[f"AP@{g}"] = float(average_precision_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
    y, s = np.r_[np.ones(len(pos_all)), np.zeros(len(neg_all))], np.r_[pos_all, neg_all]
    out["AP_all"] = float(average_precision_score(y, s))
    out["mAP"] = float(np.mean([out[f"AP@{g}"] for g in groups])) if groups else out["AP_all"]
    from sklearn.metrics import roc_auc_score

    out["AUC"] = float(roc_auc_score(y, s))  # AP_all and AUC over all clips: how the BADAS paper reports Nexar.
    out["AUC0.1"] = L.partial_auc(pos_all, neg_all, 0.1)
    out["false_alarm_rate_at_80_recall"] = float((neg_all >= np.quantile(pos_all, 0.2)).mean())
    out["recall_at_5_false_alarm"] = float((pos_all > np.quantile(neg_all, 0.95)).mean())
    out["positives"], out["negatives"] = len(pos_all), len(neg_all)
    return out


# ----------------------------------------------------------------------------- inputs


def photometric(x):
    """x in [0, 1], first dimension = sample. Brightness, contrast, gamma, noise; one draw per sample
    (so every frame of a video window changes the same way). After BADAS's augmentation list, reduced."""
    shape = [x.shape[0]] + [1] * (x.dim() - 1)

    def draw(lo, hi):
        return torch.empty(shape, device=x.device).uniform_(lo, hi)

    def on():
        return (torch.rand(shape, device=x.device) < 0.5).float()

    x = x * (1 + on() * (draw(0.7, 1.3) - 1))
    mean = x.mean(dim=tuple(range(1, x.dim())), keepdim=True)
    x = (x - mean) * (1 + on() * (draw(0.7, 1.3) - 1)) + mean
    x = x.clamp(1e-4, 1) ** (1 + on() * (draw(0.7, 1.5) - 1))
    return (x + on() * draw(0, 0.03) * torch.randn_like(x)).clamp(0, 1)


def prepare_full(batch, train=False, flip=None, offset=None):
    """uint8 N x 144 x 256 x 6 -> float N x 3 x 224 x 224: the whole RGB frame, no mask, no motion."""
    x = batch[..., :3].float() / 255
    if flip is not None:
        x = torch.where(flip.view(-1, 1, 1, 1), torch.flip(x, dims=[2]), x)
    if train:
        x = photometric(x)
    x = F.pad(x.permute(0, 3, 1, 2), (0, 0, (W - H) // 2, W - H - (W - H) // 2))
    oy, ox = offset if offset is not None else ((W - 224) // 2, (W - 224) // 2)
    x = x[:, :, oy : oy + 224, ox : ox + 224]
    return (x - L.MEAN.to(x.device)) / L.STD.to(x.device)


def _prep(model):
    return getattr(model, "prep", None) or (
        lambda x, train=False, flip=None, offset=None: L.prepare(x, train, flip, offset)
    )


def _optimizer(model, lr):
    return torch.optim.AdamW(model.groups(lr), lr=lr) if hasattr(model, "groups") else L._optimizer(model, lr)


# ----------------------------------------------------------------------------- models


class SingleFrame(nn.Module):
    """Naive baseline: is this single picture dangerous?"""

    def __init__(self):
        super().__init__()
        self.net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        self.net.fc = nn.Linear(512, 1)

    def prep(self, x, train=False, flip=None, offset=None):
        return prepare_full(x, train, flip, offset)

    def groups(self, lr):
        return [{"params": self.net.parameters(), "lr": lr * 0.1}]

    def example(self):
        return (torch.zeros(1, 3, 224, 224),)

    def forward(self, x):
        return self.net(x).squeeze(1)


class MultiHorizon(L.TwoStream):
    """3rd-place network, one logit per horizon: collision within 0.5 / 1.0 / 1.5 / 2.0 s."""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(1024, len(HORIZONS))


class StreamGRU(nn.Module):
    """3rd-place features per frame -> GRU (one direction, so it can run live) -> risk per frame."""

    def __init__(self, hidden=256):
        super().__init__()
        self.trunk = L.TwoStream()
        self.trunk.head = nn.Identity()
        self.gru = nn.GRU(1024, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def groups(self, lr):
        return [
            {"params": self.trunk.image.fc.parameters(), "lr": lr * 0.1},
            {"params": self.trunk.motion.parameters(), "lr": lr * 0.1},
            {"params": list(self.gru.parameters()) + list(self.head.parameters()), "lr": lr},
        ]

    def example(self):
        return (torch.zeros(1, 6, 224, 224), 1)

    def forward(self, x, b):  # x: (b * k) x 6 x 224 x 224, frames of each clip in time order.
        f = self.trunk(x).float().view(b, -1, 1024)
        return self.head(self.gru(f)[0]).squeeze(-1)

    @torch.no_grad()
    def score_array(self, array, device):
        x = torch.from_numpy(np.ascontiguousarray(array)).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            f = torch.cat([self.trunk(L.prepare(x[s : s + 128], False)).float() for s in range(0, len(x), 128)])
        return torch.sigmoid(self.head(self.gru(f[None])[0]).view(-1)).cpu().numpy()


class VideoNet(nn.Module):
    """BADAS-style: a video network on raw frames, fine-tuned end to end. X3D-S (Kinetics weights);
    falls back to torchvision's S3D when the X3D weights cannot be fetched."""

    FRAMES = 16

    def __init__(self):
        super().__init__()
        try:
            net = torch.hub.load("facebookresearch/pytorchvideo", "x3d_s", pretrained=True)
            head = net.blocks[5]
            head.pool.pool = nn.AdaptiveAvgPool3d(1)
            head.proj = nn.Linear(head.proj.in_features, 1)
            head.activation = None
            self.kind = "x3d_s"
        except Exception as e:
            print("X3D-S not available (" + type(e).__name__ + ": " + str(e)[:120] + "); using S3D")
            net = torchvision.models.video.s3d(weights=torchvision.models.video.S3D_Weights.DEFAULT)
            net.avgpool = nn.AdaptiveAvgPool3d(1)
            net.classifier[1] = nn.Conv3d(1024, 1, 1)
            self.kind = "s3d"
        self.net = net

    def groups(self, lr):
        return [{"params": self.net.parameters(), "lr": lr}]

    def example(self):
        return (torch.zeros(1, 3, self.FRAMES, H, W),)

    def prep(self, x, train=False, flip=None):
        """uint8 B x T x 144 x 256 x (3 or 6) -> float B x 3 x T x 144 x 256."""
        x = x[..., :3].float() / 255
        if flip is not None:
            x = torch.where(flip.view(-1, 1, 1, 1, 1), torch.flip(x, dims=[3]), x)
        if train:
            x = photometric(x)
        return ((x - 0.45) / 0.225).permute(0, 4, 1, 2, 3)

    def forward(self, x):
        return self.net(x).reshape(-1)

    @torch.no_grad()
    def score_array(self, array, device, batch=32):
        x = torch.from_numpy(np.ascontiguousarray(array[..., :3])).to(device)
        ends = torch.arange(len(x), device=device)
        index = (ends[:, None] - self.FRAMES + 1 + torch.arange(self.FRAMES, device=device)[None]).clamp(min=0)
        out = []
        for s in range(0, len(x), batch):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out.append(torch.sigmoid(self(self.prep(x[index[s : s + batch]])).float()))
        return torch.cat(out).cpu().numpy()


# ----------------------------------------------------------------------------- training


def binary_target(c, i):
    """3rd place: between the alert and the collision = 1, normal driving = 0, before the alert = unused."""
    if c["label"] == 0:
        return 0.0
    alert = c.get("alert") if c.get("alert") is not None else -1.5
    return 1.0 if c["times"][i] >= alert else None


def horizon_target(c, i):
    """One yes/no per horizon from the collision time alone (no alert annotation needed)."""
    if c["label"] == 0:
        return [0.0] * len(HORIZONS)
    return [float(-c["times"][i] <= h + 1e-6) for h in HORIZONS]


def train_frames(
    model,
    clips,
    device,
    target=binary_target,
    epochs=15,
    batch=32,
    per_clip=4,
    lr=1e-3,
    log=print,
    each_epoch=None,
    name="frames",
):
    """Per-frame training for any single-frame model: `per_clip` random frames of each clip per epoch."""
    arrays, opt, prep = L._arrays(clips), _optimizer(model, lr), _prep(model)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    eligible = [(c, f) for c in clips for f in [[i for i in range(c["frames"]) if target(c, i) is not None]] if f]
    for epoch in range(epochs):
        model.train()
        samples = [(c, random.choice(f)) for c, f in eligible for _ in range(per_clip)]
        random.shuffle(samples)
        total = 0.0
        for s in range(0, len(samples), batch):
            part = samples[s : s + batch]
            x = torch.from_numpy(np.stack([arrays[c["array"]][i] for c, i in part])).to(device)
            y = torch.tensor([target(c, i) for c, i in part], device=device)
            flip, offset = L._augment(len(part), device, True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(prep(x, True, flip, offset)).float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(part)
        log(f"{name} epoch {epoch + 1}/{epochs} loss {total / len(samples):.4f}")
        if each_epoch:
            each_epoch(epoch)


def train_horizons(model, clips, device, **kw):
    train_frames(model, clips, device, target=horizon_target, name="horizons", **kw)


def train_naive(model, clips, device, **kw):
    train_frames(model, clips, device, target=binary_target, name="naive", **kw)


def train_gru(model, clips, device, epochs=15, batch=8, k=16, lr=1e-3, log=print, each_epoch=None):
    """DSA's exponential loss: in a collision clip a frame's "yes" counts exp(-seconds to the collision),
    so the model is pushed hardest near the collision and only lightly early on. Normal driving = "no"."""
    arrays, opt = L._arrays(clips), _optimizer(model, lr)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    for epoch in range(epochs):
        model.train()
        order = random.sample(clips, len(clips))
        total, steps = 0.0, 0
        for s in range(0, len(order), batch):
            part = order[s : s + batch]
            picks = []
            for c in part:
                end = random.randint(min(k, c["frames"]) - 1, c["frames"] - 1)
                picks.append([max(0, end - k + 1 + j) for j in range(k)])
            x = torch.from_numpy(np.stack([arrays[c["array"]][p] for c, p in zip(part, picks)])).to(device)
            b = len(part)
            labels = torch.tensor([float(c["label"]) for c in part], device=device).view(b, 1)
            tte = -torch.tensor([[c["times"][i] for i in p] for c, p in zip(part, picks)], device=device)
            flip, offset = L._augment(b, device, True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z = model(L.prepare(x.view(b * k, H, W, 6), True, flip.repeat_interleave(k), offset), b).float()
                positive = -torch.exp(-tte.clamp(min=0)) * F.logsigmoid(z)
                negative = -F.logsigmoid(-z)
                loss = (labels * positive + (1 - labels) * negative).mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            steps += 1
        log(f"gru epoch {epoch + 1}/{epochs} loss {total / steps:.4f}")
        if each_epoch:
            each_epoch(epoch)


def train_video(model, clips, device, epochs=15, batch=16, lr=2e-4, window=1.5, safe=2.5, log=print, each_epoch=None):
    """BADAS recipe, scaled down. A 16-frame window is "yes" when it ends within `window` s of the collision,
    "no" when it ends more than `safe` s before it (BADAS's negatives cut from the start of collision videos)
    or anywhere in normal driving. Positives are drawn twice. AdamW, cosine schedule, gradient clipping at 5."""
    arrays, n = L._arrays(clips), model.FRAMES
    opt = torch.optim.AdamW(model.groups(lr), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    plan = []
    for c in clips:
        ends = list(range(min(n, c["frames"]) - 1, c["frames"]))
        if c["label"] == 0:
            plan.append((c, ends, 0.0, 1))
        else:
            late = [e for e in ends if c["times"][e] >= -window]
            early = [e for e in ends if c["times"][e] <= -safe]
            if late:
                plan.append((c, late, 1.0, 2))
            if early:
                plan.append((c, early, 0.0, 1))
    steps_total = epochs * (sum(p[3] for p in plan) // batch + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_total, pct_start=0.1)
    for epoch in range(epochs):
        model.train()
        samples = [(c, random.choice(ends), y) for c, ends, y, times in plan for _ in range(times)]
        random.shuffle(samples)
        total = 0.0
        for s in range(0, len(samples), batch):
            part = samples[s : s + batch]
            x = torch.from_numpy(
                np.stack([arrays[c["array"]][[max(0, e - n + 1 + j) for j in range(n)]][..., :3] for c, e, _ in part])
            ).to(device)
            y = torch.tensor([v for _, _, v in part], device=device)
            flip = torch.rand(len(part), device=device) < 0.5
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(model.prep(x, True, flip)).float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            schedule.step()
            total += loss.item() * len(part)
        log(f"video ({model.kind}) epoch {epoch + 1}/{epochs} loss {total / len(samples):.4f}")
        if each_epoch:
            each_epoch(epoch)


# ----------------------------------------------------------------------------- scoring and the table


@torch.no_grad()
def score_system(model, clips, device, batch=128):
    """Risk per frame (0..1) for every clip, ready for the tables. Single-frame models get the 3rd-place
    average of the last three frames; the GRU and the video network already look back in time."""
    model.eval()
    out, prep = {}, _prep(model)
    for c in clips:
        array = np.load(c["array"], mmap_mode="r")
        if hasattr(model, "score_array"):
            out[key(c)] = model.score_array(array, device).astype(np.float64)
            continue
        scores = []
        for s in range(0, c["frames"], batch):
            x = torch.from_numpy(np.ascontiguousarray(array[s : s + batch])).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                p = torch.sigmoid(model(prep(x)).float())
            scores.append((p.mean(1) if p.dim() == 2 else p).cpu().numpy())
        out[key(c)] = L.smooth(np.concatenate(scores))
    return out


def ttc_system(clips):
    return {k: L.smooth(v) for k, v in L.ttc_scores(clips).items()}


def fit(name, make, trainer, parts, device, out, epochs=15, log=print):
    """Train, keep the epoch that is best on validation with false alarms capped at 10 %. Skips a finished run."""
    weights, done = Path(out) / f"{name}.pt", Path(out) / f"{name}.json"
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = make().to(device)
    if weights.exists() and done.exists():
        model.load_state_dict(torch.load(weights, map_location=device))
        best = json.loads(done.read_text())
        log(f"{name}: already trained, best epoch {best['epoch']} val mAUC0.1 {best['score']:.4f}")
        return model, best
    best, started = {"score": -1.0, "epoch": 0}, time.time()

    def each_epoch(epoch):
        m = L.evaluate(parts["val"], score_system(model, parts["val"], device))
        log(f"   val mAUC0.1 {m['mAUC0.1']:.4f}  mAP {m['mAP']:.4f}")
        if m["mAUC0.1"] > best["score"]:
            best.update(score=m["mAUC0.1"], epoch=epoch + 1)
            torch.save(model.state_dict(), weights)

    trainer(model, parts["train"], device, epochs=epochs, each_epoch=each_epoch, log=log)
    best["minutes"] = round((time.time() - started) / 60, 1)
    model.load_state_dict(torch.load(weights, map_location=device))
    done.write_text(json.dumps(best))
    log(f"{name}: best epoch {best['epoch']} val mAUC0.1 {best['score']:.4f} ({best['minutes']} min)")
    return model, best


def footprint(model):
    """Size, and time for one step on this machine's CPU (a rough stand-in until measured on the phones).
    One step = one new frame (frame models, GRU) or one 16-frame window (video network)."""
    device = next(model.parameters()).device
    model.cpu().eval()
    args = model.example() if hasattr(model, "example") else (torch.zeros(1, 6, 224, 224),)
    times = []
    with torch.no_grad():
        for _ in range(6):
            t = time.perf_counter()
            model(*args)
            times.append(time.perf_counter() - t)
    model.to(device)
    return dict(
        parameters_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        cpu_ms_per_step=round(float(np.median(times[1:])) * 1000, 1),
    )


def table(systems, parts, out, name="report_zoo", notes=None):
    """systems: {name: {part: scores}} with parts val, test, and optionally test-public / test-private.
    Writes {name}.json, {name}.md and the per-frame scores ({name}_scores.npz) to `out`."""
    import pandas as pd

    report, rows, flat = {"systems": {}, "clips": {p: len(c) for p, c in parts.items()}, "notes": notes or {}}, [], {}
    for system, s in systems.items():
        m = L.evaluate(parts["test"], s["test"])
        m["alarms"] = L.catch_at_budget(parts["val"], s["val"], parts["test"], s["test"])
        a10, a60 = m["alarms"]["budget_10_per_hour"], m["alarms"]["budget_60_per_hour"]
        row = {
            "system": system,
            "mAUC@10% FA": m["mAUC0.1"],
            "mAUC@1% FA": m["mAUC0.01"],
            "mAP (ours)": m["mAP"],
            "catch ≥1s @≤10 FA/h": a10["test_catch"],
            "FA/h": a10["test_false_per_hour"],
            "catch ≥1s @≤60 FA/h": a60["test_catch"],
            "FA/h ": a60["test_false_per_hour"],
        }
        for part, label in (("test-public", "public"), ("test-private", "private")):
            if part in s:
                m[part] = nexar_map(parts[part], s[part])
                row[f"Nexar {label} mAP"] = m[part]["mAP"]
                row[f"{label} FA rate @80% recall"] = m[part]["false_alarm_rate_at_80_recall"]
        if "test-public" in s and "test-private" in s:  # Both test sets as one (BADAS Table 3: Nexar, n = 1344).
            both = nexar_map(parts["test-public"] + parts["test-private"], {**s["test-public"], **s["test-private"]})
            m["test-all"] = both
            row["Nexar all AP"], row["Nexar all AUC"] = both["AP_all"], both["AUC"]
        m.update((notes or {}).get(system, {}))
        for extra in ("parameters_m", "cpu_ms_per_step"):
            if extra in m:
                row[extra] = m[extra]
        report["systems"][system] = m
        rows.append(row)
        for part, scores in s.items():
            for k, v in scores.items():
                flat[f"{system}|{part}|{k}"] = np.asarray(v, dtype=np.float32)
    frame = pd.DataFrame(rows).set_index("system").round(3)
    (Path(out) / f"{name}.json").write_text(json.dumps(report, indent=1))
    (Path(out) / f"{name}.md").write_text(frame.to_markdown())
    np.savez_compressed(Path(out) / f"{name}_scores.npz", **flat)
    return frame

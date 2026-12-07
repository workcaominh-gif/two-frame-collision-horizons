"""Mac check of the two-frame FCW packages (zwager_horizons_fp16 / fp32 .mlpackage): Core ML, CPU only, as the phone
runs it. Needs only coremltools + numpy + pillow (a throwaway venv; no torch, no OpenCV).

    <venv>/bin/python export/zwager_check_mac.py [stage dir]

Reads what `zwager_coreml.py features / check / export` left in the stage folder (work/export/zwager):
inputs/*.npz, reference.npz, the packages. Writes there: zwager_check.json, zwager_package.json (the contract),
demo_traces.json, selfcheck/ (golden windows); and into the repo: work/results/edge/zwager_coreml.json and
tests/edge/zwager_selfcheck/ (a copy of the golden windows, small files).
"""

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
STAGE = Path(sys.argv[1] if len(sys.argv) > 1 else "work/export/zwager")
SMOOTH = np.array([0.2, 0.3, 0.5])
HORIZONS = [0.5, 1.0, 1.5, 2.0]
GOLDEN = [("collision_00132", "00132", None), ("normal_01969", "01969", 4.633)]  # None: the clip's highest risk


def package_hashes(path):
    """sha256 of every file in the package, and one over all of them (relative path + NUL + bytes, sorted by path)."""
    total, files = hashlib.sha256(), {}
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        rel = str(f.relative_to(path))
        data = f.read_bytes()
        files[rel] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        total.update(rel.encode() + b"\0" + data)
    return total.hexdigest(), files


def average_precision(y, s):
    """sklearn.metrics.average_precision_score (step-wise, ties share a threshold)."""
    order = np.argsort(-s, kind="stable")
    y, s = np.asarray(y)[order], np.asarray(s)[order]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[last]
    precision, recall = tp / (last + 1), tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def images(prev, cur, mask):
    return {"previous": Image.fromarray(prev), "current": Image.fromarray(cur), "mask": Image.fromarray(mask, mode="L")}


def run(model, feed):
    out = model.predict(feed)
    return (
        float(np.asarray(out["risk"]).ravel()[0]),
        np.asarray(out["horizons"], np.float32).ravel(),
        np.asarray(out["heat"], np.float32).reshape(18, 32),
    )


def smooth(raw):
    """fcw_lab.smooth: causal weights 0.2, 0.3, 0.5 over the last three frames (fewer at the start)."""
    raw, out = np.asarray(raw, np.float64), []
    for i in range(len(raw)):
        w = SMOOTH[-(i + 1) :] if i < 2 else SMOOTH
        out.append(float(np.dot(raw[max(0, i - 2) : i + 1], w) / w.sum()))
    return out


def main():
    t0 = time.time()
    models = {
        k: ct.models.MLModel(str(STAGE / f"zwager_horizons_{k}.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
        for k in ("fp16", "fp32")
    }
    ref = np.load(STAGE / "reference.npz")
    torch_check = json.loads((REPO / "work/results/edge/raw/zwager_coreml_check.json").read_text())
    site = json.loads((REPO / "docs/data/clips.js").read_text().split("=", 1)[1].strip().rstrip(";"))

    # 1. Parity on the subset: every frame pair, YOLOv8m-seg mask, both packages; FP16 also with the box mask.
    rows, cache = [], {}
    for n in range(len(ref["id"])):
        cid, i = str(ref["id"][n]), int(ref["pair"][n])
        if cid not in cache:
            cache = {cid: np.load(STAGE / "inputs" / f"test_{cid}.npz")}
        d = cache[cid]
        prev, cur = np.ascontiguousarray(d["frames"][i]), np.ascontiguousarray(d["frames"][i + 1])
        row = {"id": cid, "pair": i, "label": int(ref["label"][n]), "torch": float(ref["risk_graph"][n]), "cv": float(ref["risk_cv"][n])}
        for k, m in models.items():
            risk, hz, heat = run(m, images(prev, cur, d["seg"][i]))
            want = ref["heat_graph"][n]
            row[k] = risk
            row[f"{k}_horizons_max_abs"] = float(np.abs(hz - ref["horizons_graph"][n]).max())
            row[f"{k}_heat_max_abs"] = float(np.abs(heat - want).max())
            row[f"{k}_heat_ref_max"] = float(want.max())
            row[f"{k}_heat_pearson"] = float(np.corrcoef(heat.ravel(), want.ravel())[0, 1]) if want.max() > 0 and heat.max() > 0 else None
            row[f"{k}_heat_same_peak"] = int(np.argmax(heat)) == int(np.argmax(want))
            row[f"{k}_heat_max"] = float(heat.max())
        row["fp16_box"] = run(models["fp16"], images(prev, cur, d["box"][i]))[0]
        rows.append(row)
        if (n + 1) % 60 == 0:
            print(f"parity {n + 1}/{len(ref['id'])} pairs, {time.time() - t0:.0f} s", flush=True)
    ids = sorted({r["id"] for r in rows})
    by = {c: sorted((r for r in rows if r["id"] == c), key=lambda r: r["pair"]) for c in ids}
    y = np.array([by[c][0]["label"] for c in ids])

    def clip_scores(key):
        return np.array([float(np.dot([r[key] for r in by[c]], SMOOTH)) for c in ids])

    def diff(a, b):
        e = np.abs(np.array([r[a] for r in rows]) - np.array([r[b] for r in rows]))
        return {"max_abs": float(e.max()), "mean_abs": float(e.mean()), "p99_abs": float(np.quantile(e, 0.99))}

    def heat_stats(k):
        pear = [r[f"{k}_heat_pearson"] for r in rows if r[f"{k}_heat_pearson"] is not None]
        rel = [r[f"{k}_heat_max_abs"] / r[f"{k}_heat_ref_max"] for r in rows if r[f"{k}_heat_ref_max"] > 0]
        return {
            "max_abs": max(r[f"{k}_heat_max_abs"] for r in rows),
            "max_abs_relative_to_map_max": float(max(rel)),
            "median_abs_relative_to_map_max": float(np.median(rel)),
            "pearson_min": float(min(pear)),
            "pearson_median": float(np.median(pear)),
            "same_peak_cell": float(np.mean([r[f"{k}_heat_same_peak"] for r in rows])),
            "seen_max": max(r[f"{k}_heat_max"] for r in rows),
        }

    parity = {
        "compute_units": "CPU_ONLY",
        "coremltools": ct.__version__,
        "subset": "every 3rd test-private clip by id (the student export's subset), the last three 10 fps frame pairs "
        "of each clip (what the benchmark's smoothed clip score uses)",
        "clips": len(ids),
        "collisions": int(y.sum()),
        "frame_pairs": len(rows),
        "risk_vs_pytorch_same_graph": {k: diff(k, "torch") for k in models},
        "risk_vs_benchmark_pipeline": {k: diff(k, "cv") for k in models},
        "risk_fp16_vs_fp32": diff("fp16", "fp32"),
        "horizons_vs_pytorch_max_abs": {k: max(r[f"{k}_horizons_max_abs"] for r in rows) for k in models},
        "heat_vs_pytorch": {k: heat_stats(k) for k in models},
        "AP": {
            "pytorch_benchmark_pipeline": average_precision(y, clip_scores("cv")),
            "pytorch_same_graph": average_precision(y, clip_scores("torch")),
            "coreml_fp32": average_precision(y, clip_scores("fp32")),
            "coreml_fp16": average_precision(y, clip_scores("fp16")),
            "coreml_fp16_box_mask": average_precision(y, clip_scores("fp16_box")),
        },
        "AUC": {
            "pytorch_benchmark_pipeline": auc(y, clip_scores("cv")),
            "pytorch_same_graph": auc(y, clip_scores("torch")),
            "coreml_fp32": auc(y, clip_scores("fp32")),
            "coreml_fp16": auc(y, clip_scores("fp16")),
            "coreml_fp16_box_mask": auc(y, clip_scores("fp16_box")),
        },
    }
    print(json.dumps(parity, indent=1), flush=True)

    # 2. Latency on this Mac (batch 1, one prediction per decision: flow, preprocessing, both ResNet18, heat).
    feeds = []
    for c in ids[:20]:
        d = np.load(STAGE / "inputs" / f"test_{c}.npz")
        feeds.append(images(np.ascontiguousarray(d["frames"][2]), np.ascontiguousarray(d["frames"][3]), d["seg"][2]))

    def timed(model, runs=60):
        for f in feeds[:5]:
            model.predict(f)
        ms = []
        for k in range(runs):
            t = time.perf_counter()
            model.predict(feeds[k % len(feeds)])
            ms.append((time.perf_counter() - t) * 1000)
        return {"runs": runs, "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1), "mean_ms": round(float(np.mean(ms)), 1)}

    import platform
    import subprocess

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    latency = {
        "machine": f"{chip}, macOS {platform.mac_ver()[0]}",
        "note": "coremltools predict from Python (includes PIL -> pixel buffer conversion); other work was running on "
        "this Mac; a reference, not a phone number",
        "fp16_cpu_only": timed(models["fp16"]),
        "fp32_cpu_only": timed(models["fp32"]),
    }
    try:
        every = ct.models.MLModel(str(STAGE / "zwager_horizons_fp16.mlpackage"), compute_units=ct.ComputeUnit.ALL)
        latency["fp16_all_units"] = timed(every)
        e = np.abs(np.array([run(every, f)[0] for f in feeds]) - np.array([run(models["fp16"], f)[0] for f in feeds]))
        latency["fp16_all_units_vs_cpu_risk_max_abs"] = float(e.max())
    except Exception as e:  # Keep the error as the result.
        latency["fp16_all_units"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    print(json.dumps(latency, indent=1), flush=True)

    # 3. The site's demo clips: FP16 risk per 10 fps frame, YOLOv8m-seg and box masks, against the site's trace.
    demo, torch_demo = {}, json.loads((STAGE / "demo_traces_torch.json").read_text())
    for clip in site["clips"]:
        cid = clip["id"]
        if not (STAGE / "inputs" / f"demo_{cid}.npz").exists():
            continue
        d = np.load(STAGE / "inputs" / f"demo_{cid}.npz")
        t = [round(float(v), 3) for v in d["t"]]
        entry = {"t": t, "label": clip["label"]}
        for kind in ("seg", "box"):
            raw = [run(models["fp16"], images(np.ascontiguousarray(d["frames"][i]), np.ascontiguousarray(d["frames"][i + 1]), d[kind][i]))[0] for i in range(len(t))]
            entry[f"raw_{kind}"] = [round(v, 4) for v in raw]
            entry[f"smooth_{kind}"] = [round(v, 4) for v in smooth(raw)]
        web_t, web_v = np.array(clip["series"]["horizons"]["t"]), np.array(clip["series"]["horizons"]["v"])
        pairs = [(i, int(np.argmin(np.abs(web_t - tt)))) for i, tt in enumerate(t)]
        pairs = [(i, j) for i, j in pairs if abs(web_t[j] - t[i]) <= 0.07]
        for kind in ("seg", "box"):
            e = np.abs(np.array([entry[f"smooth_{kind}"][i] for i, _ in pairs]) - np.array([web_v[j] for _, j in pairs]))
            entry[f"{kind}_vs_site"] = {"readings": len(pairs), "mean_abs": float(e.mean()), "max_abs": float(e.max())}
        e = np.abs(np.array(entry["raw_seg"]) - np.array(torch_demo[cid]["raw_seg"]))
        entry["coreml_vs_pytorch_benchmark_pipeline_raw"] = {"mean_abs": float(e.mean()), "max_abs": float(e.max())}
        for kind in ("seg", "box"):
            s = np.array(entry[f"smooth_{kind}"])
            entry[f"{kind}_peak"] = float(s.max())
        demo[cid] = entry
        print("demo", cid, {k: v for k, v in entry.items() if not isinstance(v, list)}, flush=True)
    (STAGE / "demo_traces.json").write_text(json.dumps(demo))

    # 4. Golden windows for the phone's self-check: two JPEG frames + a mask PNG, expected = FP16 CPU from those files.
    gold_dir = STAGE / "selfcheck"
    shutil.rmtree(gold_dir, ignore_errors=True)
    gold_dir.mkdir(parents=True)
    windows = []
    for name, cid, at in GOLDEN:
        d = np.load(STAGE / "inputs" / f"demo_{cid}.npz")
        t = np.array(demo[cid]["t"])
        i = int(np.argmax(demo[cid]["raw_seg"])) if at is None else int(np.argmin(np.abs(t - at)))
        files = [f"{name}_previous.jpg", f"{name}_current.jpg"]
        for f, frame in zip(files, (d["frames"][i], d["frames"][i + 1])):
            Image.fromarray(np.ascontiguousarray(frame)).save(gold_dir / f, quality=95)
        Image.fromarray(d["seg"][i], mode="L").save(gold_dir / f"{name}_mask.png")
        back = [np.asarray(Image.open(gold_dir / f).convert("RGB")) for f in files]
        mask = np.asarray(Image.open(gold_dir / f"{name}_mask.png"))
        out = {k: run(m, images(back[0], back[1], mask)) for k, m in models.items()}
        risk, hz, heat = out["fp16"]
        windows.append(
            {
                "name": name,
                "clip": f"webui/data/clip_{cid}.mp4",
                "windowEnd": float(t[i]),
                "frames": files,
                "mask": f"{name}_mask.png",
                "meanRGB": [round(float(v), 2) for v in back[1].reshape(-1, 3).mean(0)],
                "maskCoverage": round(float((mask > 0).mean()), 4),
                "expected": round(risk, 4),
                "expectedHorizons": [round(float(v), 4) for v in hz],
                "expectedFP32": round(out["fp32"][0], 4),
                "expectedWholeFrameMask": round(run(models["fp16"], images(back[0], back[1], np.full_like(mask, 255)))[0], 4),
                "heatPeak": {"row": int(np.argmax(heat) // 32), "col": int(np.argmax(heat) % 32), "value": round(float(heat.max()), 4)},
            }
        )
    selfcheck = {
        "note": "Built by export/zwager_check_mac.py. Frames: 640 x 360 JPEG (quality 95) from the site's demo "
        "clips, `previous` 0.1 s (3 source frames) before `current`; mask: 256 x 144 gray PNG (YOLOv8m-seg vehicles, 0 "
        "or 255). expected = `risk` of zwager_horizons_fp16.mlpackage, Core ML CPU only on a Mac, from these files "
        "(raw, not smoothed).",
        "model": "zwager_horizons_fp16.mlpackage",
        "inputs": {"previous": "frames[0]", "current": "frames[1]", "mask": "mask"},
        "tolerance": 0.05,
        "windows": windows,
    }
    (gold_dir / "selfcheck.json").write_text(json.dumps(selfcheck, indent=2) + "\n")
    repo_gold = REPO / "tests/edge/zwager_selfcheck"
    shutil.rmtree(repo_gold, ignore_errors=True)
    shutil.copytree(gold_dir, repo_gold)
    print(json.dumps(windows, indent=1), flush=True)

    # 5. The contract, next to the packages.
    spec = json.loads((STAGE / "export_spec.json").read_text())
    masks = torch_check["masks"]
    scope = "built_clips"
    packages = {}
    for k in models:
        digest, files = package_hashes(STAGE / f"zwager_horizons_{k}.mlpackage")
        packages[k] = {
            "file": f"zwager_horizons_{k}.mlpackage",
            "bytes": sum(f["bytes"] for f in files.values()),
            "sha256": digest,
            "files": files,
        }
    site_th = site["thresholds"]["horizons"]
    contract = {
        "model": "Zwager two-frame + time horizons (fcw_zoo.MultiHorizon, horizons.pt), 22.6M parameters",
        "use": "zwager_horizons_fp16.mlpackage on the phone; zwager_horizons_fp32.mlpackage is the parity reference",
        "packages": packages,
        "sha256_rule": "sha256 over the package's files sorted by relative path, each as path + NUL + bytes",
        "precision": "fp16 package: the two ResNet18, the heads and the heat map are FP16; gray conversion, optical "
        "flow, resizes and normalisation stay FP32 in both packages (half precision breaks the flow)",
        "inputs": {
            "previous": {
                "type": "image, 640 x 360 (width x height), RGB (kCVPixelFormatType_32BGRA pixel buffer)",
                "meaning": "the upright frame 0.1 s before `current`, whole field of view squashed to 640 x 360 "
                "(a 16:9 source keeps its shape); only its gray is used (flow)",
            },
            "current": {"type": "image, 640 x 360, RGB", "meaning": "the newest frame, same geometry"},
            "mask": {
                "type": "image, 256 x 144, gray (kCVPixelFormatType_OneComponent8)",
                "meaning": "vehicles in `current`: any value > 0 = vehicle (use 0 and 255, no anti-aliasing). Same "
                "geometry as the frame (x * 256 / width, y * 144 / height). Training used YOLOv8m-seg polygons of COCO "
                "car / truck / bus / motorcycle / bicycle at confidence >= 0.25; filled detector boxes of the same "
                "classes are the phone substitute (measured below). The network sees the picture and the flow ONLY "
                "inside the mask: an empty mask gives the same low risk whatever the picture shows",
            },
        },
        "frames": {
            "decision_rate_hz": 10,
            "spacing_s": 0.1,
            "from_30_fps": "every 3rd frame is a decision frame n; previous = frame n - 3, current = frame n. Other "
            "rates: step = max(1, round(fps / 10)). Keep the previous decision frame's 640 x 360 buffer: one resize "
            "per decision",
            "first_result": "after two decision frames (0.1 s of video) instead of the student's 16 frames (2 s); the "
            "smoothed risk has its full three readings after 0.3 s",
            "resize": "the benchmark resized the source frame to 640 x 360 with cv2 INTER_AREA (a box mean); any "
            "good downscale is close, nearest-neighbour is not",
        },
        "inside_the_graph": [
            "gray = cv2 RGB2GRAY integer arithmetic",
            "Farneback optical flow previous -> current at 640 x 360 (port of cv2.calcOpticalFlowFarneback(prev, "
            "next, None, 0.5, 3, 15, 3, 5, 1.2, 0))",
            "magnitude x 8 clipped to 255, resized to 256 x 144 (area); angle in half degrees, resized (nearest); "
            "frame resized to 256 x 144 (area); all rounded to uint8 values as the benchmark stores them",
            "fcw_lab.prepare: picture and flow multiplied by the mask, padded to 256 x 256, centre crop 224, ImageNet "
            "mean / std on all six channels (so the network sees x 40..600 of the 640 wide frame, full height)",
            "two ResNet18, linear head, sigmoid",
        ],
        "outputs": {
            "risk": {
                "shape": [1],
                "range": "0..1",
                "meaning": "mean of the four horizon probabilities for this frame pair (raw). The benchmark, the "
                "site and the thresholds use the SMOOTHED risk: 0.2 * r[n-2] + 0.3 * r[n-1] + 0.5 * r[n] over the "
                "last three decision frames (first frame: r[0]; second: (0.3 * r[0] + 0.5 * r[1]) / 0.8). Do the "
                "smoothing in the app; reset it when the source changes",
            },
            "horizons": {"shape": [4], "range": "0..1", "meaning": "P(collision within 0.5, 1.0, 1.5, 2.0 s), in that order; risk = their mean"},
            "heat": {
                "shape": [1, 18, 32],
                "layout": "[batch, row, column] over the WHOLE frame, row 0 = top, column 0 = left: already the "
                "site's 18 x 32 grid, so no 14 x 14 -> 18 x 32 resize (Heatmap.resize with inRows 18, inCols 32 is the "
                "identity). The first and last 2 columns are always 0: the network does not see them",
                "method": "the site's map for this model (export_demo.py two_stream_cam + to_grid): ReLU of the "
                "class-activation map of the mean horizon logit on the two 7 x 7 last feature maps (image branch "
                "through its 512 -> 512 layer), which equals gradient x activation exactly here because the logit is "
                "linear in those maps; then the site's bilinear placement on the frame as one fixed matrix",
                "range": f">= 0, arbitrary scale (seen up to {parity['heat_vs_pytorch']['fp16']['seen_max']:.3g}); "
                "all zeros is possible. Coarse: 7 x 7 cells over a square that holds the frame in its middle 144 of "
                "224 rows, so about 4.5 x 7 independent cells over the picture",
                "draw": "as the student's map: divide by the map's own maximum, cyan -> green, alpha 150/255 * v^1.5, "
                "fade with risk (0.25 + 0.75 * min(1, risk / warn))",
            },
        },
        "thresholds": {
            "applies_to": "the smoothed risk (see outputs.risk)",
            "published": {
                "warn": site_th["warn"],
                "danger": site_th["danger"],
                "source": "docs/data/clips.js thresholds.horizons (the demo-data exporter (not included)): on the 1,344 "
                "official Nexar test clips, warn = the risk 80 % of collision clips reach at their last frame, danger "
                "= the risk only 5 % of normal clips reach; YOLOv8m-seg masks, Colab scores",
            },
            "box_mask": {
                "warn": masks[scope]["box"]["warn_80_recall"],
                "danger": masks[scope]["box"]["danger_5_false"],
                "clips": masks[scope]["box"]["clips"],
                "source": "the same two operating points recomputed here with filled YOLOv8m boxes as the mask "
                "(work/results/edge/zwager_coreml.json masks); the same clips with polygon masks give warn "
                f"{masks[scope]['seg']['warn_80_recall']:.3f}, danger {masks[scope]['seg']['danger_5_false']:.3f}",
            },
            "scale": "this model's risk is NOT on the student's scale: the student's danger point is 0.971 and its "
            "warn 0.70 (the app uses 0.90); here danger is about 0.5 and warn about 0.16. Thresholds must be per model",
        },
        "accuracy": {
            "saved_official": {"AP": 0.882, "AUC": 0.880, "source": "docs/BENCHMARK.md, 1,344 clips, Colab"},
            "masks": masks,
            "graph_vs_benchmark_pipeline": torch_check["graph_vs_benchmark_pipeline"],
        },
        "verification": parity,
        "latency_mac": latency,
        "demo_clips": {c: {k: v for k, v in e.items() if not isinstance(v, list)} for c, e in demo.items()},
        "selfcheck": "selfcheck/selfcheck.json (copy in the repo: tests/edge/zwager_selfcheck/)",
        "conversion": spec,
        "date": time.strftime("%Y-%m-%d"),
    }
    (STAGE / "zwager_package.json").write_text(json.dumps(contract, indent=1) + "\n")
    (STAGE / "zwager_check.json").write_text(json.dumps({"parity": parity, "latency": latency, "rows": rows}, indent=1))
    result = {k: v for k, v in contract.items() if k != "packages"}
    result["packages"] = {k: {kk: vv for kk, vv in p.items() if kk != "files"} for k, p in packages.items()}
    result["heat_check"] = torch_check["heat"]
    result["selfcheck_windows"] = windows
    (REPO / "work/results/edge/zwager_coreml.json").write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", STAGE / "zwager_package.json", "and work/results/edge/zwager_coreml.json", f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

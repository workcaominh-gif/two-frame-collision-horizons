# Two-frame model with time horizons

A re-implementation of the Nexar-challenge 3rd-place idea ("Two Frames Is All You Need", Max Zwager): only two frames 0.1 s apart, as an image branch plus a motion branch (optical flow and a vehicle mask), each a ResNet18. We replace the single yes/no output with four horizon outputs: the chance of a collision within 0.5, 1.0, 1.5 and 2.0 s, trained from the collision time alone. On the official Nexar test it scores AP 0.882 / AUC 0.880 (22.6 M parameters), the best of the models that run in tens of milliseconds on a phone. It was exported to Core ML and took 17.0 ms per prediction on an iPhone 15 Pro (Debug build, one run). Full comparison: [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/).

## Demo

<!-- inline-videos -->
**Demo video** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/4ddd772b-55c6-4936-833a-c4e1c1eee167


[Demo video, mp4](media/demo.mp4). Left: a Nexar clip (10 s). Right: this model's saved risk over time, its warning level (yellow line, 0.158) and danger level (red line, 0.488), the annotator's alert time and the marked collision. Only saved model outputs are drawn (`demo_data/clips.json`); nothing is predicted when you render. Re-render with `python scripts/render_demo.py --out media/demo.mp4`.

| Clip | Kind | Marked | First time at or above the warning level | Peak risk |
|---|---|---|---|---|
| 00665 | collision | collision marked at 8.0 s | 0.07 s | 0.96 |
| 01333 | normal driving | no collision | 0.13 s | 0.82 |
| 00546 | collision | collision marked at 8.0 s | 0.00 s | 0.71 |

These three clips come from our held-out split of Nexar's training videos (fixed seed, not hand-picked), not from the official test. Three clips illustrate behaviour; they are not a measurement. The warning and danger levels come from the comparison site's data file (`thresholds`, computed over 1,344 clips); how they were chosen is not documented in the source files, so treat them as illustrative (unverified). Clips are Nexar's, see NOTICE.md.

## Results

Official Nexar test, 1,344 clips, half ending just before a collision. One training run per model [1][2]. This model in bold; the other rows are the models of [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/), which has the full comparison and the interactive site.

| Rank | System | Params | Public mAP | Private mAP | All AP | All AUC | False alarms at 80% recall |
|---|---|---|---|---|---|---|---|
| 1 | BADAS-Open (V-JEPA 2 ViT-L), run by us | 331.6 M | 0.908 | 0.900 | 0.903 | 0.906 | 15.9% |
| 2 | ViT-S student distilled from BADAS-Open (ours) | 21.9 M | 0.893 | 0.886 | 0.891 | 0.903 | 15.2% |
| **3** | **Two-frame (3rd place) + time horizons (ours)** | **22.6 M** | **0.878** | **0.885** | **0.882** | **0.880** | **19.6%** |
| 4 | Two-frame, yes/no labels (ours) | 22.6 M | 0.855 | 0.879 | 0.868 | 0.878 | 18.5% |
| 5 | ViT-S, no teacher (ours) | 21.9 M | 0.848 | 0.855 | 0.857 | 0.867 | 23.5% |
| 6 | Two-frame features + GRU (ours) | 23.6 M | 0.823 | 0.853 | 0.844 | 0.863 | 22.5% |
| 7 | Two-frame + RiskProp (ours) | 22.6 M | 0.805 | 0.816 | 0.819 | 0.812 | 31.1% |
| 8 | X3D-S video network (ours) | 3.0 M | 0.709 | 0.809 | 0.771 | 0.775 | 41.8% |
| 9 | Naive: one frame (baseline) | 11.2 M | 0.737 | 0.750 | 0.740 | 0.770 | 40.2% |
| 10 | Time-to-collision rule | none | 0.612 | 0.604 | 0.593 | 0.591 | 100% |

Public and private mAP follow Nexar's own grouping; the 'All' columns pool every clip. Parameter counts and the false-alarm column are from [1].

Sources (paths in the private research repo these were extracted from):
1. `docs/BENCHMARK.md`, section 'Current result' (official Nexar test, 1,344 clips; one training run per model).
2. `webui/data/models.js` (the comparison site's per-model official numbers; every number for this model matches [1]).
4. The app repo's iOS notes, section 'Second collision model' (branch `feature/ios-two-frame`): iPhone 15 Pro, Core ML fp16, one run, Debug build, clip_00132 replayed in real time.

## What worked / what failed

- Horizon outputs beat yes/no labels on the same network: AP 0.882 vs 0.868, though false alarms at 80% recall are 19.6% vs 18.5% [1]; one seed, so the gap is borderline.
- It needs only the collision time (no annotator alert), which makes labels cheap.
- On the phone the optical-flow computation and preprocessing sit inside the Core ML graph (Farneback flow ported from OpenCV's CPU code). The self-check on two golden windows passed on all compute units; 17.0 ms per prediction with all units, 21.1 ms CPU+GPU, 126.9 ms CPU only [4].
- It depends on a vehicle mask. In the app the mask comes from the app's detector boxes, which differ from the YOLOv8m-seg masks used in training; on one collision clip (00132) the peak smoothed risk was 0.43 at the impact instead of the reference 0.95 [4]. One case, not a statistic.
- In the demo it warns on the first frame of both collision clips and at 0.13 s on the normal clip 01333 (its warning level is only 0.158): a sensitive detector, not an early-warning timer.

## How it works

```mermaid
flowchart LR
    P[previous frame] --> FL[Farneback optical flow]
    C[current frame] --> FL
    VM[vehicle mask: YOLOv8m-seg in training, detector boxes on the phone] --> MB
    C --> IB[image branch: ResNet18, frozen trunk, masked frame]
    FL --> MB[motion branch: ResNet18 on flow magnitude, angle, mask]
    IB --> CAT[concat 1024]
    MB --> CAT
    CAT --> HD[4 horizon logits: 0.5 / 1.0 / 1.5 / 2.0 s]
    HD --> RK[risk = mean of the four sigmoids]
    RK --> SM[smooth 0.2/0.3/0.5 over the last 3 frames]
```

- `fcw_lab.TwoStream` (image ResNet18 with frozen trunk plus a new 512-512 layer, motion ResNet18, linear head) and `fcw_zoo.MultiHorizon` (same, head = `Linear(1024, 4)`).
- Labels (`horizon_target`): in a collision clip, horizon h is 1 when the frame is within h seconds of the collision; normal clips are 0 everywhere. Loss: BCE over the four outputs. `train_horizons`: 4 random frames per clip per epoch, batch 32, AdamW (1e-3 head, 1e-4 for the ResNet parts), 15 epochs.
- Risk = mean of the four sigmoids, then the 3-frame causal average.
- Core ML (`export/zwager_coreml.py`): inputs `previous` and `current` (640x360 RGB) and `mask` (256x144); outputs `risk`, `horizons` (4) and `heat` (1x18x32 map used by the comparison site). `export/zwager_check_mac.py` compares Core ML with the reference on golden windows.
- Swift excerpts (`export/ios/`): `TwoFrameLogic.swift` (frame pairing every 0.1 s, mask from detector boxes, smoothing and thresholds; Foundation only) and `TwoFrameCollisionModel.swift` (Core ML wrapper, compute-unit self-check). They are excerpts of an app and do not build alone.

## How to train

Needs the Nexar dataset (about 25 GB of training videos) and a GPU. Features (frames at 10 fps, flow, vehicle masks) are built once by `fcw_lab.build_features` (needs `ultralytics` and a YOLOv8m-seg weight file you supply).
```python
import sys; sys.path.insert(0, "src/fcw")
import fcw_lab as L, fcw_zoo as Z, torch
parts = {p: L.load_clips(FEAT, p) for p in ("train", "val", "test")}
device = torch.device("cuda")
model, best = Z.fit("horizons", Z.MultiHorizon, Z.train_horizons, parts, device, "work", epochs=15)
scores = Z.score_system(model, parts["test"], device)
```
Export (macOS, coremltools): see the header of `export/zwager_coreml.py`; it needs the trained `horizons.pt`, which is not in this repo (see Checkpoints). Not re-run end to end after the copy (unverified).

## How to run

Commands below were run from a clean shell with Python 3.11 in a virtual environment that already had torch 2.15.0, numpy 2.4.6, opencv 5.1.0 and timm 1.0.31 (versions as in `requirements.txt`); nothing was downloaded for the check. Commands marked (unverified) were not run.

torchvision downloads the ResNet18 ImageNet weights (about 45 MB) on first use; the check here used the copy already in its cache.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke.py                              # model, one training step and horizon targets on synthetic features
python scripts/check_coreml.py PATH/zwager_horizons_fp16.mlpackage   # optional, macOS + coremltools: loads the package and runs blank inputs
python scripts/render_demo.py --out media/demo.mp4
```


## Checkpoints

Weights are not in git. They are assets of the GitHub Release [v1.0](https://github.com/workcaominh-gif/two-frame-collision-horizons/releases/tag/v1.0):

- `horizons_fp16.pt`: PyTorch fp16 weights (`fcw_zoo.MultiHorizon` state_dict), AP 0.882 / AUC 0.880 on the Nexar official test. Recovered from the project's cloud archive after this README was first written.
- `zwager_horizons_fp16.mlpackage.zip`: the Core ML fp16 package used on iPhone, load-checked with `scripts/check_coreml.py`.

Download both into `release/`. Sizes and hashes are listed on the release page; licences in NOTICE.md.

## Data and licences

Nexar Dashcam Collision Prediction dataset (Nexar Open Data License; citation in NOTICE.md). Other third-party code and models are listed in NOTICE.md. Our code is MIT (LICENSE).

## Limitations

- One seed; the 0.014 AP gain over yes/no labels is borderline.
- Needs a vehicle mask; the phone substitute (detector boxes) differs from training masks and can lower the risk (clip 00132).
- The iPhone timing is one run on one phone (15 Pro) in a Debug build; 17.0 ms is the model alone, with the whole app pipeline p50 25.3 ms and p95 34.5 ms [4].
- The Swift files are excerpts of an app and do not compile alone.
- Scored at the last frame only; run continuously it warns very early and on normal clips (see the demo).
- No PyTorch weights file of this model was found locally, only the Core ML package.

## Citation of work built on

- Max Zwager, 'Two Frames Is All You Need' (Nexar challenge, 3rd place), <https://github.com/maxzw/nexar-collision-prediction>: the original public solution, credited here. Our `fcw_lab.py` is a reimplementation from its write-up.
- Temporal Occurrence Prediction, NeurIPS 2025, arXiv 2510.22260 (horizon outputs).
- He et al., ResNet, CVPR 2016.
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction

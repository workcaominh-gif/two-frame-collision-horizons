# Checkpoints

**No PyTorch weights were prepared for this repo.** Expected: a `fcw_zoo.MultiHorizon` state_dict (`horizons.pt`). Searched on 7 Dec 2026: `eval/fcw/ckpt_local/`, the local models folder (`fcw/models`, `fcw/export`), the external drive's project folders by file name (horizons, student_vits, zwager, gru, riskprop, naive) and the cloud-drive checkpoint listing (`DRIVE_CHECKPOINTS_LISTING.txt`: only nuScenes, world-model and `*/student_stage1.pt` JEPA-pretrain files are listed). Nothing matched, so no fp16 slimming or output check was possible. The earlier model-zoo repo says these weights 'exist only on a cloud drive'; they are not in the checkpoint listing the coordinator provided, so the Drive location needs to be confirmed (unverified).

## Core ML package found locally

| File | Local source | Directory size | Zip size (B) | Zip sha256 | Format | What it is |
|---|---|---|---|---|---|---|
| `release/zwager_horizons_fp16.mlpackage.zip` | `models_offapp/ios/zwager_horizons_fp16.mlpackage` (research repo / local models folder) | 49M | 41,890,794 | `2887a56db6f6f85d93d224c18a809f33c7ad70062bd21b26de677e5fc8c59745` | Core ML mlpackage, fp16, zipped with `zip -r -X` (hash depends on file timestamps and identifies this zip only) | the two-frame model with 4 horizon heads; optical flow (Farneback port) and preprocessing inside the graph; inputs previous/current 640x360 RGB + mask 256x144; outputs risk, horizons, heat |

Load check (`scripts/check_coreml.py`, coremltools on macOS): loaded and ran blank inputs.
```
input previous image RGB 640 x 360
input current image RGB 640 x 360
input mask image L 256 x 144
output risk (1,) first values [0.024]
output horizons (4,) first values [0.0169 0.0154 0.0253 0.0382]
output heat (1, 18, 32) first values [0. 0. 0. 0.]
core ml load + predict OK
```
The numerical output was not compared with a PyTorch reference here (no PyTorch weights); the iPhone self-check of the original package is in the README.

Publishable: yes, with attribution (trained on Nexar data under the Nexar Open Data License). The zip is in `release/` (gitignored) for upload as a release asset.

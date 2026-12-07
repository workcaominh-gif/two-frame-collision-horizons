# Third-party code, models and data

Our code (MIT, see LICENSE) is our own implementation from papers and write-ups. Licences marked (unverified) were not checked against the upstream text.

## Code and models built on
- **Max Zwager, "Two Frames Is All You Need"**, 3rd place of the Nexar challenge: <https://github.com/maxzw/nexar-collision-prediction>. The repo's GitHub page shows an MIT licence (looked up 7 Dec 2026; the LICENSE file itself was not read). `fcw_lab.py` is our reimplementation from the write-up; no code was copied from that repo.
- Temporal Occurrence Prediction (NeurIPS 2025, arXiv 2510.22260): idea reimplemented, no code copied.
- ResNet18 ImageNet weights (torchvision).
- YOLOv8m-seg (Ultralytics, AGPL-3.0 (unverified)) for the vehicle masks of the shared feature files; not included.
- OpenCV Farneback optical flow (Apache-2.0 (unverified)); `export/zwager_coreml.py` ports its CPU code into the Core ML graph.

## Data
- **Nexar Dashcam Collision Prediction dataset**, Nexar Open Data License. Required citation:
  Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
  The clips in `media/clips/` are excerpts of at most 10 s each (from the dataset's training videos, in our held-out split), shown with this model's saved outputs. They remain Nexar's.

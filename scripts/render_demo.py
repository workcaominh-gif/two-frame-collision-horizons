"""Render a demo: a Nexar clip on the left, this model's saved risk over time on the right (data: demo_data/clips.json).

  python scripts/render_demo.py --out media/demo.mp4
Only saved model outputs are drawn (nothing is predicted here). The model counts as "warning" when its risk is at or
above its own warning level, "danger" at its danger level (both from demo_data/clips.json).
"""
import argparse, json, os, subprocess, tempfile
import cv2
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
ap.add_argument("--data", default="demo_data/clips.json"); ap.add_argument("--clips", default="media/clips"); a = ap.parse_args()
D = json.load(open(a.data)); key, th = D["model"], D["thresholds"]
NAME = D.get("title", key)
W, H, CW = 560, 315, 440
tmpdir = tempfile.mkdtemp(); parts = []
for c in D["clips"]:
    cap = cv2.VideoCapture(os.path.join(a.clips, c["file"])); fps = cap.get(cv2.CAP_PROP_FPS); dur = c["duration"]
    se = c["series"][key]; ts, vs = np.array(se["t"]), np.array(se["v"])
    raw = os.path.join(tmpdir, f"{c['id']}.mp4"); vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W + CW, H)); i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        t = i / fps; i += 1
        img = np.full((H, W + CW, 3), 24, np.uint8); img[:, :W] = cv2.resize(f, (W, H))
        X = lambda s_: int(W + 20 + (CW - 40) * s_ / dur); Y = lambda v: int(H - 70 - (H - 120) * min(1, max(0, v)))
        for lvl, col in ((th["warn"], (80, 200, 255)), (th["danger"], (60, 60, 230))):
            cv2.line(img, (X(0), Y(lvl)), (X(dur), Y(lvl)), col, 1)
        pts = [(X(a_), Y(b_)) for a_, b_ in zip(ts, vs) if a_ <= t]
        for p, q in zip(pts[:-1], pts[1:]): cv2.line(img, p, q, (200, 230, 40), 2, cv2.LINE_AA)
        for sec, name, col in ((c.get("alert"), "annotator alert", (120, 220, 120)), (c["anchor"] if c["label"] else None, "collision", (60, 60, 230))):
            if sec: cv2.line(img, (X(sec), 40), (X(sec), H - 70), col, 1); cv2.putText(img, name, (X(sec) - 98 if name.startswith("annot") else X(sec) + 4, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        k = max(0, np.searchsorted(ts, t, side="right") - 1); cur = float(vs[k]) if ts[0] <= t else 0.0
        state = "DANGER" if cur >= th["danger"] else "WARN" if (cur > th["warn"] if th["warn"] <= 0 else cur >= th["warn"]) else "quiet"
        col = {"DANGER": (60, 60, 230), "WARN": (80, 200, 255), "quiet": (170, 170, 170)}[state]
        cv2.putText(img, NAME[:48], (W + 12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(img, f"risk {cur:.2f}  {state}", (W + 12, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        cv2.putText(img, f"clip {c['id']} ({'collision' if c['label'] else 'normal driving'}), t = {t:4.1f} s", (W + 12, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(img, "Nexar clip, saved model output", (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(img)
    vw.release(); parts.append(raw)
lst = os.path.join(tmpdir, "list.txt"); open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-vcodec", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p", a.out], check=True)
print("wrote", a.out)

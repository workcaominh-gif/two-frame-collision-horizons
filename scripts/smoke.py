import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
import numpy as np, torch
import fcw_lab as L, fcw_zoo as Z
torch.manual_seed(0)
# Synthetic input in the stored feature format: uint8 N x 144 x 256 x 6 = RGB, flow magnitude, flow angle, vehicle mask.
x = torch.randint(0, 255, (4, L.H, L.W, 6), dtype=torch.uint8)
x[..., 5] = 255 * (torch.rand(4, L.H, L.W) > 0.7)
m = Z.MultiHorizon().eval()
with torch.no_grad():
    z = m(L.prepare(x, False))
print("parameters:", sum(q.numel() for q in m.parameters()), "logits shape:", tuple(z.shape)); assert z.shape == (4, 4)
print("risk", torch.sigmoid(z).mean(1).numpy().round(3))
m.train(); opt = Z._optimizer(m, 1e-3)
y = torch.tensor([Z.horizon_target(dict(label=1, times=[-0.8]), 0)] * 4)   # a frame 0.8 s before the collision
loss = torch.nn.functional.binary_cross_entropy_with_logits(m(L.prepare(x, True)).float(), y); opt.zero_grad(); loss.backward(); opt.step()
print("target", y[0].tolist(), "train step OK", float(loss)); print("smoke OK")

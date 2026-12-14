"""Init-amplitude check: Zou's saved initial nets (model_0) -> u0 on our grid; raw vs x(1-x)y(1-y) ansatz vs 16x ansatz.
Reports amplitude stats and the reference reached by Newton started directly from u0 (a proxy for the basin, not training)."""
import sys, json
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).parent.resolve(); sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
import pde2d_newton as PN
refs = list(np.load(PN.ROOT / "experiments/results/pde2d_fd_references.npz")["refs"])
m = torch.load(HERE / "runs/zou_n100/checkpoints/model_0_case6_high", map_location="cpu")
x = torch.tensor(PN.X.reshape(-1, 1), dtype=torch.float32); y = torch.tensor(PN.Y.reshape(-1, 1), dtype=torch.float32)
with torch.no_grad():
    U = m.forward(x, y).numpy()[:, :, 0].reshape(-1, PN.M, PN.M)
B = PN.X * (1 - PN.X) * PN.Y * (1 - PN.Y)
out = {}
for name, F in (("raw", U), ("hardbc", U * B), ("hardbc16", 16 * U * B)):
    lab = []
    for u in F:
        up, r, ok = PN.newton(u.ravel())
        lab.append(PN.match(up.reshape(PN.M, PN.M), refs)[0] if ok else -1)
    lab = np.array([-2 if l is None else l for l in lab])
    out[name] = dict(rms_amp_median=float(np.median(np.sqrt((F ** 2).mean(axis=(1, 2))))),
                     counts={str(i + 1): int((lab == i).sum()) for i in range(10)}, failed=int((lab == -1).sum()), other=int((lab == -2).sum()))
    print(name, out[name], flush=True)
json.dump(out, open(HERE / "runs/init_basins.json", "w"), indent=1)

"""Validate a saved 1000-member Bratu ensemble checkpoint (outputs/1d_bratu/<run>/checkpoints/final.pt)
against the analytic solution, for each candidate lambda. Usage: python experiments/bratu_eval_checkpoint.py <run_id> [lam ...]"""
import sys, json, importlib
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent))
from bratu_validation import thetas, analytic
models = importlib.import_module("1d_bratu.models")

run = sys.argv[1]; lams = [float(a) for a in sys.argv[2:]] or [1.0, 2.0]
sd = torch.load(ROOT / "outputs/1d_bratu" / run / "checkpoints/final.pt", map_location="cpu")
n = sd["theta"].shape[0]
model = models.PNN(1, 1, n=n, std=1.0, factor=1.0, units=50)
model.load_state_dict(sd)
xd = torch.linspace(0, 1, 401).reshape(-1, 1)
out = {}
for lam in lams:
    xe = xd.repeat(n, 1, 1).requires_grad_(True)
    lt = torch.tensor(lam)
    u = model(xe, lt)
    ux = torch.autograd.grad(u, xe, torch.ones_like(u), create_graph=True)[0]
    uxx = torch.autograd.grad(ux, xe, torch.ones_like(ux), create_graph=True)[0]
    res = ((uxx + lt * torch.exp(u)) ** 2).mean(dim=(1, 2)).detach().numpy()
    u = u.detach().numpy()[:, :, 0]
    refs = [analytic(xd.numpy()[:, 0], lam, t) for t in thetas(lam)]
    errs = np.stack([np.linalg.norm(u - r[None], axis=1) / np.linalg.norm(r) for r in refs], 1)
    best, br = errs.min(1), errs.argmin(1); ok = best < 0.05
    out[str(lam)] = dict(n=n, median_res=float(np.median(res)), median_err=float(np.median(best)),
        lower=int(((br == 0) & ok).sum()), upper=int(((br == 1) & ok).sum()), failed=int((~ok).sum()),
        upper_umid=float(np.median(u[(br == 1) & ok][:, 200])) if ((br == 1) & ok).any() else None,
        umid_lt3=int((u[:, 200] < 3).sum()), umid_ge3=int((u[:, 200] >= 3).sum()))
    print(lam, json.dumps(out[str(lam)]))
json.dump(out, open(ROOT / "experiments/results" / f"checkpoint_eval_{run}.json", "w"), indent=1)

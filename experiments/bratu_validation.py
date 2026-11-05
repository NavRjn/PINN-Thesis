"""Reference-validated 1D Bratu experiment.

u'' + lam*exp(u) = 0, u(0)=u(1)=0.  Analytic solutions:
  u(x) = -2 ln( cosh((x-1/2)*theta/2) / cosh(theta/4) ),  theta = sqrt(2*lam)*cosh(theta/4).
For lam < lam_c ~ 3.5138 there are two roots theta (two branches).

Trains the repo's PNN ensemble (1d_bratu/models.py, same residual loss as problem.py)
and reports, per member: residual loss, relative L2 error against the closest analytic
branch, and branch assignment. Usage: python experiments/bratu_validation.py
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "1d_bratu"))
import importlib
models = importlib.import_module("1d_bratu.models")


def thetas(lam):
    f = lambda t: t - np.sqrt(2 * lam) * np.cosh(t / 4)
    # maximiser of f: f'(t)=1-sqrt(2lam)/4 sinh(t/4)=0
    t0 = 4 * np.arcsinh(4 / np.sqrt(2 * lam))
    if f(t0) < 0:
        return []
    return [brentq(f, 1e-9, t0), brentq(f, t0, 60.0)]


def analytic(x, lam, theta):
    return -2 * np.log(np.cosh((x - 0.5) * theta / 2) / np.cosh(theta / 4))


def run(lam, n, std, units, iters, lr, seed, device="cpu"):
    torch.manual_seed(seed); np.random.seed(seed)
    model = models.PNN(1, 1, n=n, std=std, factor=1.0, units=units).to(device)
    opt = torch.optim.Adam([model.theta], lr=lr)
    x = torch.linspace(0, 1, 100).reshape(-1, 1)
    xe = x.repeat(n, 1, 1).to(device).requires_grad_(True)
    lam_t = torch.tensor(float(lam), device=device)
    for i in range(iters):
        opt.zero_grad()
        u = model(xe, lam_t)
        ux = torch.autograd.grad(u, xe, torch.ones_like(u), create_graph=True)[0]
        uxx = torch.autograd.grad(ux, xe, torch.ones_like(ux), create_graph=True)[0]
        mwl = ((uxx + lam_t * torch.exp(u)) ** 2).mean(dim=(1, 2))
        mwl.mean().backward()
        opt.step()
    # final evaluation on a dense grid (independent of the training grid)
    xd = torch.linspace(0, 1, 401).reshape(-1, 1)
    xde = xd.repeat(n, 1, 1).to(device).requires_grad_(True)
    u = model(xde, lam_t)
    ux = torch.autograd.grad(u, xde, torch.ones_like(u), create_graph=True)[0]
    uxx = torch.autograd.grad(ux, xde, torch.ones_like(ux), create_graph=True)[0]
    res = ((uxx + lam_t * torch.exp(u)) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()
    u = u.detach().cpu().numpy()[:, :, 0]
    xs = xd.numpy()[:, 0]
    refs = [analytic(xs, lam, t) for t in thetas(lam)]
    errs = np.stack([np.linalg.norm(u - r[None], axis=1) / np.linalg.norm(r) for r in refs], 1)
    branch = errs.argmin(1)
    best = errs.min(1)
    return dict(res=res, err=best, branch=branch, errs=errs, umid=u[:, 200])


def summarize(r, tol=0.05):
    ok = r["err"] < tol
    out = dict(n=len(r["err"]),
               success_rate=float(ok.mean()),
               branch0=int(((r["branch"] == 0) & ok).sum()),
               branch1=int(((r["branch"] == 1) & ok).sum()),
               failures=int((~ok).sum()),
               median_res=float(np.median(r["res"])),
               median_err_ok=float(np.median(r["err"][ok])) if ok.any() else None,
               median_err_all=float(np.median(r["err"])))
    # does residual loss predict accuracy? Spearman correlation across members
    from scipy.stats import spearmanr
    out["spearman_res_err"] = float(spearmanr(r["res"], r["err"])[0])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--stds", type=float, nargs="+", default=[1.0])
    ap.add_argument("--units", type=int, default=50)
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("analytic thetas:", thetas(a.lam),
          "u_mid:", [float(analytic(np.array([0.5]), a.lam, t)[0]) for t in thetas(a.lam)])
    allres = {}
    for std in a.stds:
        t = time.time()
        r = run(a.lam, a.n, std, a.units, a.iters, a.lr, a.seed, device=a.device)
        s = summarize(r); s["seconds"] = time.time() - t
        print(f"std={std}", json.dumps(s))
        allres[str(std)] = s
        np.savez(out / f"bratu_lam{a.lam}_std{std}_it{a.iters}_seed{a.seed}.npz", **r)
    json.dump(allres, open(out / f"summary_lam{a.lam}_it{a.iters}_seed{a.seed}.json", "w"), indent=1)

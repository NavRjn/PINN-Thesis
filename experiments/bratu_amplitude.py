"""Bratu: does the initial output amplitude decide the branch? (day 2026-12-13, approved; predictions M1-M3 fixed before running)
Same ensemble as bratu_validation.py (PNN, 2x50 tanh, input (x, lambda), N(0, std^2) init, Adam 1e-3, 100 points, 5000 its, lambda=1),
with one change in how the output is formed:
  ansatz : u = x(1-x) NN                       (the report's setup; existing results)
  soft   : u = NN, loss + mean(u(0)^2 + u(1)^2)  (penalty BC, as Zou's 2D script)
  x4     : u = 4 x(1-x) NN                     (amplitude x4, but the output also moves 4x faster under Adam)
  off4   : u = x(1-x) (NN + 3 NN_0), NN_0 frozen initial copy (initial field x4, same training dynamics as ansatz)
Also records the RMS of the initial output field (x-axis of the amplitude plot). --init_only: only that, for given stds.
Usage: python experiments/bratu_amplitude.py --variant soft --stds 1 --seeds 0 1 2 3 4
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "1d_bratu"))
import importlib
models = importlib.import_module("1d_bratu.models")
butils = importlib.import_module("1d_bratu.utils")
from bratu_validation import thetas, analytic, summarize

OUT = ROOT / "experiments" / "results" / "bratu_amplitude"


def raw_net(model, theta, x, lam):
    """PNN forward without the x(1-x) factor (copied from 1d_bratu/models.py PNN.forward)."""
    var_list = butils.unflatten(theta, model.shapes)
    weights, bias = var_list[:len(var_list) // 2], var_list[len(var_list) // 2:]
    out = torch.cat([x, lam.expand(x.shape[0], x.shape[1], 1)], dim=-1)
    for i in range(len(weights) - 1):
        out = torch.tanh(torch.einsum("nbi,nij->nbj", out, weights[i]) + bias[i])
    return torch.einsum("nbi,nij->nbj", out, weights[-1]) + bias[-1]


def make_u(variant, model, theta0):
    B = lambda x: x * (1 - x)
    if variant == "ansatz":
        return lambda x, lam: B(x) * raw_net(model, model.theta, x, lam)
    if variant == "x4":
        return lambda x, lam: 4 * B(x) * raw_net(model, model.theta, x, lam)
    if variant == "off4":
        return lambda x, lam: B(x) * (raw_net(model, model.theta, x, lam) + 3 * raw_net(model, theta0, x, lam))
    if variant == "soft":
        return lambda x, lam: raw_net(model, model.theta, x, lam)
    raise ValueError(variant)


def run(variant, std, seed, n=50, iters=5000, lam=1.0, init_only=False):
    torch.manual_seed(seed); np.random.seed(seed)
    model = models.PNN(1, 1, n=n, std=std, factor=1.0, units=50)
    theta0 = model.theta.detach().clone()
    U = make_u(variant, model, theta0)
    lam_t = torch.tensor(float(lam))
    xd = torch.linspace(0, 1, 401).reshape(-1, 1).repeat(n, 1, 1)
    with torch.no_grad():
        init_rms = U(xd, lam_t)[:, :, 0].pow(2).mean(1).sqrt().numpy()
    rec = dict(variant=variant, std=std, seed=seed, n=n, iters=iters, init_rms_median=float(np.median(init_rms)))
    if init_only:
        return rec, None
    opt = torch.optim.Adam([model.theta], lr=1e-3)
    xe = torch.linspace(0, 1, 100).reshape(-1, 1).repeat(n, 1, 1).requires_grad_(True)
    xb = torch.tensor([[0.0], [1.0]]).repeat(n, 1, 1)
    for _ in range(iters):
        opt.zero_grad()
        u = U(xe, lam_t)
        ux = torch.autograd.grad(u, xe, torch.ones_like(u), create_graph=True)[0]
        uxx = torch.autograd.grad(ux, xe, torch.ones_like(ux), create_graph=True)[0]
        loss = ((uxx + lam_t * torch.exp(u)) ** 2).mean(dim=(1, 2))
        if variant == "soft":
            loss = loss + U(xb, lam_t).pow(2).mean(dim=(1, 2))
        loss.mean().backward()
        opt.step()
    xde = xd.clone().requires_grad_(True)
    u = U(xde, lam_t)
    ux = torch.autograd.grad(u, xde, torch.ones_like(u), create_graph=True)[0]
    uxx = torch.autograd.grad(ux, xde, torch.ones_like(ux), create_graph=True)[0]
    res = ((uxx + lam_t * torch.exp(u)) ** 2).mean(dim=(1, 2)).detach().numpy()
    u = u.detach().numpy()[:, :, 0]
    xs = xd[0, :, 0].numpy()
    refs = [analytic(xs, lam, t) for t in thetas(lam)]
    errs = np.stack([np.linalg.norm(u - r[None], axis=1) / np.linalg.norm(r) for r in refs], 1)
    r = dict(res=res, err=errs.min(1), branch=errs.argmin(1), errs=errs, umid=u[:, 200], init_rms=init_rms)
    rec.update(summarize(r))
    rec["upper_frac"] = rec["branch1"] / n
    rec["ref_rms"] = [float(np.sqrt((ref ** 2).mean())) for ref in refs]
    return rec, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["ansatz", "soft", "x4", "off4"])
    ap.add_argument("--stds", type=float, nargs="+", default=[1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--init_only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for std in a.stds:
        for seed in a.seeds:
            t = time.time()
            rec, r = run(a.variant, std, seed, iters=a.iters, init_only=a.init_only)
            rec["seconds"] = round(time.time() - t, 1)
            print(json.dumps({k: rec[k] for k in rec if k in ("variant", "std", "seed", "init_rms_median", "upper_frac", "failures", "median_res", "seconds")}), flush=True)
            tag = f"{a.variant}_std{std}_seed{seed}_it{a.iters}" + ("_init" if a.init_only else "")
            json.dump(rec, open(OUT / f"{tag}.json", "w"), indent=1)
            if r is not None:
                np.savez_compressed(OUT / f"{tag}.npz", **r)

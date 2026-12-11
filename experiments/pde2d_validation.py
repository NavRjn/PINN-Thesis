"""2D PDE: 0.05*lap(u) + u^2 - 2 sin(pi x) sin(pi y) = 0 on (0,1)^2, u=0 on boundary.

1. Finite-difference + Newton reference solutions from many initial guesses -> distinct branches.
2. Trains the repo's PNN2D ensemble (hard-constrained ansatz, same residual as 2d_pde/problem.py)
   and measures relative L2 error to the closest FD branch and branch recovery.
Usage: python experiments/pde2d_validation.py
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from importlib import import_module
models = import_module("2d_pde.models")

EPS = 0.05


def fd_branches(M=48, tries=400, seed=0):
    h = 1.0 / (M + 1)
    xs = np.linspace(h, 1 - h, M)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    f = 2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    I = sp.identity(M)
    T = sp.diags([1, -2, 1], [-1, 0, 1], shape=(M, M))
    L = (sp.kron(T, I) + sp.kron(I, T)) / h ** 2
    rng = np.random.default_rng(seed)
    sols = []
    for k in range(tries):
        # random smooth start: a few low sine modes with random signs/amplitudes
        u = np.zeros_like(X)
        for p in range(1, 4):
            for q in range(1, 4):
                u += rng.normal(0, 3.0 / (p * q)) * np.sin(p * np.pi * X) * np.sin(q * np.pi * Y)
        u = u.ravel()
        for _ in range(80):
            F = EPS * (L @ u) + u ** 2 - f.ravel()
            J = EPS * L + sp.diags(2 * u)
            du = spl.spsolve(J.tocsc(), -F)
            t = 1.0
            n0 = np.linalg.norm(F)
            while t > 1e-3 and np.linalg.norm(EPS * (L @ (u + t * du)) + (u + t * du) ** 2 - f.ravel()) > n0:
                t *= 0.5  # damped Newton
            u = u + t * du
            if np.linalg.norm(t * du) < 1e-10:
                break
        F = EPS * (L @ u) + u ** 2 - f.ravel()
        if np.linalg.norm(F) / np.sqrt(F.size) < 1e-8:
            if not any(np.linalg.norm(u - s) / np.linalg.norm(s) < 1e-4 for s in sols):
                sols.append(u.copy())
    return xs, [s.reshape(M, M) for s in sols]


def train_ensemble(n, units, std, iters, lr, seed, n_domain=2000, trunc_rel=False, device="cpu"):
    torch.manual_seed(seed)
    model = models.PNN2D(2, 1, units=units, n=n, std=std)
    if trunc_rel:  # nn.init.trunc_normal_ cuts at ABSOLUTE +-2 by default (std=3 -> actual std 1.12); cut at +-2*std instead
        for p in list(model._weights) + list(model._bias):
            torch.nn.init.trunc_normal_(p, mean=0, std=std, a=-2 * std, b=2 * std)
    model = model.to(device)  # init happens on CPU first, so the initial weights do not depend on the device
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for i in range(iters):
        opt.zero_grad()
        x = torch.rand(n_domain, 1, device=device).repeat(n, 1, 1).requires_grad_(True)
        y = torch.rand(n_domain, 1, device=device).repeat(n, 1, 1).requires_grad_(True)
        u = x * (1 - x) * y * (1 - y) * model(x, y)
        ux = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
        uxx = torch.autograd.grad(ux, x, torch.ones_like(ux), create_graph=True)[0]
        uy = torch.autograd.grad(u, y, torch.ones_like(u), create_graph=True)[0]
        uyy = torch.autograd.grad(uy, y, torch.ones_like(uy), create_graph=True)[0]
        res = EPS * (uxx + uyy) + u ** 2 - 2 * torch.sin(np.pi * x) * torch.sin(np.pi * y)
        loss_each = (res ** 2).mean(dim=(1, 2))
        loss_each.mean().backward()
        opt.step()
        if (i + 1) % 1000 == 0:
            print(f"it {i + 1} median loss {loss_each.median().item():.2e}", flush=True)
    return model.cpu(), loss_each.detach().cpu().numpy()


def evaluate(model, xs, refs):
    M = len(xs)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    x = torch.tensor(X.reshape(-1, 1), dtype=torch.float32)
    y = torch.tensor(Y.reshape(-1, 1), dtype=torch.float32)
    with torch.no_grad():
        u = (x * (1 - x) * y * (1 - y))[None] * model(x, y)
    u = u.numpy()[:, :, 0]
    errs = np.stack([np.linalg.norm(u - r.reshape(1, -1), axis=1) / np.linalg.norm(r) for r in refs], 1)
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--units", type=int, default=50)
    ap.add_argument("--std", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_domain", type=int, default=2000)
    ap.add_argument("--refs_only", action="store_true")
    ap.add_argument("--trunc_rel", action="store_true", help="truncate the init at +-2*std (TensorFlow convention) instead of +-2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    xs, refs = fd_branches()
    print("FD branches found:", len(refs),
          "max|u|:", [round(float(np.abs(r).max()), 3) for r in refs],
          "u(.5,.5):", [round(float(r[len(xs) // 2, len(xs) // 2]), 3) for r in refs])
    t = time.time()
    np.savez(out / "pde2d_fd_references.npz", xs=xs, refs=np.stack(refs))
    if a.refs_only:
        raise SystemExit
    model, loss = train_ensemble(a.n, a.units, a.std, a.iters, a.lr, a.seed, a.n_domain, a.trunc_rel, a.device)
    errs = evaluate(model, xs, refs)
    best = errs.min(1); br = errs.argmin(1)
    ok = best < 0.05
    s = dict(std=a.std, trunc_rel=a.trunc_rel, n_domain=a.n_domain, n_fd_branches=len(refs), fd_umid=[float(r[len(xs)//2, len(xs)//2]) for r in refs], n=a.n, iters=a.iters, seconds=time.time() - t,
             success_rate=float(ok.mean()),
             per_branch_recovered=[int(((br == b) & ok).sum()) for b in range(len(refs))],
             median_err=float(np.median(best)), median_loss=float(np.median(loss)))
    print(json.dumps(s))
    json.dump(s, open(out / f"summary_2d_n{a.n}_std{a.std}{'_rel' if a.trunc_rel else ''}_it{a.iters}_seed{a.seed}.json", "w"), indent=1)
    np.savez(out / f"pde2d_n{a.n}_std{a.std}{'_rel' if a.trunc_rel else ''}_it{a.iters}_seed{a.seed}.npz", errs=errs, loss=loss)

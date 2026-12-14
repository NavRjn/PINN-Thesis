"""Shared finite-difference Newton solver for the 2D problem 0.05*Lap(u) + u^2 - 2 sin(pi x) sin(pi y) = 0, u = 0 on the boundary
(same discretization as pde2d_validation.fd_branches: M x M interior points, second-order 5-point Laplacian, damped Newton).
Also: the extended reference search (C0 check) and symmetry-orbit bookkeeping.
Usage (repo root): python experiments/pde2d_newton.py --search 2000   -> experiments/results/pde2d_fd_references_search2000.npz
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

EPS, M = 0.05, 48
ROOT = Path(__file__).resolve().parents[1]


def operators(M=M):
    h = 1.0 / (M + 1)
    xs = np.linspace(h, 1 - h, M)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    f = (2 * np.sin(np.pi * X) * np.sin(np.pi * Y)).ravel()
    I = sp.identity(M); T = sp.diags([1, -2, 1], [-1, 0, 1], shape=(M, M))
    L = ((sp.kron(T, I) + sp.kron(I, T)) / h ** 2).tocsr()
    return xs, X, Y, f, L


XS, X, Y, F_, L_ = operators()


def resid(u):
    return EPS * (L_ @ u) + u ** 2 - F_


def newton(u, iters=80):
    """Damped Newton from u (flattened interior field). Returns (u, rms residual, converged)."""
    u = u.astype(np.float64).copy()
    for _ in range(iters):
        Fv = resid(u)
        du = spl.spsolve((EPS * L_ + sp.diags(2 * u)).tocsc(), -Fv)
        t, n0 = 1.0, np.linalg.norm(Fv)
        while t > 1e-3 and np.linalg.norm(resid(u + t * du)) > n0:
            t *= 0.5
        u = u + t * du
        if np.linalg.norm(t * du) < 1e-10:
            break
    r = float(np.linalg.norm(resid(u)) / np.sqrt(u.size))
    return u, r, r < 1e-8


def images(u2):
    out = [u2]
    for _ in range(3):
        out.append(np.rot90(out[-1]))
    return out + [o.T for o in out[:4]]


def match(u2, refs, tol=1e-4):
    d = [np.linalg.norm(u2 - r) / np.linalg.norm(r) for r in refs]
    i = int(np.argmin(d))
    return (i, d[i]) if d[i] < tol else (None, d[i])


def search(tries, seed=1):
    """Wider search than fd_branches: sine modes up to 5x5, random overall amplitude in [0.5, 8]."""
    rng = np.random.default_rng(seed)
    sols = []
    for k in range(tries):
        u = np.zeros_like(X); amp = rng.uniform(0.5, 8.0)
        for p in range(1, 6):
            for q in range(1, 6):
                u += rng.normal(0, amp / (p * q)) * np.sin(p * np.pi * X) * np.sin(q * np.pi * Y)
        u, r, ok = newton(u.ravel())
        if ok and not any(np.linalg.norm(u - s) / np.linalg.norm(s) < 1e-4 for s in sols):
            sols.append(u.copy())
        if (k + 1) % 200 == 0:
            print(f"{k + 1} tries, {len(sols)} distinct solutions", flush=True)
    return [s.reshape(M, M) for s in sols]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", type=int, default=2000)
    a = ap.parse_args()
    old = np.load(ROOT / "experiments" / "results" / "pde2d_fd_references.npz")["refs"]
    sols = search(a.search)
    new = [s for s in sols if match(s, old)[0] is None]
    ctr = lambda r: float(r[M // 2 - 1:M // 2 + 1, M // 2 - 1:M // 2 + 1].mean())
    # orbit check of the new ones
    orbit_closed = all(any(match(im, sols)[0] is not None for _ in [0]) for s in sols for im in images(s))
    out = dict(tries=a.search, n_found=len(sols), n_old=len(old), n_new=len(new),
               old_all_found=all(any(match(o, sols)[0] is not None for _ in [0]) for o in old),
               new_centre_values=[ctr(s) for s in new], new_max_abs=[float(np.abs(s).max()) for s in new],
               found_set_closed_under_symmetry=bool(orbit_closed))
    np.savez(ROOT / "experiments" / "results" / f"pde2d_fd_references_search{a.search}.npz", xs=XS, refs=np.stack(sols))
    json.dump(out, open(ROOT / "experiments" / "results" / f"pde2d_fd_search{a.search}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

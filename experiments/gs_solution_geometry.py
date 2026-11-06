"""Experiments 1 and 2: geometry of the stationary Gray-Scott solution set around PINN-generated patterns.

EXP 1 (isolation): refine PINN patterns into exact discrete steady states of
        F_u = D1*Lap(u) - u v^2 + F(1-u),  F_v = D2*Lap(v) + u v^2 - (F+k) v   (periodic 64x64, pixel units, = training residual)
   with damped Gauss-Newton (least squares, because the Jacobian is singular at solutions with symmetry), then compute the
   smallest singular values of the Jacobian J at the refined solution. Number of (near-)zero singular values = dimension of
   the local solution family. Only the two translation modes -> isolated up to translation -> a continuous latent variable
   has no continuum of solutions to represent. Controls: a time-stepped Turing pattern and the uniform steady state.
EXP 2 (interpolation): between two trained latent codes of a fixed-code generator, evaluate the stationary residual along
   the straight line z(t) in latent space. A barrier = interpolated outputs are not solutions.

Usage (repo root, any env with torch+scipy): python experiments/gs_solution_geometry.py exp1|exp2 [--models nz1 nz3 nz8]
Inputs: experiments/results/models/exp12_nz*.pt (made by run_gs_exp12_train.sh). Outputs: results/gs_exp1.json, gs_exp2.json, figures.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gs_validation as G

N = 64
D1, D2, FR, KR = G.D1, G.D2, G.FR, G.KR
RES = G.OUT
FIG = G.ROOT / "literature" / "overleaf-source" / "figures"


# ------------------------------------------------------------------ model / fields
def load_model(tag):
    ck = torch.load(RES / "models" / f"{tag}.pt", map_location="cpu")
    nz = ck["args"]["nz"]
    m = G.gs_models.init_model("SIREN+POSENC", True, nz=nz, nx=2, w0_initial=3.0)
    m.load_state_dict(ck["state"]); m.eval()
    return m, ck["z_fixed"], nz


def fields(model, z):
    xs, *_ = G.gs_utils.get_domain_grid([0, 1, 0, 1], N, N, "cpu")
    xt, zt = G.gs_utils.tensor_product_xz(xs, z, "cpu")
    with torch.no_grad():
        y = model(xt, zt).reshape(len(z), N, N, 2).numpy().astype(np.float64)
    return y[..., 0], y[..., 1]


# ------------------------------------------------------------------ discrete operator
def lap_matrix():
    T = sp.diags([1, -2, 1], [-1, 0, 1], shape=(N, N), format="lil")
    T[0, N - 1] = 1; T[N - 1, 0] = 1
    T = T.tocsr(); I = sp.identity(N, format="csr")
    return (sp.kron(T, I) + sp.kron(I, T)).tocsr()


L = lap_matrix()
I_ = sp.identity(N * N, format="csr")


def Fvec(w):
    u, v = w[:N * N], w[N * N:]
    uvv = u * v * v
    return np.concatenate([D1 * (L @ u) - uvv + FR * (1 - u), D2 * (L @ v) + uvv - (FR + KR) * v])


def Jac(w):
    u, v = w[:N * N], w[N * N:]
    return sp.bmat([[D1 * L - sp.diags(v * v + FR), sp.diags(-2 * u * v)],
                    [sp.diags(v * v), D2 * L + sp.diags(2 * u * v - (FR + KR))]], format="csr")


def refine(w0, iters=40, damp=1e-6):
    """Damped Gauss-Newton with backtracking; returns (w, rms_F history, converged)."""
    w = w0.copy(); hist = [float(np.sqrt(np.mean(Fvec(w) ** 2)))]
    for _ in range(iters):
        F = Fvec(w); nF = np.linalg.norm(F)
        dx = spl.lsmr(Jac(w), -F, damp=damp, atol=1e-13, btol=1e-13, maxiter=3000)[0]
        t = 1.0
        while t > 1e-4 and np.linalg.norm(Fvec(w + t * dx)) >= nF:
            t *= 0.5
        if t <= 1e-4:
            break
        w = w + t * dx; hist.append(float(np.sqrt(np.mean(Fvec(w) ** 2))))
        if hist[-1] < 1e-13:
            break
    return w, hist, hist[-1] < 1e-10


def small_singvals(w, k=12):
    J = Jac(w); A = (J.T @ J).tocsc()
    ev = spl.eigsh(A, k=k, sigma=-1e-12, which="LM", return_eigenvectors=False)
    return np.sort(np.sqrt(np.clip(ev, 0, None)))


def count_zero(s, thr=1e-5):
    return int((s < thr).sum())


# ------------------------------------------------------------------ EXP 1
def exp1(tags, ncodes):
    out = {}; spectra = {}
    t0 = time.time()
    # controls
    rng = np.random.default_rng(0)
    u = np.ones((1, N, N)); v = np.zeros((1, N, N))
    for _ in range(5):
        a, b = rng.integers(0, N - 8, 2); u[0, a:a + 8, b:b + 8] = 0.5; v[0, a:a + 8, b:b + 8] = 0.25
    u += 0.01 * rng.random(u.shape); v += 0.01 * rng.random(v.shape)
    uT, vT = G.evolve(u, v, 20000)
    w, h, ok = refine(np.concatenate([uT[0].ravel(), vT[0].ravel()]))
    s = small_singvals(w)
    out["control_time_stepped"] = dict(rms_F_before=h[0], rms_F_after=h[-1], converged=ok, v_std=float(w[N * N:].std()),
                                       smallest_sv=s.tolist(), n_zero=count_zero(s))
    spectra["time-stepped Turing pattern"] = s
    wu, hu, oku = refine(np.concatenate([np.full(N * N, 0.8), np.full(N * N, 0.18)]))
    su = small_singvals(wu)
    out["control_uniform"] = dict(u=float(wu[:N * N].mean()), v=float(wu[N * N:].mean()), v_std=float(wu[N * N:].std()), rms_F_after=hu[-1],
                                  converged=oku, smallest_sv=su.tolist(), n_zero=count_zero(su))
    spectra["uniform state"] = su
    print("controls done", round(time.time() - t0), "s", flush=True)
    for tag in tags:
        model, zf, nz = load_model(tag)
        uu, vv = fields(model, zf[:ncodes])
        rows = []
        for i in range(len(uu)):
            w0 = np.concatenate([uu[i].ravel(), vv[i].ravel()])
            w, h, ok = refine(w0)
            s = small_singvals(w)
            du = np.linalg.norm(w[:N * N] - w0[:N * N]) / np.linalg.norm(w0[:N * N])
            dv = np.linalg.norm(w[N * N:] - w0[N * N:]) / np.linalg.norm(w0[N * N:])
            rows.append(dict(code=i, rms_F_pinn=h[0], rms_F_refined=h[-1], converged=ok, newton_iters=len(h) - 1,
                             rel_move_u=float(du), rel_move_v=float(dv), v_std_pinn=float(vv[i].std()), v_std_refined=float(w[N * N:].std()),
                             smallest_sv=s.tolist(), n_zero=count_zero(s)))
            print(tag, i, "conv", ok, "rmsF %.1e->%.1e" % (h[0], h[-1]), "vstd %.3f->%.3f" % (vv[i].std(), w[N * N:].std()),
                  "n_zero", count_zero(s), "s[:4]", np.round(s[:4], 7), flush=True)
            if i == 0:
                spectra[f"{tag} (refined PINN pattern)"] = s
        out[tag] = rows
    json.dump(out, open(RES / "gs_exp1.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for name, s in spectra.items():
        ax.semilogy(np.arange(1, len(s) + 1), np.maximum(s, 1e-16), "o-", ms=3, label=name)
    ax.set_xlabel("index of smallest singular values of J"); ax.set_ylabel("singular value"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "gs_spectrum.png", dpi=200)
    print("exp1 done", round(time.time() - t0), "s")


# ------------------------------------------------------------------ EXP 2
def exp2(tags, npts=41):
    out = {}
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(tags), figsize=(3.6 * len(tags), 3.2), sharey=True)
    axs = np.atleast_1d(axs)
    ts = np.linspace(0, 1, npts)
    for ax, tag in zip(axs, tags):
        model, zf, nz = load_model(tag)
        order = np.argsort(zf[:, 0].numpy()) if nz == 1 else np.arange(len(zf))  # nz=1: neighbours on the line
        pairs = [(order[i], order[i + 1]) for i in range(len(order) - 1)]
        rows = []
        for a, b in pairs:
            z = torch.stack([(1 - t) * zf[a] + t * zf[b] for t in ts])
            u, v = fields(model, z)
            r1, r2 = G.rhs(u, v)
            res = (r1 ** 2 + r2 ** 2).mean(axis=(1, 2))
            dpair = float(np.linalg.norm(v[0] - v[-1]) / np.linalg.norm(v[0]))
            rows.append(dict(pair=[int(a), int(b)], res_start=float(res[0]), res_end=float(res[-1]), res_max=float(res.max()),
                             barrier_ratio=float(res.max() / max(res[0], res[-1])), frac_below_1e4=float((res < 1e-4).mean()),
                             rel_dist_endpoints_v=dpair, v_std_min=float(v.std(axis=(1, 2)).min())))
            ax.semilogy(ts, res, lw=0.8, alpha=0.6)
        out[tag] = dict(pairs=rows,
                        median_endpoint_res=float(np.median([[r["res_start"], r["res_end"]] for r in rows])),
                        median_max_res=float(np.median([r["res_max"] for r in rows])),
                        median_barrier_ratio=float(np.median([r["barrier_ratio"] for r in rows])),
                        median_frac_below_1e4=float(np.median([r["frac_below_1e4"] for r in rows])),
                        median_rel_dist_endpoints=float(np.median([r["rel_dist_endpoints_v"] for r in rows])))
        ax.set_title(tag.replace("exp12_", "") + f"  (median barrier x{out[tag]['median_barrier_ratio']:.0f})", fontsize=8)
        ax.set_xlabel("t along z(t)=(1-t) z_a + t z_b")
        print(tag, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out[tag].items() if k != "pairs"}, flush=True)
    axs[0].set_ylabel("stationary residual")
    fig.tight_layout(); fig.savefig(FIG / "gs_interpolation.png", dpi=200)
    json.dump(out, open(RES / "gs_exp2.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["exp1", "exp2"])
    ap.add_argument("--models", nargs="+", default=["exp12_nz1", "exp12_nz3", "exp12_nz8"])
    ap.add_argument("--ncodes", type=int, default=3)
    a = ap.parse_args()
    exp1(a.models, a.ncodes) if a.cmd == "exp1" else exp2(a.models)

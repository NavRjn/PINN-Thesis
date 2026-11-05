"""Quantitative validation of the (stationary) Gray-Scott generator and a latent-dimension study.

Per generated pattern (latent z ~ N(0, sigma^2 I_nz)) we measure, on the 64x64 periodic grid:
  * steady-state residual  mean(res_u^2 + res_v^2)  (same discretisation as the training loss)
  * fixed-point drift: relative change of v after T explicit-Euler steps of the TIME-DEPENDENT
    Gray-Scott system (dt = 1, grid spacing 1, same D, F, k).  Small drift = (approximately)
    a steady state of the real PDE, not only a small-residual field.
  * diversity: mean nearest-neighbour RMS distance between v-fields of different z
  * dominant wavenumber (FFT) compared with time-stepped reference solutions from random starts.

Usage (from repo root):
  python experiments/gs_validation.py eval-run <outputs/gray_scott/RUN_ID> [--k 32]
  python experiments/gs_validation.py train --nz 1 3 8 --iters 3000 --seed 0
  python experiments/gs_validation.py reference
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from importlib import import_module
gs_models = import_module("gray_scott.models")
gs_problem = import_module("gray_scott.problem")
gs_utils = import_module("gray_scott.utils")

OUT = ROOT / "experiments" / "results"
DEV = "cpu"
DYN = []
N = 64
D1, D2, FR, KR = 0.1, 0.05, 0.028, 0.057


def lap(a):  # periodic 5-point Laplacian, grid spacing 1 (== training loss, D/N^2 * conv/(dx^2))
    return (np.roll(a, 1, -1) + np.roll(a, -1, -1) + np.roll(a, 1, -2) + np.roll(a, -1, -2) - 4 * a)


def rhs(u, v):
    uvv = u * v * v
    return D1 * lap(u) - uvv + FR * (1 - u), D2 * lap(v) + uvv - (FR + KR) * v


def generate(model, nz, sigma, k, seed):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(k, nz, generator=g) * sigma
    xs, *_ = gs_utils.get_domain_grid([0, 1, 0, 1], N, N, DEV)
    x_tp, z_tp = gs_utils.tensor_product_xz(xs, z.to(DEV), DEV)
    with torch.no_grad():
        y = model(x_tp, z_tp).reshape(k, N, N, 2).cpu().numpy().astype(np.float64)
    return y[..., 0], y[..., 1]


def dom_k(f):
    p = np.abs(np.fft.fft2(f - f.mean())) ** 2
    kx, ky = np.unravel_index(np.argmax(p), p.shape)
    kx = kx if kx <= N // 2 else kx - N
    ky = ky if ky <= N // 2 else ky - N
    return float(np.hypot(kx, ky))


def evolve(u, v, steps):
    u, v = u.copy(), v.copy()
    for _ in range(steps):
        du, dv = rhs(u, v)
        u += du; v += dv
    return u, v


def metrics(u, v, T=1000):
    r1, r2 = rhs(u, v)
    res = (r1 ** 2 + r2 ** 2).mean(axis=(1, 2))
    uT, vT = evolve(u, v, T)
    drift = np.linalg.norm((vT - v).reshape(len(v), -1), axis=1) / np.linalg.norm(v.reshape(len(v), -1), axis=1)
    flat = v.reshape(len(v), -1)
    d = np.sqrt(((flat[:, None] - flat[None]) ** 2).mean(-1)); np.fill_diagonal(d, np.inf)
    ks = [dom_k(f) for f in v]
    return dict(k=len(v), median_residual=float(np.median(res)), max_residual=float(res.max()),
                median_drift_T=float(np.median(drift)), frac_drift_lt_0p05=float((drift < 0.05).mean()),
                T=T, nn_distance_mean=float(d.min(1).mean()), v_mean=float(v.mean()), v_std_pixels=float(v.std(axis=(1, 2)).mean()),
                dom_k_mean=float(np.mean(ks)), dom_k_std=float(np.std(ks))), res, drift


def reference(k=16, steps=20000, seed=0):
    """Time-stepped reference patterns from random initial conditions (periodic, same parameters)."""
    rng = np.random.default_rng(seed)
    u = np.ones((k, N, N)); v = np.zeros((k, N, N))
    for i in range(k):
        for _ in range(5):
            a, b = rng.integers(0, N - 8, 2)
            u[i, a:a + 8, b:b + 8] = 0.5; v[i, a:a + 8, b:b + 8] = 0.25
    u += 0.01 * rng.random(u.shape); v += 0.01 * rng.random(v.shape)
    u, v = evolve(u, v, steps)
    s, *_ = metrics(u, v, T=1000)
    s["steps"] = steps
    return s, v


def load_run(run_dir):
    run_dir = Path(run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    m = gs_models.build_model_from_config(cfg["model"])
    ck = run_dir / "checkpoints" / "final.pt"
    m.load_state_dict(torch.load(ck, map_location=DEV)); m.to(DEV)
    m.eval()
    return m, cfg


def quick(model, nz, sigma, k=16):
    u, v = generate(model, nz, sigma, k, 5)
    r1, r2 = rhs(u, v)
    flat = v.reshape(len(v), -1)
    d = np.sqrt(((flat[:, None] - flat[None]) ** 2).mean(-1)); np.fill_diagonal(d, np.inf)
    return dict(residual=float((r1 ** 2 + r2 ** 2).mean()), v_std=float(v.std(axis=(1, 2)).mean()), diversity=float(d.min(1).mean()))


def train(nz, iters, seed, sigma, w_div, w0, bz=10, lr=1e-3, w_grad=1e-4, softclip=False, eval_every=0):
    cfg = yaml.safe_load(open(ROOT / "configs" / "gray_scott.yaml"))
    cfg["model"]["nz"] = nz
    cfg["training"].update(sigma=sigma, w_div=w_div, bz=bz, n=iters, seed=seed, w_grad=w_grad, use_softclip=softclip, lr=lr)
    torch.manual_seed(seed); np.random.seed(seed)
    prob = gs_problem.ProblemDefinition(cfg, torch.device(DEV))
    model = gs_models.init_model("SIREN+POSENC", True, nz=nz, nx=2, w0_initial=w0).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    prob.bind_model(model)
    t = time.time(); log = []
    for i in range(iters):
        batch = prob.grid_sampler()
        loss, m = prob.loss_fn(model, batch)
        opt.zero_grad(); loss.backward(); opt.step()
        if eval_every and (i % eval_every == 0 or i == iters - 1):
            q = quick(model, nz, sigma); q["it"] = i; q["obj"] = m["obj"]; q["grad"] = m["grad"]; DYN.append(q)
            print("   dyn", json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in q.items()}), flush=True)
        if i % 100 == 0 or i == iters - 1:
            log.append((i, m["obj"], m["div"])); print(nz, i, f"obj={m['obj']:.3e}", f"{time.time()-t:.0f}s", flush=True)
    model.eval()
    return model, log, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval-run", "train", "reference"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--nz", type=int, nargs="+", default=[1, 3, 8])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--w_div", type=float, default=5e-4)
    ap.add_argument("--w0", type=float, default=3.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w_grad", type=float, default=1e-4)
    ap.add_argument("--softclip", action="store_true")
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global DEV
    DEV = a.device
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "reference":
        s, v = reference()
        print(json.dumps(s)); json.dump(s, open(OUT / "gs_reference_timestepped.json", "w"), indent=1)
        np.savez_compressed(OUT / "gs_reference_v.npz", v=v.astype(np.float16))
    elif a.cmd == "eval-run":
        model, cfg = load_run(a.run)
        nz, sg = cfg["model"]["nz"], cfg["training"].get("sigma", 1.0)
        u, v = generate(model, nz, sg, a.k, 123)
        s, res, drift = metrics(u, v)
        s.update(run=Path(a.run).name, nz=nz, sigma=sg, iters=cfg["training"]["n"], w_div=cfg["training"].get("w_div", 0))
        print(json.dumps(s)); json.dump(s, open(OUT / f"gs_eval_{Path(a.run).name}.json", "w"), indent=1)
    else:
        for nz in a.nz:
            DYN.clear()
            model, log, secs = train(nz, a.iters, a.seed, a.sigma, a.w_div, a.w0, lr=a.lr, w_grad=a.w_grad, softclip=a.softclip, eval_every=a.eval_every)
            u, v = generate(model, nz, a.sigma, a.k, 123)
            s, res, drift = metrics(u, v)
            s.update(nz=nz, sigma=a.sigma, iters=a.iters, seed=a.seed, w_div=a.w_div, train_seconds=secs, final_obj=log[-1][1])
            tag = f"nz{nz}_it{a.iters}_seed{a.seed}" + a.tag
            s.update(lr=a.lr, w_grad=a.w_grad, softclip=a.softclip, dynamics=list(DYN))
            print(json.dumps(s))
            json.dump(s, open(OUT / f"gs_latentdim_{tag}.json", "w"), indent=1)
            np.savez_compressed(OUT / f"gs_latentdim_{tag}.npz", v=v[:16].astype(np.float16), res=res, drift=drift,
                                loss_log=np.array(log))


if __name__ == "__main__":
    main()

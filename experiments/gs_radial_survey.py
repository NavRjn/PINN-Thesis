"""Static radial survey: for trained Gray-Scott generators, how do pattern contrast and residual depend on the latent radius |z|?

No training. For each model: 12 random unit directions x radii R; contrast = std of v over pixels (reference pattern 0.10,
collapsed ~0.001), residual = mean(r_u^2 + r_v^2) of the stationary equations. 'alive' radius r* = largest r such that
contrast > ALIVE at all radii <= r (so r*=0 means already dead at the smallest radius tested).
Part A: all saved runs in outputs/gray_scott (final/best checkpoint).  Part B: checkpoint series (iteration dependence).
Usage (GPU env ok): python experiments/gs_radial_survey.py [--device cuda]
Writes results/gs_radial.json and figures/gs_radial.png, figures/gs_radial_iters.png.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, torch, yaml

sys.path.insert(0, str(Path(__file__).parent))
import gs_validation as G
from gs_survey import pick_ckpt

N = 64
RADII = np.array([0.0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 20])
ALIVE = 0.03
RUNS = G.ROOT / "outputs" / "gray_scott"
FIG = G.ROOT / "literature" / "overleaf-source" / "figures"


def load(run, ckpt=None):
    cfg = yaml.safe_load(open(run / "config.yaml"))
    m = G.gs_models.build_model_from_config(cfg["model"])
    ck = ckpt or pick_ckpt(run)
    m.load_state_dict(torch.load(ck, map_location=G.DEV)); m.to(G.DEV).eval()
    return m, cfg, ck


def profile(model, nz, ndir=12, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(ndir, nz)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    if nz == 1:
        d = np.array([[1.0], [-1.0]] * 6)
    xs, *_ = G.gs_utils.get_domain_grid([0, 1, 0, 1], N, N, G.DEV)
    con, res = [], []
    for r in RADII:
        z = torch.tensor(d * r, dtype=torch.float32, device=G.DEV)
        xt, zt = G.gs_utils.tensor_product_xz(xs, z, G.DEV)
        with torch.no_grad():
            y = model(xt, zt).reshape(len(z), N, N, 2).cpu().numpy().astype(np.float64)
        u, v = y[..., 0], y[..., 1]
        r1, r2 = G.rhs(u, v)
        con.append(float(v.std(axis=(1, 2)).mean())); res.append(float((r1 ** 2 + r2 ** 2).mean()))
    return np.array(con), np.array(res)


def alive_radius(con):
    r = 0.0
    for rr, c in zip(RADII, con):
        if c > ALIVE:
            r = rr
        else:
            break
    return float(r) if con[0] > ALIVE else -1.0  # -1: dead already at r=0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); a = ap.parse_args()
    G.DEV = a.device
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = {"radii": RADII.tolist(), "alive_threshold": ALIVE, "runs": [], "iters": {}}
    for run in sorted(RUNS.iterdir()):
        if not (run / "config.yaml").exists():
            continue
        cfg = yaml.safe_load(open(run / "config.yaml"))
        if "model" not in cfg or "training" not in cfg:
            continue
        m_, t_ = cfg["model"], cfg["training"]
        if (m_.get("nz") or 0) < 1 or (t_.get("n") or 0) < 1000 or pick_ckpt(run) is None:
            continue
        try:
            model, cfg, ck = load(run)
        except Exception as e:
            continue
        con, res = profile(model, m_["nz"])
        out["runs"].append(dict(run=run.name, nz=m_["nz"], sigma=t_.get("sigma"), w_div=float(t_.get("w_div", 0)), n=t_["n"], ckpt=ck.name,
                                typical_radius=float(t_.get("sigma", 1) * np.sqrt(m_["nz"])), contrast=con.tolist(), residual=res.tolist(),
                                alive_radius=alive_radius(con)))
    # Part B: iteration series
    for name in ["20261105_182803", "20260523_000627", "20260523_005358", "20260523_011703"]:
        run = RUNS / name
        if not (run / "checkpoints").exists():
            continue
        cfg = yaml.safe_load(open(run / "config.yaml"))
        its = [50, 250, 500, 1000, 2000, 4000, 8000, 12000, 19950]
        ser = {}
        for it in its:
            f = run / "checkpoints" / f"model_{it}.pt"
            if not f.exists():
                continue
            model, _, _ = load(run, f)
            con, res = profile(model, cfg["model"]["nz"])
            ser[it] = dict(contrast=con.tolist(), residual=res.tolist(), alive_radius=alive_radius(con))
        out["iters"][name] = dict(nz=cfg["model"]["nz"], sigma=cfg["training"].get("sigma"), w_div=float(cfg["training"].get("w_div", 0)), series=ser)
    json.dump(out, open(G.OUT / "gs_radial.json", "w"), indent=1)
    # ---- print table
    print("run               nz sigma  w_div  n      typR  r*   contrast at r=" + " ".join(f"{r:g}" for r in RADII))
    for r in out["runs"]:
        print(f"{r['run']:<18}{r['nz']:<3}{r['sigma']!s:<6}{r['w_div']!s:<7}{r['n']:<7}{r['typical_radius']:<6.1f}{r['alive_radius']:<5g}" +
              " ".join(f"{c:.2f}" for c in r["contrast"]))
    for name, d in out["iters"].items():
        print(f"\n[iteration series] {name} nz={d['nz']} sigma={d['sigma']} w_div={d['w_div']}")
        for it, s in d["series"].items():
            print(f"  it {int(it):>6}  r*={s['alive_radius']:<5g} contrast: " + " ".join(f"{c:.2f}" for c in s["contrast"]))
    # ---- figures
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    groups = [("no diversity term, nz=1", lambda r: r["w_div"] == 0 and r["nz"] == 1),
              ("no diversity term, nz>1", lambda r: r["w_div"] == 0 and r["nz"] > 1),
              ("diversity term, nz>1", lambda r: r["w_div"] > 0 and r["nz"] > 1)]
    for ax, (title, f) in zip(axs, groups):
        for r in out["runs"]:
            if f(r):
                ax.plot(RADII[1:], r["contrast"][1:], lw=0.9, alpha=0.7)
        ax.axhline(ALIVE, color="k", ls=":", lw=0.8); ax.set_xscale("log"); ax.set_title(title, fontsize=9); ax.set_xlabel("latent radius |z|")
    axs[0].set_ylabel("pattern contrast (std of v)")
    fig.tight_layout(); fig.savefig(FIG / "gs_radial.png", dpi=200); plt.close(fig)
    if out["iters"]:
        fig, axs = plt.subplots(1, len(out["iters"]), figsize=(3.4 * len(out["iters"]), 3.2), sharey=True)
        for ax, (name, d) in zip(np.atleast_1d(axs), out["iters"].items()):
            for it, s in d["series"].items():
                ax.plot(RADII[1:], s["contrast"][1:], label=f"{it}", lw=0.9)
            ax.set_xscale("log"); ax.set_title(f"{name}\nnz={d['nz']} sigma={d['sigma']} w_div={d['w_div']}", fontsize=7); ax.set_xlabel("|z|")
            ax.axhline(ALIVE, color="k", ls=":", lw=0.8)
        np.atleast_1d(axs)[0].set_ylabel("contrast"); np.atleast_1d(axs)[0].legend(fontsize=5, title="iteration", title_fontsize=6)
        fig.tight_layout(); fig.savefig(FIG / "gs_radial_iters.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()

"""Run the authors' Gray-Scott notebook VERBATIM and evaluate the result with our measures.

Source (pinned): ml-jku/GINNs-Geometry-informed-Neural-Networks @ 25a56faf,
notebooks/PINN/gray_scott/gray_scott_PINN_withoutAD.ipynb (+ models/NN.py, models/siren.py, unmodified).
The notebook's code cells are executed in order with exec(). Only these textual substitutions are made:
  * device 'cuda:4' -> --device (default 'cuda')
  * plt.show() is a no-op (Agg backend); figures are saved instead
  * optional, recorded in the output: torch.manual_seed(0) -> --seed, trange(2000) -> --iters
Evaluation (our code, gs_validation): v-fields at 10 notebook-style z and on a dense z grid in [-3, 3]:
residual, contrast, wavenumber, stay (shift-aligned corr. of v with v after 5000 Euler steps),
and the number of distinct patterns modulo translation along z.
Usage (GPU env, repo root): python experiments/ginn_exact/run_notebook.py [--seed 0] [--iters 2000] [--tag exact]
"""
import argparse, json, sys, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))            # so 'models.NN' / 'models.siren' resolve to the fetched files
sys.path.insert(1, str(HERE.parent))     # experiments/ (our evaluation code)
sys.path.insert(2, str(HERE / "shim"))   # import aliases toy_tasks.NN / siren -> models.NN / models.siren (PINN notebook)
NOTEBOOKS = {  # name: (file, number of leading code cells to run = everything up to and incl. the training cell, default iters)
    "noAD": ("gray_scott_PINN_withoutAD.ipynb", 7, 2000),
    "PINN": ("gray_scott_PINN.ipynb", 8, 1000),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nb", default="noAD", choices=list(NOTEBOOKS))
    ap.add_argument("--iters", type=int, default=None, help="default: the notebook's own value")
    ap.add_argument("--tag", default="exact")
    ap.add_argument("--lr", default="1e-2", help="notebook value 1e-2; anything else is a recorded deviation")
    a = ap.parse_args()
    nbfile, ncells, it0 = NOTEBOOKS[a.nb]
    a.iters = a.iters or it0
    out = HERE / "results" / (("" if a.nb == "noAD" else "PINN_") + f"{a.tag}_seed{a.seed}_it{a.iters}" + ("" if a.lr == "1e-2" else f"_lr{a.lr}"))
    out.mkdir(parents=True, exist_ok=True)

    nb = json.load(open(HERE / nbfile, encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    subs = [("device = 'cuda:4'", f"device = '{a.device}'"),
            ("torch.manual_seed(0)", f"torch.manual_seed({a.seed})"),
            (f"trange({it0})", f"trange({a.iters})"),
            ("Adam(model.parameters(), lr=1e-2)", f"Adam(model.parameters(), lr={a.lr})")]
    figs = []
    plt.show = lambda *x, **k: figs.append(plt.gcf()) or None
    ns = {"__name__": "nb"}
    done = set()
    for c in cells[:ncells]:  # imports, model defs, operators, helpers, diversity, TRAINING (stop before plotting cells)
        for old, new in subs:
            if old in c:
                c = c.replace(old, new); done.add(old)
        exec(compile(c, "notebook", "exec"), ns)
    missing = [o for o, _ in subs if o not in done and not (a.nb == "PINN" and o.startswith("device"))]  # PINN nb sets no device (CPU)
    assert not missing, f"substitution targets not found: {missing}"
    for i, f in enumerate(figs):
        f.savefig(out / f"notebook_fig{i}.png", dpi=80)
    plt.close("all")

    import torch
    import gs_validation as G
    from gs_gallery import shift_corr, shift_dist
    model, nz, get_domain_grid, tpx = ns["model"], ns["nz"], ns["get_domain_grid"], ns["tensor_product_xz"]
    losses = ns["loss_over_iters"]
    model.eval()

    def fields(z):
        x, X0, *_ = get_domain_grid((0, 1, 0, 1), 64, 64)
        x_tp, z_tp = tpx(x, z)
        with torch.no_grad():
            ys = model(x_tp, z_tp).reshape(len(z), len(x), 2).cpu().numpy().astype(np.float64)
        # notebook layout: X0, X1 = meshgrid -> reshape row-major (64,64); u = channel 0, v = channel 1
        return ys[..., 0].reshape(len(z), 64, 64), ys[..., 1].reshape(len(z), 64, 64)

    torch.manual_seed(123)
    z10 = ns["z"] if a.nb == "PINN" else torch.randn(10, nz)  # PINN notebook: its 10 fixed (trained) codes
    u, v = fields(z10)
    r1, r2 = G.rhs(u, v)
    res = (r1 ** 2 + r2 ** 2).mean(axis=(1, 2))
    uT, vT = G.evolve(u, v, 5000)
    stay = [shift_corr(v[i], vT[i]) for i in range(len(v))]

    zs = torch.linspace(-3, 3, 121).reshape(-1, 1).repeat(1, nz) if nz == 1 else None
    dense = {}
    if zs is not None:
        ud, vd = fields(zs)
        rd1, rd2 = G.rhs(ud, vd)
        resd = (rd1 ** 2 + rd2 ** 2).mean(axis=(1, 2))
        # cluster patterns along z modulo translation (greedy, fixed threshold)
        thr = 0.025  # RMS distance after alignment; time-stepped patterns have contrast ~0.10
        reps, lab = [], []
        for f in vd:
            d = [shift_dist(f, r) for r in reps]
            if d and min(d) < thr:
                lab.append(int(np.argmin(d)))
            else:
                reps.append(f); lab.append(len(reps) - 1)
        step = [float(np.sqrt(((vd[i + 1] - vd[i]) ** 2).mean())) for i in range(len(vd) - 1)]
        dense = dict(z=zs[:, 0].tolist(), residual=resd.tolist(), label=lab, n_patterns=len(reps), step_rms=step,
                     contrast=vd.std(axis=(1, 2)).tolist())
        fig, ax = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
        ax[0].semilogy(dense["z"], resd); ax[0].set_ylabel("residual")
        ax[1].plot(dense["z"], lab, ".-"); ax[1].set_ylabel("pattern id")
        ax[2].plot(dense["z"][1:], step); ax[2].set_ylabel("RMS change per z step"); ax[2].set_xlabel("z")
        fig.suptitle(f"{a.tag} seed {a.seed}, {a.iters} its: {len(reps)} distinct patterns (mod translation) on z in [-3,3]")
        fig.tight_layout(); fig.savefig(out / "z_sweep.png", dpi=90); plt.close(fig)
        sel = np.linspace(0, len(vd) - 1, 12).astype(int)
        fig, ax = plt.subplots(1, 12, figsize=(16, 1.8))
        for j, i in enumerate(sel):
            ax[j].imshow(ud[i], origin="lower"); ax[j].set_title(f"z={dense['z'][i]:.1f}", fontsize=7); ax[j].axis("off")
        fig.tight_layout(); fig.savefig(out / "z_sweep_u.png", dpi=90); plt.close(fig)

    fig, ax = plt.subplots(2, 10, figsize=(16, 3.4))
    for i in range(10):
        ax[0, i].imshow(u[i], origin="lower"); ax[1, i].imshow(uT[i], origin="lower")
        ax[0, i].set_title(f"stay {stay[i]:.2f}", fontsize=7); ax[0, i].axis("off"); ax[1, i].axis("off")
    fig.suptitle("u (as plotted in the notebook): generated (top), after 5000 time steps (bottom)")
    fig.tight_layout(); fig.savefig(out / "samples_u.png", dpi=90); plt.close(fig)

    obj = np.array(list(losses["obj"].values()))
    summary = dict(source=f"ml-jku/GINNs @ 25a56faf {nbfile} (verbatim code cells 0-{ncells - 1})", lr=a.lr,
                   substitutions=[s for s in subs if s[0] != "device = 'cuda:4'" or True], seed=a.seed, iters=a.iters, nz=nz,
                   final_obj=float(obj[-1]), obj_min=float(obj.min()), obj_tail_mean=float(obj[-100:].mean()),
                   residual_median=float(np.median(res)), contrast=float(v.std(axis=(1, 2)).mean()),
                   relaxed_contrast=float(vT.std(axis=(1, 2)).mean()),
                   dom_k=float(np.mean([G.dom_k(f) for f in v])), stay_median=float(np.nanmedian(stay)),
                   div_raw=float(np.mean([min(np.sqrt(((v[i] - v[j]) ** 2).mean()) for j in range(10) if j != i) for i in range(10)])),
                   div_aligned=float(np.mean([min(shift_dist(v[i], v[j]) for j in range(10) if j != i) for i in range(10)])),
                   n_patterns_dense=dense.get("n_patterns"))
    json.dump(dict(summary=summary, dense=dense), open(out / "summary.json", "w"), indent=1)
    torch.save(model.state_dict(), out / "model.pt")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Overnight 2026-12-12: the authors' paper-linked notebook (gray_scott_PINN_withoutAD.ipynb, verbatim cells) with the
paper schedule (lr 1e-3, 20,000 its) as baseline P, plus ONE recorded textual change per experiment:
  --nz K           : 'nz = 1' in the training cell -> K                          (G2: latent dimension)
  --w0 W           : 'w0_initial = 4.0' -> W                                     (optional: w0 = 3, the paper's value)
  --zsample SPEC   : 'z = torch.randn(bz, nz)' in the loop -> our sampler        (E1/E2/E3: collocation topology in z)
                     SPEC 'normal' (unchanged) or 'uniform:A:B:G' = draw round(bz*(B-A)/4) values from U[A,B] and keep |z|>=G
                     (so every trained interval gets the same density, 2.5 samples per unit z per iteration, as E2 = U[-2,2])
  --load PATH      : skip training (iters 0) and evaluate a saved state_dict (re-evaluation of P)
Evaluation (our code):
  C0 check  : residual of the notebook's own formula (its laplacian_conv, D1, D2, Fr, Kr) vs ours (gs_validation.rhs) on the same fields
  radial    : residual and contrast at radius r in [0, 5] (nz=1: z=+-r; nz>1: 16 fixed random directions), medians over directions;
              pre-registered boundary r_b = smallest r with median residual > 1e-4 or median contrast < 0.05
  collapse  : median contrast at r <= 1 below 0.02
  dense     : nz=1 only, z in [-5, 5] (201 points): residual, contrast, RMS change per step; v-fields saved (float16)
  eff. dim. : nz>1, 32 codes z ~ N(0, I) with |z| < 1.5: singular values of dv/dz (finite differences), participation ratio,
              and the share of dv/dz explained by translations (projection onto span{dv/dx, dv/dy})
Usage (GPU env, repo root): python experiments/ginn_exact/run_night.py --tag G2_nz3 --nz 3
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
NB = "gray_scott_PINN_withoutAD.ipynb"
RB_RES, RB_CON, COLLAPSE = 1e-4, 0.05, 0.02


def sampler(spec, bz, nz, torch):
    if spec == "normal":
        return torch.randn(bz, nz)
    _, A, B, Gp = spec.split(":"); A, B, Gp = float(A), float(B), float(Gp)
    n = int(round(bz * (B - A) / 4))
    while True:
        z = torch.rand(n, nz) * (B - A) + A
        z = z[(z.abs() >= Gp).all(1)] if Gp > 0 else z
        if len(z):
            return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--nz", type=int, default=1)
    ap.add_argument("--w0", default="4.0")
    ap.add_argument("--zsample", default="normal")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--lr", default="1e-3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load", default=None)
    ap.add_argument("--lr_drop", action="store_true", help="uncomment the notebook's own line: new Adam(lr=1e-3) at i==1000")
    ap.add_argument("--dense", default="-5:5:201", help="A:B:N for the dense z sweep (nz=1)")
    ap.add_argument("--f32", action="store_true", help="save dense fields as float32 instead of float16")
    a = ap.parse_args()
    out = HERE / "results" / "night" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cells = ["".join(c["source"]) for c in json.load(open(HERE / NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    subs = [("device = 'cuda:4'", f"device = '{a.device}'"),
            ("torch.manual_seed(0)", f"torch.manual_seed({a.seed})"),
            ("trange(2000)", f"trange({0 if a.load else a.iters})"),
            ("Adam(model.parameters(), lr=1e-2)", f"Adam(model.parameters(), lr={a.lr})"),
            ("w0_initial = 4.0", f"w0_initial = {a.w0}"),
            ("nz = 1\nmodel = init(", f"nz = {a.nz}\nmodel = init("),
            ("    z = torch.randn(bz, nz)", "    z = _sample_z(bz, nz)")]
    if a.lr_drop:
        subs.append(("    # if i==1000: opt = torch.optim.Adam", "    if i==1000: opt = torch.optim.Adam"))
    figs = []
    plt.show = lambda *x, **k: figs.append(plt.gcf()) or None
    import torch
    ns = {"__name__": "nb", "_sample_z": lambda bz, nz: sampler(a.zsample, bz, nz, torch)}
    done = set()
    for c in cells[:7]:
        for old, new in subs:
            if old in c:
                c = c.replace(old, new); done.add(old)
        exec(compile(c, "notebook", "exec"), ns)
    assert len(done) == len(subs), f"substitution targets not found: {[o for o, _ in subs if o not in done]}"
    for i, f in enumerate(figs):
        f.savefig(out / f"notebook_fig{i}.png", dpi=80)
    plt.close("all")
    model, nz = ns["model"], ns["nz"]
    if a.load:
        model.load_state_dict(torch.load(a.load, map_location=a.device))
    model.eval()
    t_train = time.time() - t0

    import gs_validation as G
    from gs_gallery import shift_corr
    gdg, tpx = ns["get_domain_grid"], ns["tensor_product_xz"]
    x, _, _, dx0, dx1 = gdg((0, 1, 0, 1), 64, 64)

    def fields(z):
        us, vs = [], []
        for k in range(0, len(z), 64):
            x_tp, z_tp = tpx(x, z[k:k + 64])
            with torch.no_grad():
                ys = model(x_tp, z_tp).reshape(len(z[k:k + 64]), len(x), 2).cpu().numpy().astype(np.float64)
            us.append(ys[..., 0].reshape(-1, 64, 64)); vs.append(ys[..., 1].reshape(-1, 64, 64))
        return np.concatenate(us), np.concatenate(vs)

    def res_ours(u, v):
        r1, r2 = G.rhs(u, v)
        return (r1 ** 2 + r2 ** 2).mean(axis=(1, 2))

    # ---- C0: notebook's own residual formula vs ours, same fields
    g = torch.Generator(device=a.device).manual_seed(123)
    z10 = torch.randn(10, nz, generator=g)
    u, v = fields(z10)
    U, V = torch.tensor(u, dtype=torch.float32), torch.tensor(v, dtype=torch.float32)
    Ul, Vl = ns["laplacian_conv"](U, dx0, dx1), ns["laplacian_conv"](V, dx0, dx1)
    r1 = -U * V * V + ns["Fr"] * (1 - U) + ns["D1"] * Ul
    r2 = U * V * V - (ns["Fr"] + ns["Kr"]) * V + ns["D2"] * Vl
    res_nb = (r1 ** 2 + r2 ** 2).mean(dim=(1, 2)).cpu().numpy()
    res10 = res_ours(u, v)
    c0_ratio = float(np.median(res_nb / res10))

    # ---- samples + relaxation
    uT, vT = G.evolve(u, v, 5000)
    stay = [shift_corr(v[i], vT[i]) for i in range(10)]

    # ---- radial profile
    radii = np.round(np.arange(0, 5.01, 0.25), 2)
    if nz == 1:
        dirs = torch.tensor([[1.0], [-1.0]])
    else:
        d = torch.randn(16, nz, generator=torch.Generator(device=a.device).manual_seed(7)); dirs = d / d.norm(dim=1, keepdim=True)
    Z = torch.cat([r * dirs for r in radii])
    uR, vR = fields(Z)
    resR, conR = res_ours(uR, vR).reshape(len(radii), -1), vR.std(axis=(1, 2)).reshape(len(radii), -1)
    med_res, med_con = np.median(resR, 1), np.median(conR, 1)
    bad = np.where((med_res > RB_RES) | (med_con < RB_CON))[0]
    r_b = float(radii[bad[0]]) if len(bad) else float("inf")
    collapsed = bool(np.median(conR[radii <= 1]) < COLLAPSE)

    # ---- dense z sweep (nz=1)
    dense = {}
    if nz == 1:
        dA, dB, dN = a.dense.split(":")
        zs = torch.linspace(float(dA), float(dB), int(dN)).reshape(-1, 1)
        ud, vd = fields(zs)
        resd = res_ours(ud, vd)
        dense = dict(z=zs[:, 0].tolist(), residual=resd.tolist(), contrast=vd.std(axis=(1, 2)).tolist(),
                     step_rms=[float(np.sqrt(((vd[i + 1] - vd[i]) ** 2).mean())) for i in range(len(vd) - 1)])
        np.savez_compressed(out / "dense_fields.npz", z=zs[:, 0].cpu().numpy(), v=vd.astype(np.float32 if a.f32 else np.float16), u=ud.astype(np.float32 if a.f32 else np.float16))

    # ---- effective latent dimension and translation share (nz>1)
    eff = {}
    if nz > 1:
        zz = torch.randn(64, nz, generator=torch.Generator(device=a.device).manual_seed(11)); zz = zz[zz.norm(dim=1) < 1.5][:32]
        eps, svs, trans = 1e-2, [], []
        _, v0 = fields(zz)
        for i in range(len(zz)):
            Zp = zz[i].repeat(nz, 1) + eps * torch.eye(nz)
            _, vp = fields(Zp)
            J = ((vp - v0[i]) / eps).reshape(nz, -1).T  # [4096, nz]
            s = np.linalg.svd(J, compute_uv=False); svs.append(s)
            gx = (np.roll(v0[i], -1, 0) - np.roll(v0[i], 1, 0)) / 2; gy = (np.roll(v0[i], -1, 1) - np.roll(v0[i], 1, 1)) / 2
            Tm = np.stack([gx.ravel(), gy.ravel()], 1); Q, _ = np.linalg.qr(Tm)
            trans.append(float(np.linalg.norm(Q @ (Q.T @ J)) ** 2 / max(np.linalg.norm(J) ** 2, 1e-30)))
        S = np.array(svs); pr = (S ** 2).sum(1) ** 2 / np.maximum((S ** 4).sum(1), 1e-30)
        eff = dict(sv_mean_normalized=(S / S[:, :1]).mean(0).tolist(), participation_ratio=float(np.median(pr)),
                   translation_share=float(np.median(trans)), n_codes=len(zz))

    # ---- figures
    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax[0].semilogy(radii, med_res, "o-"); ax[0].axhline(RB_RES, ls="--", c="k"); ax[0].set_ylabel("median residual")
    ax[1].plot(radii, med_con, "o-"); ax[1].axhline(RB_CON, ls="--", c="k"); ax[1].set_ylabel("median contrast"); ax[1].set_xlabel("latent radius r")
    fig.suptitle(f"{a.tag}: nz={nz}, r_b={r_b}, collapsed={collapsed}"); fig.tight_layout(); fig.savefig(out / "radial.png", dpi=90); plt.close(fig)
    if dense:
        fig, ax = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
        ax[0].semilogy(dense["z"], dense["residual"]); ax[0].set_ylabel("residual")
        ax[1].plot(dense["z"], dense["contrast"]); ax[1].set_ylabel("contrast")
        ax[2].plot(dense["z"][1:], dense["step_rms"]); ax[2].set_ylabel("RMS change / step"); ax[2].set_xlabel("z")
        if a.zsample != "normal":
            _, A, B, Gp = a.zsample.split(":")
            for k in range(3):
                for lo, hi in ([(float(A), -float(Gp)), (float(Gp), float(B))] if float(Gp) > 0 else [(float(A), float(B))]):
                    ax[k].axvspan(lo, hi, color="g", alpha=.1)
        fig.suptitle(f"{a.tag}: dense z sweep (green: trained z)"); fig.tight_layout(); fig.savefig(out / "z_sweep.png", dpi=90); plt.close(fig)
        sel = np.linspace(0, len(ud) - 1, 11).astype(int)
        fig, ax = plt.subplots(1, 11, figsize=(16, 1.8))
        for j, i in enumerate(sel):
            ax[j].imshow(ud[i], origin="lower"); ax[j].set_title(f"z={dense['z'][i]:.1f}", fontsize=7); ax[j].axis("off")
        fig.tight_layout(); fig.savefig(out / "z_sweep_u.png", dpi=90); plt.close(fig)
    fig, ax = plt.subplots(2, 10, figsize=(16, 3.4))
    for i in range(10):
        ax[0, i].imshow(u[i], origin="lower"); ax[1, i].imshow(uT[i], origin="lower")
        ax[0, i].set_title(f"stay {stay[i]:.2f}", fontsize=7); ax[0, i].axis("off"); ax[1, i].axis("off")
    fig.suptitle(f"{a.tag}: u at 10 z ~ N(0, I): generated (top), after 5000 time steps (bottom)")
    fig.tight_layout(); fig.savefig(out / "samples_u.png", dpi=90); plt.close(fig)

    obj = np.array(list(ns["loss_over_iters"]["obj"].values())) if ns["loss_over_iters"]["obj"] else np.array([np.nan])
    summary = dict(tag=a.tag, source=f"ml-jku/GINNs @ 25a56faf {NB} (verbatim code cells 0-6)", substitutions=subs,
                   loaded=a.load, lr_drop=a.lr_drop, nz=nz, w0=a.w0, zsample=a.zsample, iters=0 if a.load else a.iters, lr=a.lr, seed=a.seed,
                   minutes=round(t_train / 60, 1), final_obj=float(obj[-1]), obj_tail_mean=float(np.nanmean(obj[-100:])),
                   c0_residual_ratio_notebook_over_ours=c0_ratio,
                   residual_median=float(np.median(res10)), contrast=float(v.std(axis=(1, 2)).mean()),
                   dom_k=float(np.mean([G.dom_k(f) for f in v])), stay_median=float(np.nanmedian(stay)),
                   relaxed_contrast=float(vT.std(axis=(1, 2)).mean()),
                   r_b=r_b, collapsed=collapsed, radii=radii.tolist(), radial_median_residual=med_res.tolist(),
                   radial_median_contrast=med_con.tolist(), **{f"eff_{k}": w for k, w in eff.items()})
    json.dump(dict(summary=summary, dense=dense, loss_obj=obj.tolist()), open(out / "summary.json", "w"), indent=1)
    if not a.load:
        torch.save(model.state_dict(), out / "model.pt")
    print(json.dumps({k: summary[k] for k in ("tag", "minutes", "c0_residual_ratio_notebook_over_ours", "residual_median", "contrast",
                                              "dom_k", "r_b", "collapsed") if k in summary}))


if __name__ == "__main__":
    main()

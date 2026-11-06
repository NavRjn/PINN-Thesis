"""Replica of the training cell of the authors' notebook (ml-jku/GINNs..., notebooks/PINN/gray_scott/gray_scott_PINN.ipynb, cell 7),
using this repo's model and utils (our own code, nothing from the authors' repo is executed).
Notebook defaults: nz=1, bz=10, torch.manual_seed(0); z = randn(bz, nz) drawn ONCE (fixed latent codes), Adam lr 1e-2, 1000 its,
grad_norms /= 64, w_grad=1e-4 hard clip, no diversity term, moved FD grid each iteration.
Options: --resample (draw new z every iteration, as this repo's grid_sampler does), --lr, --iters, --nz, --sigma.
Usage (GPU env): python experiments/gs_notebook_replica.py --tag nb [--resample] --iters 6000 --eval_every 500
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import gs_validation as G

N = 64


def run(a):
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    model = G.gs_models.init_model("SIREN+POSENC", True, nz=a.nz, nx=2, w0_initial=3.0).to(dev)
    z_fixed = (torch.randn(a.bz, a.nz) * a.sigma).to(dev)
    x, _, _, dx0, dx1 = G.gs_utils.get_domain_grid([0, 1, 0, 1], N, N, dev)
    D1, D2, Fr, Kr = 0.1 / N ** 2, 0.05 / N ** 2, 0.028, 0.057
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    zfresh = (torch.randn(32, a.nz, generator=torch.Generator().manual_seed(123)) * a.sigma).to(dev)

    def gen(z):
        xt, zt = G.gs_utils.tensor_product_xz(x, z, dev)
        with torch.no_grad():
            y = model(xt, zt).reshape(len(z), N, N, 2).cpu().numpy().astype(np.float64)
        return y[..., 0], y[..., 1]

    def stats(z):
        u, v = gen(z)
        r1, r2 = G.rhs(u, v)
        f = v.reshape(len(v), -1)
        d = np.sqrt(((f[:, None] - f[None]) ** 2).mean(-1)); np.fill_diagonal(d, np.inf)
        return dict(residual=float((r1 ** 2 + r2 ** 2).mean()), v_std=float(v.std(axis=(1, 2)).mean()), diversity=float(d.min(1).mean()))

    dyn = []
    for i in range(a.iters):
        z = (torch.randn(a.bz, a.nz) * a.sigma).to(dev) if a.resample else z_fixed
        opt.zero_grad()
        xs = x + torch.rand(1, 1, device=dev) * (1 / N)
        xt, zt = G.gs_utils.tensor_product_xz(xs, z, dev)
        ys = model(xt, zt).reshape(len(z), len(x), 2)
        Y0, Y1 = ys[..., 0].reshape(len(z), N, N), ys[..., 1].reshape(len(z), N, N)
        y0l = G.gs_utils.laplacian_conv(Y0, dx0, dx1, dev).reshape(len(z), -1)
        y1l = G.gs_utils.laplacian_conv(Y1, dx0, dx1, dev).reshape(len(z), -1)
        g0 = G.gs_utils.gradient_conv(Y0, dx0, dx1, dev); g1 = G.gs_utils.gradient_conv(Y1, dx0, dx1, dev)
        gn = ((g0[0].square() + g0[1].square()).mean() + (g1[0].square() + g1[1].square()).mean()) / a.gnorm
        y0, y1 = ys[..., 0], ys[..., 1]
        y011 = y0 * y1 * y1
        res1 = -y011 + Fr * (1 - y0) + D1 * y0l
        res2 = y011 - (Fr + Kr) * y1 + D2 * y1l
        obj = (res1.square() + res2.square()).mean()
        loss = obj + a.w_grad * (-torch.clip(gn, max=1))
        loss.backward(); opt.step()
        if i % a.eval_every == 0 or i == a.iters - 1:
            row = dict(it=i, obj=obj.item(), grad=gn.item(), train_z=stats(z_fixed), fresh_z=stats(zfresh))
            dyn.append(row)
            print(json.dumps(row), flush=True)
    if a.save_model:
        (G.OUT / "models").mkdir(exist_ok=True)
        torch.save(dict(state=model.state_dict(), z_fixed=z_fixed.cpu(), args=vars(a)), G.OUT / "models" / f"{a.tag}.pt")
    out = G.OUT / f"gs_replica_{a.tag}.json"
    json.dump(dict(args=vars(a), dynamics=dyn), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nz", type=int, default=1); ap.add_argument("--bz", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=1.0); ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--iters", type=int, default=1000); ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--w_grad", type=float, default=1e-4); ap.add_argument("--gnorm", type=float, default=64.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--resample", action="store_true")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--tag", default="nb"); ap.add_argument("--save_model", action="store_true")
    run(ap.parse_args())

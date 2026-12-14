"""Run Zou et al.'s released 2D training script VERBATIM (github.com/ZongrenZou/PINNs_multiple_solutions, 2d_pde/,
main_2d_case6_high.py + models.py + utils.py + data/data_case1.mat, copied unmodified into this folder), then evaluate.

Only textual substitution: 'n = 500' -> --n (default 100; 500 networks with 3400 points do not fit a 6 GB GPU).
Everything else is the script as released: nominal std 5 with PyTorch's default truncation at +-2, soft boundary penalty on
400 boundary points, 3000 fixed collocation points, Adam 1e-3 with x0.1 at 20,000, 30,000 iterations, their seeds.
The script runs in a fresh run directory (it writes ./checkpoints, ./outputs/sgd_x relative to the working directory).
Usage (GPU env, repo root): python experiments/zou_exact/run_zou.py [--n 100] [--tag zou_n100]
"""
import argparse, os, shutil, sys, time, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")

HERE = Path(__file__).parent.resolve()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="zou_n100")
    ap.add_argument("--variant", default="verbatim", choices=["verbatim", "hardbc", "hardbc16", "resample", "hardbc_off16"],
                    help="ablation toward our setup: hardbc = u = x(1-x)y(1-y)NN, no boundary term; hardbc16 = same x16 "
                         "(max factor 1, tests init amplitude vs BC treatment); resample = 3000 fresh uniform points per iteration; "
                         "hardbc_off16 = x(1-x)y(1-y)(NN + 15 NN_0) with NN_0 a frozen copy of the initial net: initial field x16, "
                         "training dynamics identical to hardbc")
    ap.add_argument("--iters", type=int, default=30000, help="30000 = released value; other values only for smoke tests")
    ap.add_argument("--precompute", action="store_true",
                    help="hardbc_off16 only: replace the frozen net by its value and 1st/2nd x,y derivatives at the fixed "
                         "collocation points (2nd-order Taylor in x - x.detach()); same loss and gradients, no second net in the "
                         "graph (the plain version overflowed 6 GB GPU memory and ran ~65x slower)")
    a = ap.parse_args()
    run = HERE / "runs" / a.tag
    for d in ("checkpoints", "outputs/sgd_x", "data"):
        (run / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "data" / "data_case1.mat", run / "data" / "data_case1.mat")
    src = (HERE / "main_2d_case6_high.py").read_text(encoding="utf-8")
    assert src.count("n = 500") == 1
    src = src.replace("n = 500", f"n = {a.n}")
    if a.iters != 30000:
        assert src.count("niter = 30000") == 1
        src = src.replace("niter = 30000", f"niter = {a.iters}")
    if a.variant != "verbatim":
        old_u = "    def loss_function():\n        u = model.forward(x_f_train, y_f_train)"
        assert src.count(old_u) == 1
        if a.variant.startswith("hardbc"):
            S = "16 * " if a.variant == "hardbc16" else ""
            NN = "(model.forward(x_f_train, y_f_train) + 15 * _M0.forward(x_f_train, y_f_train))" if a.variant == "hardbc_off16" else "model.forward(x_f_train, y_f_train)"
            src = src.replace(old_u, f"    def loss_function():\n        u = {S}x_f_train * (1 - x_f_train) * y_f_train * (1 - y_f_train) * {NN}")
            if a.variant == "hardbc_off16":
                old_s = 'torch.save(model, "./checkpoints/model_0_case6_high")'
                assert src.count(old_s) == 1
                src = src.replace(old_s, old_s + "\nimport copy\n_M0 = copy.deepcopy(model)\nfor _p in _M0.parameters():\n    _p.requires_grad_(False)")
                if a.precompute:
                    pre = ("\n_g = lambda o, v: torch.autograd.grad(o, v, grad_outputs=torch.ones_like(o), create_graph=True)[0]"
                           "\n_C0 = 15 * _M0.forward(x_f_train, y_f_train)"
                           "\n_CX = _g(_C0, x_f_train); _CXX = _g(_CX, x_f_train); _CY = _g(_C0, y_f_train); _CYY = _g(_CY, y_f_train)"
                           "\n_C0, _CX, _CXX, _CY, _CYY = [t.detach() for t in (_C0, _CX, _CXX, _CY, _CYY)]"
                           "\ndel _M0; torch.cuda.empty_cache()")
                    assert src.count(old_s + "\nimport copy") == 1
                    src = src.replace("    _p.requires_grad_(False)", "    _p.requires_grad_(False)" + pre, 1)
                    NN = ("(model.forward(x_f_train, y_f_train) + _C0 + _CX * (x_f_train - x_f_train.detach()) "
                          "+ 0.5 * _CXX * (x_f_train - x_f_train.detach()) ** 2 + _CY * (y_f_train - y_f_train.detach()) "
                          "+ 0.5 * _CYY * (y_f_train - y_f_train.detach()) ** 2)")
                    old_nn = "* (model.forward(x_f_train, y_f_train) + 15 * _M0.forward(x_f_train, y_f_train))"
                    assert src.count(old_nn) == 1 and src.count("    _p.requires_grad_(False)") == 1
                    src = src.replace(old_nn, f"* {NN}")
            old_l = "loss_f = torch.mean(res ** 2) + torch.mean(u_b ** 2)"
            assert src.count(old_l) == 1
            src = src.replace(old_l, "loss_f = torch.mean(res ** 2)")
        else:
            src = src.replace(old_u, "    def loss_function():\n        global x_f_train, y_f_train\n"
                              "        _p = torch.rand(3000, 2, device=device)\n"
                              "        x_f_train = _p[None, :, :1].repeat(n, 1, 1).requires_grad_(True)\n"
                              "        y_f_train = _p[None, :, 1:].repeat(n, 1, 1).requires_grad_(True)\n"
                              "        u = model.forward(x_f_train, y_f_train)")
    sys.path.insert(0, str(HERE))
    os.chdir(run)
    t0 = time.time()
    exec(compile(src, "main_2d_case6_high.py", "exec"), {"__name__": "__main__"})
    json.dump(dict(variant=a.variant, iters=a.iters, n=a.n, minutes=round((time.time() - t0) / 60, 1), substitution=["n = 500", f"n = {a.n}"]),
              open(run / "run_info.json", "w"))
    print("done", run, round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()

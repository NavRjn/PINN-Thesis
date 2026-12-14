"""Evaluate Zou's verbatim 2D run (run_zou.py) against our references, before and after Newton polishing (Z1 + Z2).
For every network: u on our 48x48 interior grid; relative L2 error to each reference (raw); boundary magnitude (soft BC);
then damped Newton from the network output -> converged solution matched to a reference (or reported as new).
References: experiments/results/pde2d_fd_references.npz (10), plus the extended search set if present.
Usage (GPU env, repo root): python experiments/zou_exact/eval_zou.py [--tag zou_n100]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
import pde2d_newton as PN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="zou_n100")
    a = ap.parse_args()
    run = HERE / "runs" / a.tag
    res = PN.ROOT / "experiments" / "results"
    refs = list(np.load(res / "pde2d_fd_references.npz")["refs"])
    ext = res / "pde2d_fd_references_search2000.npz"
    n_old = len(refs)
    if ext.exists():
        refs += [r for r in np.load(ext)["refs"] if PN.match(r, refs)[0] is None]
    model = torch.load(run / "checkpoints" / "model_1_case6_high", map_location="cpu")
    info = json.load(open(run / "run_info.json")) if (run / "run_info.json").exists() else {}
    variant = info.get("variant", "verbatim")
    scale = {"hardbc": 1.0, "hardbc16": 16.0}.get(variant)
    if scale is not None:  # evaluate the network through the same ansatz used in training
        fwd0 = model.forward
        model.forward = lambda x, y: scale * (x * (1 - x) * y * (1 - y))[None] * fwd0(x, y)
    if variant == "hardbc_off16":  # x(1-x)y(1-y)(NN + 15 NN_0), NN_0 = saved initial net
        m0 = torch.load(run / "checkpoints" / "model_0_case6_high", map_location="cpu")
        fwd0 = model.forward
        model.forward = lambda x, y: (x * (1 - x) * y * (1 - y))[None] * (fwd0(x, y) + 15 * m0.forward(x, y))
    x = torch.tensor(PN.X.reshape(-1, 1), dtype=torch.float32); y = torch.tensor(PN.Y.reshape(-1, 1), dtype=torch.float32)
    with torch.no_grad():
        U = model.forward(x, y).numpy()[:, :, 0].reshape(-1, PN.M, PN.M)
        tb = torch.linspace(0, 1, 101).reshape(-1, 1)
        zb = torch.zeros_like(tb)
        bvals = np.concatenate([model.forward(*p).numpy()[:, :, 0] for p in ((tb, zb), (tb, zb + 1), (zb, tb), (zb + 1, tb))], 1)
    raw = np.array([[np.linalg.norm(u - r) / np.linalg.norm(r) for r in refs] for u in U])
    near, near_err = raw.argmin(1), raw.min(1)
    found_raw = [int(((near == i) & (near_err < 0.05)).sum()) for i in range(len(refs))]
    polished, new_solutions = [], []
    for u in U:
        up, r, ok = PN.newton(u.ravel())
        if not ok:
            polished.append(-1); continue
        i, d = PN.match(up.reshape(PN.M, PN.M), refs)
        if i is None:
            j, _ = PN.match(up.reshape(PN.M, PN.M), new_solutions) if new_solutions else (None, 1)
            if j is None:
                new_solutions.append(up.reshape(PN.M, PN.M)); j = len(new_solutions) - 1
            polished.append(100 + j)
        else:
            polished.append(i)
    pol = np.array(polished)
    out = dict(tag=a.tag, variant=variant, n_nets=len(U), n_refs=len(refs), n_refs_original=n_old,
               found_raw_lt5pct=found_raw, unconverged_raw=int((near_err >= 0.05).sum()),
               median_nearest_err=float(np.median(near_err)), boundary_max_abs_median=float(np.median(np.abs(bvals).max(1))),
               found_after_newton=[int((pol == i).sum()) for i in range(len(refs))],
               newton_failed=int((pol == -1).sum()), new_solutions_after_newton=len(new_solutions),
               members_to_new=int((pol >= 100).sum()))
    np.savez_compressed(run / "eval_fields.npz", U=U.astype(np.float32), raw_err=raw, polished=pol)
    json.dump(out, open(run / "eval.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

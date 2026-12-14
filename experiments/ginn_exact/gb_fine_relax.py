"""GB (night 2026-12-13): relax E2 fields on a fine z grid and map z -> end state (mod translation).
Input : results/night/GB_E2_fine/dense_fields.npz (float32, z in [-0.5, 0.5], 201 points; from run_night.py --load ... --dense -0.5:0.5:201 --f32)
Noise control: 20 evenly spaced fields get Gaussian noise with RMS equal to the median RMS step between neighbouring z,
relaxed the same way; if noisy copies leave their original end state, plateaus in z are not interpretable as basins.
Prediction (written before running): label(z) piecewise constant, plateaus 0.01-0.1 wide in z.
Output: results/night/GB_E2_fine/gb_relax.json, gb_relaxed.npz, gb_labels.png
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent.parent))
import gs_validation as G
from gs_gallery import shift_dist, shift_corr

D = Path(__file__).parent / "results" / "night" / "GB_E2_fine"
STEPS, THR = int(sys.argv[1]) if len(sys.argv) > 1 else 20000, 0.025   # same as A2 (argv only for smoke tests)
d = np.load(D / "dense_fields.npz"); z = d["z"]
u0, v0 = d["u"].astype(np.float64), d["v"].astype(np.float64)
step_rms = np.sqrt(((v0[1:] - v0[:-1]) ** 2).mean(axis=(1, 2)))
sig = float(np.median(step_rms))
rng = np.random.default_rng(0)
ctrl = np.linspace(0, len(z) - 1, 20).astype(int)
un = u0[ctrl] + sig * rng.standard_normal(u0[ctrl].shape)
vn = v0[ctrl] + sig * rng.standard_normal(v0[ctrl].shape)
uT, vT = G.evolve(np.concatenate([u0, un]), np.concatenate([v0, vn]), STEPS)
r1, r2 = G.rhs(uT, vT); resT = (r1 ** 2 + r2 ** 2).mean(axis=(1, 2))
vM, vN = vT[:len(z)], vT[len(z):]
reps, lab = [], []
for f in vM:
    dd = [shift_dist(f, q) for q in reps]
    if dd and min(dd) < THR: lab.append(int(np.argmin(dd)))
    else: reps.append(f); lab.append(len(reps) - 1)
lab = np.array(lab)
same_noise = [bool(shift_dist(vN[j], vM[i]) < THR) for j, i in enumerate(ctrl)]
# plateaus = maximal runs of equal consecutive labels
runs, s0 = [], 0
for i in range(1, len(lab) + 1):
    if i == len(lab) or lab[i] != lab[s0]:
        runs.append(dict(label=int(lab[s0]), z0=float(z[s0]), z1=float(z[i - 1]), n=i - s0)); s0 = i
dz = float(z[1] - z[0])
widths = np.array([r["n"] * dz for r in runs])
out = dict(z=z.tolist(), label=lab.tolist(), n_end_states=len(reps), n_runs=len(runs), runs=runs,
           plateau_width_median=float(np.median(widths)), plateau_width_max=float(widths.max()),
           relaxed_residual_median=float(np.median(resT[:len(z)])), relaxed_contrast_min=float(vM.std(axis=(1, 2)).min()),
           generated_step_rms_median=sig, noise_control_same_state=same_noise,
           noise_control_frac_same=float(np.mean(same_noise)),
           corr_generated_vs_relaxed=[float(shift_corr(v0[i], vM[i])) for i in range(0, len(z), 10)])
json.dump(out, open(D / "gb_relax.json", "w"), indent=1)
np.savez_compressed(D / "gb_relaxed.npz", z=z, v=vM.astype(np.float32), v_noise=vN.astype(np.float32), ctrl=ctrl)
fig, ax = plt.subplots(2, 1, figsize=(7, 4), sharex=True)
ax[0].step(z, lab, where="mid"); ax[0].set_ylabel("end-state label")
ax[0].scatter(z[ctrl], lab[ctrl], c=["g" if s else "r" for s in same_noise], s=15, zorder=3)
ax[1].semilogy(z[1:], step_rms); ax[1].set_ylabel("RMS change of v / z step"); ax[1].set_xlabel("z")
fig.suptitle(f"E2: {len(reps)} end states, {len(runs)} plateaus; noise control same state {np.mean(same_noise):.0%} (green)")
fig.tight_layout(); fig.savefig(D / "gb_labels.png", dpi=110)
print({k: out[k] for k in ("n_end_states", "n_runs", "plateau_width_median", "plateau_width_max",
                           "relaxed_residual_median", "noise_control_frac_same")})

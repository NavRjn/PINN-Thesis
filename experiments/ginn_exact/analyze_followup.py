"""A1: residual vs distance to trained z (gap vs outside). A2: relax E2 fields along z, cluster end states mod translation."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
import gs_validation as G
from gs_gallery import shift_dist, shift_corr
N = Path(__file__).parent / "results" / "night"
out = {}
for tag, tr in (("E1_gap1", [(-2, -1), (1, 2)]), ("E3_gap3", [(-4, -3), (3, 4)])):
    s = json.load(open(N / tag / "summary.json"))["dense"]; z, r = np.array(s["z"]), np.array(s["residual"])
    dist = np.min([np.where((z >= a) & (z <= b), 0, np.minimum(abs(z - a), abs(z - b))) for a, b in tr], 0)
    gap = (z > tr[0][1]) & (z < tr[1][0])
    rows = {}
    for dd in (0.1, 0.25, 0.5, 1.0):
        k_in = gap & (abs(dist - dd) < 0.03); k_out = ~gap & (dist > 0) & (abs(dist - dd) < 0.03)
        rows[dd] = (float(np.median(r[k_in])) if k_in.any() else None, float(np.median(r[k_out])) if k_out.any() else None)
    out[f"A1_{tag}"] = rows
    print("A1", tag, {k: (f"{a:.1e}" if a else None, f"{b:.1e}" if b else None) for k, (a, b) in rows.items()}, flush=True)
d = np.load(N / "E2_full_m2_2" / "dense_fields.npz"); z = d["z"]
sel = np.where((z >= -2 - 1e-9) & (z <= 2 + 1e-9))[0][::2]
u0, v0 = d["u"][sel].astype(np.float64), d["v"][sel].astype(np.float64)
uT, vT = G.evolve(u0, v0, 20000)
r1, r2 = G.rhs(uT, vT); resT = (r1 ** 2 + r2 ** 2).mean(axis=(1, 2))
reps, lab = [], []
for f in vT:
    dd = [shift_dist(f, q) for q in reps]
    if dd and min(dd) < 0.025: lab.append(int(np.argmin(dd)))
    else: reps.append(f); lab.append(len(reps) - 1)
nbr = [shift_corr(vT[i], vT[i + 1]) for i in range(len(vT) - 1)]
out["A2"] = dict(z=z[sel].tolist(), label=lab, n_end_states=len(reps), relaxed_residual_median=float(np.median(resT)),
                 relaxed_contrast_min=float(vT.std(axis=(1, 2)).min()), neighbour_corr=nbr)
print("A2 labels", lab, "\n n_end", len(reps), "residual after", f"{np.median(resT):.1e}", "contrast min", f"{vT.std(axis=(1,2)).min():.3f}")
print(" neighbour corr of end states:", " ".join(f"{c:.2f}" for c in nbr))
json.dump(out, open(N / "followup_analysis.json", "w"), indent=1)
np.savez_compressed(N / "A2_relaxed.npz", z=z[sel], v=vT.astype(np.float16))

"""Writes experiments/overnight/REPORT.md from the overnight results, next to the predictions registered BEFORE the run."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "experiments" / "overnight"
NIGHT = ROOT / "experiments" / "ginn_exact" / "results" / "night"
ZOU = ROOT / "experiments" / "zou_exact" / "runs"
RES = ROOT / "experiments" / "results"

PRED = {
    "G2": "nz=2 works with smaller valid radius; nz=3 borderline; nz=8 collapses globally (65%). If alive models give r_b^2 linear "
          "in nz -> exposure law explains the validity boundary; a collapse is a separate (global, optimization) phenomenon.",
    "E": "E1 (gap of width 2) is filled: gap residual <= 10x interval residual, no barrier; E1 and E2 patterns in [1,2] nearly identical "
         "(aligned corr > 0.8) (60%). E3 (gap of width 6, ~6 correlation lengths) shows a barrier.",
    "Z": "The verbatim Zou script (100 nets) mostly finds refs 1 and 5 again (65%); Newton polishing does not change converged nets.",
    "C0": "Our residual equals the notebook's (ratio 1); 2000-start search: 40% chance of extra (non-ten) solutions.",
    "W0": "w0 = 3 works with coarser patterns (dominant wavenumber ~4 instead of 5.8).",
}


def load(tag):
    f = NIGHT / tag / "summary.json"
    return json.load(open(f)) if f.exists() else None


def fmt(x, p=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{p}g}"
    return str(x)


def main():
    L = ["# Overnight report 2026-12-12", ""]
    st = OUT / "status.json"
    if st.exists():
        s = json.load(open(st))
        L += ["## Steps", "", "| step | exit | minutes |", "|---|---|---|"]
        L += [f"| {r['step']} | {r['exit']} | {r['minutes']} |" for r in s["steps"]]
        L += [""]
    # ---- C0
    L += ["## C0 reproduction checks", "", f"Prediction: {PRED['C0']}", ""]
    for tag in ("P_reeval", "G2_nz2", "G2_nz3", "G2_nz8", "E1_gap1", "E2_full_m2_2", "E3_gap3", "W0_3"):
        d = load(tag)
        if d:
            L.append(f"- {tag}: notebook/ours residual ratio = {d['summary']['c0_residual_ratio_notebook_over_ours']:.6f}")
    f = RES / "pde2d_fd_search2000.json"
    if f.exists():
        L += ["", "2D search (2000 starts, modes up to 5x5): `" + json.dumps(json.load(open(f))) + "`"]
    # ---- G2
    L += ["", "## G2 latent dimension (working configuration P, seed 0)", "", f"Prediction: {PRED['G2']}", "",
          "| run | nz | collapsed | r_b | residual (10 z) | contrast | wavenumber | stay | eff. dim (PR) | translation share | minutes |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    pts = []
    for tag in ("P_reeval", "G2_nz2", "G2_nz3", "G2_nz8"):
        d = load(tag)
        if not d:
            L.append(f"| {tag} | missing |"); continue
        s = d["summary"]
        L.append(f"| {tag} | {s['nz']} | {s['collapsed']} | {s['r_b']} | {fmt(s['residual_median'])} | {fmt(s['contrast'])} | "
                 f"{fmt(s['dom_k'])} | {fmt(s['stay_median'])} | {fmt(s.get('eff_participation_ratio'))} | "
                 f"{fmt(s.get('eff_translation_share'))} | {s['minutes']} |")
        if not s["collapsed"] and np.isfinite(s["r_b"]) and s["r_b"] > 0:
            pts.append((s["nz"], s["r_b"]))
    if len(pts) >= 3:
        nzs, rb = np.array(pts).T
        A = np.vstack([np.ones_like(nzs), nzs]).T
        coef, resid, *_ = np.linalg.lstsq(A, rb ** 2, rcond=None)
        pred = A @ coef
        r2 = 1 - ((rb ** 2 - pred) ** 2).sum() / max(((rb ** 2 - (rb ** 2).mean()) ** 2).sum(), 1e-12)
        L += ["", f"Fit r_b^2 = {coef[0]:.2f} + {coef[1]:.2f} nz over {len(pts)} alive runs, R^2 = {r2:.3f} "
                  f"(exposure law predicts a negative slope; zero crossing nz* = {(-coef[0] / coef[1]) if coef[1] < 0 else float('inf'):.1f})"]
    else:
        L += ["", f"r_b^2(nz) fit not possible: only {len(pts)} alive runs with a finite boundary."]
    L += ["", "Figures: " + ", ".join(f"`ginn_exact/results/night/{t}/radial.png`" for t in ("P_reeval", "G2_nz2", "G2_nz3", "G2_nz8"))]
    # ---- E
    L += ["", "## E1/E2/E3 collocation topology in z (nz = 1)", "", f"Prediction: {PRED['E']}", ""]
    dens = {}
    for tag in ("E2_full_m2_2", "E1_gap1", "E3_gap3", "P_reeval"):
        f = NIGHT / tag / "dense_fields.npz"
        if f.exists():
            dens[tag] = np.load(f)
    from gs_gallery import shift_corr
    rows = []
    for tag, train, gap in (("E2_full_m2_2", [(-2, 2)], None), ("E1_gap1", [(-2, -1), (1, 2)], (-1, 1)), ("E3_gap3", [(-4, -3), (3, 4)], (-3, 3))):
        d = load(tag)
        if not d or not d["dense"]:
            rows.append(f"- {tag}: missing"); continue
        z, r = np.array(d["dense"]["z"]), np.array(d["dense"]["residual"])
        con = np.array(d["dense"]["contrast"])
        intr = np.zeros_like(z, bool)
        for lo, hi in train:
            intr |= (z >= lo) & (z <= hi)
        line = (f"- {tag}: collapsed={d['summary']['collapsed']}, median residual in trained z = {np.median(r[intr]):.2e}, "
                f"contrast {np.median(con[intr]):.3f}")
        if gap:
            g = (z > gap[0] + 1e-9) & (z < gap[1] - 1e-9)
            line += (f"; in the gap: median {np.median(r[g]):.2e}, max {r[g].max():.2e} -> barrier ratio max(gap)/median(trained) = "
                     f"{r[g].max() / np.median(r[intr]):.1f}, gap contrast min {con[g].min():.3f}")
        rows.append(line)
    if "E1_gap1" in dens and "E2_full_m2_2" in dens:
        z = dens["E1_gap1"]["z"]; sel = (z >= 1) & (z <= 2) | (z >= -2) & (z <= -1)
        v1, v2 = dens["E1_gap1"]["v"].astype(np.float64), dens["E2_full_m2_2"]["v"].astype(np.float64)
        c = [shift_corr(v1[i], v2[i]) for i in np.where(sel)[0]]
        rows.append(f"- E1 vs E2 at the same z in the trained intervals: median aligned correlation = {np.nanmedian(c):.3f} "
                    f"(prediction > 0.8)")
    L += rows + ["", "Figures: " + ", ".join(f"`ginn_exact/results/night/{t}/z_sweep.png`" for t in ("E2_full_m2_2", "E1_gap1", "E3_gap3"))]
    # ---- Z
    L += ["", "## Z1/Z2 Zou's released 2D script, verbatim (100 networks)", "", f"Prediction: {PRED['Z']}", ""]
    for tag in ("zou_n100_it1000", "zou_n100"):
        f = ZOU / tag / "eval.json"
        L.append(f"- {tag}: " + (("`" + json.dumps(json.load(open(f))) + "`") if f.exists() else "missing"))
    # ---- W0
    L += ["", "## W0: w0 = 3 (paper value) instead of 4 (notebook)", "", f"Prediction: {PRED['W0']}", ""]
    d = load("W0_3")
    if d:
        s = d["summary"]
        L.append(f"- collapsed={s['collapsed']}, r_b={s['r_b']}, residual {fmt(s['residual_median'])}, contrast {fmt(s['contrast'])}, "
                 f"wavenumber {fmt(s['dom_k'])} (P: 5.78)")
    else:
        L.append("- missing")
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

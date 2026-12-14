"""Collect night 2026-12-13 results against the predictions written before running -> experiments/night1213/RESULTS.md (+ results.json)."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NIGHT = ROOT / "experiments" / "ginn_exact" / "results" / "night"
ZR = ROOT / "experiments" / "zou_exact" / "runs"
L, R = [], {}
L.append("# Night 2026-12-13 results (auto-generated; predictions were fixed before running, see PANEL_NIGHT.md)\n")

L.append("## GA: notebook A, lr 1e-2, with its own commented-out Adam restart (lr 1e-3) at i=1000, 2000 its")
L.append("Prediction: seeds whose loss spike comes after 1000 keep patterns (contrast > 0.05); spike before 1000 -> flat (< 0.02); ~8/10 survive.\n")
L.append("| seed | spike before 1000 (loss > 100x running min after it 100) | first spike it | contrast | residual | collapsed |")
L.append("|---|---|---|---|---|---|")
ga = []
for s in range(10):
    p = NIGHT / f"GA_lrdrop_s{s}" / "summary.json"
    if not p.exists():
        L.append(f"| {s} | missing | | | | |"); continue
    j = json.load(open(p)); S, lo = j["summary"], np.array(j.get("loss_obj", [np.nan]))
    runmin = np.minimum.accumulate(lo)
    sp = np.where((np.arange(len(lo)) > 100) & (lo > 100 * runmin))[0]
    first = int(sp[0]) if len(sp) else None
    rec = dict(seed=s, first_spike=first, spike_before_1000=bool(first is not None and first < 1000),
               contrast=S["contrast"], residual=S["residual_median"], collapsed=S["collapsed"], r_b=S["r_b"])
    ga.append(rec)
    L.append(f"| {s} | {rec['spike_before_1000']} | {first} | {S['contrast']:.3f} | {S['residual_median']:.1e} | {S['collapsed']} |")
R["GA"] = ga
if ga:
    L.append(f"\nSurvived (contrast > 0.05): {sum(r['contrast'] > 0.05 for r in ga)}/{len(ga)}; flat (< 0.02): {sum(r['contrast'] < 0.02 for r in ga)}/{len(ga)}\n")

L.append("## Z: Zou ablation (100 nets each). Main number: members outside refs 1 and 5 (verbatim 26/100)")
L.append("Predictions: hardbc <= 3; hardbc16 >= 10; resample >= 15; > 20 unconverged = inconclusive.\n")
L.append("| variant | found per ref (raw, <5%) | refs found | outside 1&5 | unconverged | after Newton |")
L.append("|---|---|---|---|---|---|")
z = {}
for v in ("verbatim", "hardbc", "hardbc16", "resample"):
    p = ZR / ("zou_n100" if v == "verbatim" else f"zou_n100_{v}") / "eval.json"
    if not p.exists():
        L.append(f"| {v} | missing | | | | |"); continue
    e = json.load(open(p)); f = e["found_raw_lt5pct"]
    out = e["n_nets"] - f[0] - f[4] - e["unconverged_raw"]
    z[v] = dict(found=f, refs_found=sum(x > 0 for x in f), outside_1_5=out, unconverged=e["unconverged_raw"],
                after_newton=e.get("found_after_newton"))
    L.append(f"| {v} | {f} | {z[v]['refs_found']} | {out} | {e['unconverged_raw']} | {e.get('found_after_newton')} |")
R["Z"] = z

L.append("\n## GB: E2 fine-z relaxation (201 z in [-0.5, 0.5], 20k Euler steps)")
L.append("Prediction: piecewise-constant end state, plateaus 0.01-0.1 wide; noise control should keep its end state.\n")
p = NIGHT / "GB_E2_fine" / "gb_relax.json"
if p.exists():
    g = json.load(open(p)); R["GB"] = {k: g[k] for k in ("n_end_states", "n_runs", "plateau_width_median", "plateau_width_max",
                                                         "relaxed_residual_median", "noise_control_frac_same", "generated_step_rms_median")}
    for k, w in R["GB"].items():
        L.append(f"- {k}: {w}")
    L.append("- figure: experiments/ginn_exact/results/night/GB_E2_fine/gb_labels.png")
else:
    L.append("- missing (see logs/GB_fine_relax.log)")

out = ROOT / "experiments" / "night1213"
(out / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
json.dump(R, open(out / "results.json", "w"), indent=1)
print("\n".join(L))

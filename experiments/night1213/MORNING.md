# Morning report, night 2026-12-13 (written 05:50; resample added 07:42; queue finished 07:03, all steps exit 0)

## Status: 🟢 All three experiments are complete. The 2D contradiction is explained.

- 🟢 **Zou ablation: the cause of our 2D failure is the shrunken initial field, not the hard boundary condition.**
  - hard BC alone: 100/100 networks in ref 1 (90) or ref 5 (10). That is exactly our own old result (refs 1 and 5 only).
  - hard BC with the initial amplitude restored (×16): 40/100 outside refs 1 and 5, 8 refs found. Zou's released script gives 26/100 and 9 refs.
  - Both predictions held (≤3 and ≥10). The CPU Newton proxy predicted the hard-BC split almost exactly (91/9 vs 90/10).
- 🟢 **Notebook learning rate: with its own commented-out line (an Adam restart at lr 1e-3 at iteration 1000), the notebook works in 10/10 seeds.**
  - The prediction was about 8/10, and it was wrong in the good direction. The 3 seeds that spiked before iteration 1000 (seeds 0, 1, 3) also kept patterns.
  - So a spike at lr 1e-2 is not fatal by itself; collapse needs continued training at 1e-2 after it.
- 🟡 **Fine z scan: the prediction held only at its low edge, and the noise control limits what it means.**
  - 57 end states for 201 z values. The median plateau is 0.01 (at the z grid's resolution); the longest is 0.12.
  - Perturbing a field by one z step's size changes its end state in 4 of 20 controls.
  - The end states are no more similar to the generated fields than unrelated patterns are.
  - Conclusion: the generated field determines its steady state only weakly. The sharpened report sentence is below.
- 🟢 **Zou resample variant (fresh collocation points every iteration): changes little.** 21/100 networks end outside refs 1 and 5, 7 refs found, 6 unconverged (unchanged script: 26/100, 9 refs). Prediction (≥15) held. Point sampling is not the cause; of the three changes, only the shrunken initial field reproduces our failure.

## Predicted vs actual

| Exp | Prediction (fixed before running) | Actual | Verdict |
|---|---|---|---|
| Z hardbc | ≤3 members outside refs 1&5 | 0 (90 ref 1 / 10 ref 5, 0 unconverged) | 🟢 held |
| Z hardbc16 | ≥10 outside | 40 (refs 1,2,4,5,6,7,8,10; 0 unconverged) | 🟢 held, larger than verbatim (26) |
| Z resample | ≥15 outside | 21 (refs 1,2,4,5,6,7,8; 6 unconverged) | 🟢 held, ≈ verbatim |
| GA | spike before 1000 → flat; ~8/10 survive | 10/10 survive (contrast 0.06–0.13, residual 0.8–2.9e-5, r_b 2.25–3.75) | 🔴 mechanism prediction wrong, 🟢 outcome better |
| GB | plateaus 0.01–0.1 wide | median 0.01, max 0.12; 57 states; noise control 16/20 same | 🟡 partly; fine structure ≈ sensitivity |

## What it means (theory)

- 🟢 **2D: the basin picture fits.**
  - Gradient descent from a field near u = 0 falls into the basins of the small, fully symmetric solutions (refs 1 and 5).
  - The ×1/16 factor of the hard BC puts every initial field there.
  - Restoring the amplitude spreads the starting points over more basins.
  - This explains our earlier "only refs 1 and 5" at 500 nets × 30k iterations, a result that more networks or longer training could never fix.
  - Lesson for the report: with an exact boundary ansatz, initialization has to be judged on the output field, not on the weight std.
  - 🟢 Resampling the points leaves the spread about the same (21 vs 26 outside), so fixed vs resampled points is not the cause.
  - 🟡 Not isolated: the learning-rate decay (all ablation variants kept Zou's ×0.1 decay at 20k; our own setup used a constant rate), and our net/init differences beyond the ansatz.
  - 🟡 The ×16 also scales the gradients, so the test separates "ansatz" from "amplitude", not amplitude from gradient scale.
- 🟢 **GA:**
  - The notebook's authors left the fix in the notebook. With it enabled, the notebook's own setup (lr 1e-2, 2000 iterations) works.
  - This is author-friendly and should go to the PhD student before submission.
  - 🟡 We did not record contrast during training, so for seeds 0, 1 and 3 we can't tell whether the field was already flat at iteration 1000 and regrew, or never flattened.
  - Side check: the new runs locate the earlier unlabelled spikes of seeds 0 and 1 at 691 and 761 (old plot reading about 690 and 760). The training is identical up to iteration 1000, so this confirms the old plot's panels are seeds in row order. Seed 3's 433 is a smaller spike (100× criterion) that did not end the run.
- 🟡 **GB:**
  - The generated family is smooth in z, but where it settles under time stepping changes almost at every step: plateaus are mostly 1–2 grid points wide.
  - At the same perturbation size, random noise flips the end state 20% of the time, so boundaries at the scale of a single step are partly sensitivity, not basins.
  - Shift-aligned correlation between a generated field and its own end state is 0.13–0.18, below the unrelated-field level (about 0.3). Part of that is that the morphology changes (the end states are labyrinths).
  - Figure (`gb_labels.png`): the generated field changes smoothly with z (RMS change per step 2.7–3.0e-4, no jumps), but the end-state label is a staircase. Some end states come back at a different z: the longest plateau's state, at z ≈ −0.16…−0.05, recurs at z ≈ 0.07 and 0.13. That is 65 plateaus for 57 states. The red control points (perturbation changed the end state) sit at plateau edges.
  - Supports the report's sentence that "the 37 states come from relaxation, not from the generator". It weakens any reading of z as a coordinate over basins.

## Replacement text for main-2.tex (not applied)

**1. l.110, replace from "What may matter is ..." to the end of the paragraph (including the bold PENDING):**

> What matters is the amplitude of the initial \emph{output field}. The exact boundary ansatz multiplies the network by $x(1-x)y(1-y)\le1/16$, which shrinks the initial field about 30-fold (median RMS over 100 initializations $6.19\to0.20$), so all members start close to $u=0$. We changed the released script one factor at a time (100 networks each, otherwise unchanged). With the exact ansatz, all 100 networks end in reference 1 (90) or reference 5 (10), as in our own runs; with the same ansatz multiplied by 16, which restores the initial amplitude, 40 networks end outside references 1 and 5 and eight references are found (released script: 26 and nine). The boundary treatment itself is therefore not the cause; the shrunken initial field is. The factor 16 also scales the gradients, so the test separates the ansatz from the amplitude, not the amplitude from the gradient scale. A crude CPU proxy, Newton's method from the initial fields, predicted the split under the ansatz (91/9) but not the released script's distribution (mostly reference 1, where training ends mostly in reference 5). Redrawing the 3000 collocation points every iteration changes little: 21 networks end outside references 1 and 5 and seven references are found (six networks did not converge).

Also update: abstract/conclusion (now "the gap came from the shrunken initial field of the exact boundary ansatz"; they were written to read either way, so check once).

**2. l.146, replace the last sentence ("The notebook contains a commented-out line ... agree with that remark."):**

> The notebook contains a commented-out line that restarts the optimizer with learning rate $10^{-3}$ after 1000 iterations, with the remark that this sometimes gives much better convergence. With that line enabled (otherwise verbatim, 2000 iterations, seeds 0--9), all 10 seeds keep patterns (contrast $0.06$--$0.13$, residual $0.8$--$2.9\times10^{-5}$), including the three seeds whose residual had spiked before iteration 1000. A spike at learning rate $10^{-2}$ is therefore not fatal by itself; the collapse needs further training at $10^{-2}$ after it.

(Then l.150 "the paper's schedule (or the notebook's own commented-out learning-rate drop) is needed" is now backed by 10/10 seeds; it can stay as is.)

**3. l.224, replace the last two sentences ("This is one model ... before time stepping)."):**

> A finer scan of the same model (201 codes in $[-0.5,0.5]$, $\Delta z=0.005$, single precision) gives 57 different end states; the end state stays the same over intervals of median width $0.01$ (longest $0.12$), and a random perturbation of the size of one $z$ step changes the end state in 4 of 20 control fields. The end states are no more similar to the generated fields than fields of unrelated networks (shift-aligned correlation $0.13$--$0.18$). Where a generated field settles is thus determined only weakly by the field itself. This is one model, one seed and one protocol, and an explicit scheme can drift slowly along nearly flat directions.

## Files
- Results table: `experiments/night1213/RESULTS.md`, `results.json`; logs in `experiments/night1213/logs/`.
- GA: `experiments/ginn_exact/results/night/GA_lrdrop_s*/` (summary.json now has the loss history).
- Z: `experiments/zou_exact/runs/zou_n100_{hardbc,hardbc16,resample}/eval.json`.
- GB: `experiments/ginn_exact/results/night/GB_E2_fine/` (gb_relax.json, gb_labels.png).

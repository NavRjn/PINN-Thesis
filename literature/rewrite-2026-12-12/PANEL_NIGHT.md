# Panel review of NIGHT_PLAN.md (2026-12-13)
Voices: E = evidence coordinator, C = critical reviewer, S = supervisor. Nothing was run except a 200-step timing of `G.evolve`.

## Facts (voice E)
- 🔴 (a) Collapse onsets of the lr-1e-2 notebook-A runs are **not recorded as numbers**. `summary.json` has no loss history; `run_seeds.sh` keeps only summary lines. The only record is `ginn_exact/results/seeds_loss_grid.png`, whose 10 panels have **no seed labels**. Read off in row-major order, the spikes are at ~690, 760, 1140, 1840, 1390, 1420, 1210, 1500, 1360 and 1810. That gives **2/10 before 1000** (panels 1-2, probably seeds 0 and 1) and 8/10 after. EVIDENCE D5 says the same range, 690-1850.
- 🟡 Consequence: GA with seed 0 alone answers the wrong question. Seed 0 is already collapsed at ~690, so it only tests recovery, not rescue.
- 🟢 (b) A 20k-iteration notebook-A GPU run takes 10.6-11.7 min of training (tqdm in `overnight/logs/*.log`) and 11.5-11.7 min with evaluation (`overnight/status.json`). A 2000-iteration run is about 2 min with evaluation (estimate).
- 🟢 (b) The A2 relaxation (`G.evolve`, numpy, CPU) measured 3.4 s per 200 steps for 41 fields, so 41 fields x 20k steps is about **6 min**. 201 fields would take ~30 min, or up to ~60 min if the CPU is shared with Z. A2's own time was not logged.
- 🔴 The plan misstates A2. A2 relaxed **E2** (U[-2,2] generator) at z in **[-2,2] with spacing 0.1** (`analyze_followup.py`), not model P on [-3,3] at spacing 0.15.
- 🟡 (c) GA needs a code change of about 3 lines in `run_night.py`:
  - add one substitution `"    # if i==1000: opt"` -> `"    if i==1000: opt"`. The notebook line **re-creates Adam** (fresh moments) at lr 1e-3, so it is more than an lr change.
  - add one line that dumps `ns["loss_over_iters"]` into the summary, so that onsets get recorded this time.
- 🔴 (c) GB needs about 15 lines, and two of them are traps:
  - 1. `dense_fields.npz` stores **float16**. The field change per dz=0.005 step is ~5e-4 (step_rms ~5e-3 per 0.05), which is the same size as the float16 resolution (2-5e-4). Fields must be generated in float32 from the model, either by adding a `--zrange` to the hard-coded `linspace(-5,5,201)` plus `--load`, or by writing a tiny script.
  - 2. `analyze_followup.py` overwrites `followup_analysis.json` and `A2_relaxed.npz`. GB needs a copy with a new output name.
- 🟢 Z is ready. `run_zou.py --variant` exists, and the smoke runs (10 nets, 300 its) for all three variants have `eval.json`. Time is 3 x ~88 min + eval, about 4.5 h.

## Z: Zou ablation — RUN (priority 1)
- C: This is a real test: one change at a time, predictions written down beforehand, and it fills the only placeholder (l.110). Either outcome gives a sentence.
- C, a sharper statistic: "number of refs found" with n=100 is noisy, because verbatim had 5 refs with only 1-5 members each. Use **members outside refs {1,5}** (verbatim: 26/100, binomial SD ~4.4) as the primary number and the ref count as secondary. Predictions:
  - hardbc: <=3 outside {1,5}
  - hardbc16: >=10 outside {1,5}, and >=5 refs
  - resample: >=15 outside {1,5}, and >=7 refs
- C, what makes it uninterpretable: >20 unconverged members in a variant (report it as inconclusive). hardbc16 also scales the gradients x16 and its output RMS is ~3.2, not 6.2 ("restored" only in max). A positive hardbc16 result therefore supports "amplitude", not "amplitude alone". Write it that way.
- S: The highest-value run of the night. Order hardbc -> hardbc16 -> resample (most decisive first). If time runs short, resample is the one to lose.

## GA: notebook's commented lr drop — MODIFY, then run (priority 2)
- C: With one seed this is anecdote, and seed 0 is the worst choice because it collapses before 1000. Make it a test instead: **10 seeds x 2000 its** (the notebook's own length, so it really is "as written"), uncommented line, loss history saved. That is about 20-25 min.
- C, sharpened prediction (falsifiable per seed): a seed whose lr-1e-2 spike lies after 1000 ends patterned (contrast >0.05, residual <2e-5). A seed whose spike lies before 1000 (probably 0 and 1) stays flat (contrast <0.02).
  - The result is uninterpretable if GPU non-determinism shifts the pre-1000 spikes. Check the saved history against the grid: if a seed's spike moves across 1000, classify it by the new run's own onset.
- 🟡 Optional extension: 20k its for 2 surviving seeds (+25 min) to check that they do not collapse later.
- S: Cheap, and it gives a constructive, author-friendly sentence for Sec. `gsrepro`: "with the switch the notebook itself contains, X/10 seeds keep patterns". Keep it.

## GB: fine-z relaxation — MODIFY, run on CPU alongside Z (priority 3)
- C: This is closer to a description than a test. As written, the prediction (plateaus of 0.01-0.1) cannot be falsified, and "O(1) contrast change" is already contradicted (0.12 -> 0.098). Make it falsifiable:
  - (i) plateaus = runs of >=3 consecutive z with the same label, and neighbour corr bimodal (~1 inside a run, <0.9 at a jump).
  - (ii) no plateaus at dz=0.005 means relaxation is sensitive at the field-noise level, so the "basins" picture is unsupported. This is a real outcome, not a failure.
  - (iii) median plateau width >0.1 would contradict A2.
- C: (ii) and real basins cannot be told apart without a **perturbation control**. Relax ~20 of the fields twice more, with added noise of RMS 1e-6 and 1e-4, and record whether the label changes. Cost +6 min.
- C: Use **E2**, the model the report's Sec. `relax` already uses, in a window of [-0.5,0.5] at dz=0.005, with float32 fields. Switching to P mixes models.
- S: This changes at most a figure and one sentence in the "hypothesis" paragraph (l.228). It does not test the tolerance hypothesis (connected at 1e-5) directly. Drop it if the morning rewrite has no slot for a new figure.

## Not added
- 🟡 No extra experiment fits better. A second verbatim Zou seed would only estimate noise that binomial counts already give. A no-lr-decay Zou variant has no prediction.

## Night schedule (GPU strictly serial; CPU job in parallel, RAM fine)
| t (h) | GPU | CPU |
|---|---|---|
| 0:00-0:25 | GA: 10 seeds x 2000 its (code change first, smoke 50 its) | GB: generate E2 fields float32 (~5 min), then relax 201 + controls (~40-70 min) |
| 0:25-2:00 | Z hardbc + eval | — |
| 2:00-3:35 | Z hardbc16 + eval | — |
| 3:35-5:10 | Z resample + eval | — |
| 5:10-9:00 | buffer (crash/restart); optional GA 20k extension | — |
- 🟡 Use a queue script that continues after a failed step, and write a done-marker per step (the 12-12 cron follow-up did not fire).

## Questions the student must answer before starting
1. GA: 2000 its x 10 seeds (panel recommendation, "notebook as written") or 20k x 1 seed (plan)?
2. Confirm that the `seeds_loss_grid.png` panels are seeds 0-9 in row-major order. If not, the "before 1000" seeds are unknown until GA logs them.
3. GB: E2 (consistent with the report) or P? And is there room for one more figure in the rewrite? If not, skip GB.
4. Z: accept "members outside refs {1,5}" as the primary number before seeing the results?

# Night 2026-12-13 results (auto-generated; predictions were fixed before running, see PANEL_NIGHT.md)

## GA: notebook A, lr 1e-2, with its own commented-out Adam restart (lr 1e-3) at i=1000, 2000 its
Prediction: seeds whose loss spike comes after 1000 keep patterns (contrast > 0.05); spike before 1000 -> flat (< 0.02); ~8/10 survive.

| seed | spike before 1000 (loss > 100x running min after it 100) | first spike it | contrast | residual | collapsed |
|---|---|---|---|---|---|
| 0 | True | 691 | 0.061 | 1.3e-05 | False |
| 1 | True | 761 | 0.123 | 2.1e-05 | False |
| 2 | False | None | 0.125 | 1.0e-05 | False |
| 3 | True | 433 | 0.120 | 1.2e-05 | False |
| 4 | False | None | 0.133 | 2.9e-05 | False |
| 5 | False | None | 0.130 | 1.0e-05 | False |
| 6 | False | 1462 | 0.126 | 1.0e-05 | False |
| 7 | False | None | 0.121 | 9.9e-06 | False |
| 8 | False | 1804 | 0.099 | 2.4e-05 | False |
| 9 | False | None | 0.122 | 8.0e-06 | False |

Survived (contrast > 0.05): 10/10; flat (< 0.02): 0/10

## Z: Zou ablation (100 nets each). Main number: members outside refs 1 and 5 (verbatim 26/100)
Predictions: hardbc <= 3; hardbc16 >= 10; resample >= 15; > 20 unconverged = inconclusive.

| variant | found per ref (raw, <5%) | refs found | outside 1&5 | unconverged | after Newton |
|---|---|---|---|---|---|
| verbatim | [4, 6, 1, 5, 68, 5, 1, 7, 1, 0] | 9 | 26 | 2 | [4, 7, 1, 5, 68, 5, 1, 8, 1, 0] |
| hardbc | [90, 0, 0, 0, 10, 0, 0, 0, 0, 0] | 2 | 0 | 0 | [90, 0, 0, 0, 10, 0, 0, 0, 0, 0] |
| hardbc16 | [5, 12, 0, 6, 55, 9, 3, 8, 0, 2] | 8 | 40 | 0 | [5, 12, 0, 6, 55, 9, 3, 8, 0, 2] |
| resample | [5, 6, 0, 4, 68, 5, 1, 5, 0, 0] | 7 | 21 | 6 | [5, 6, 0, 5, 71, 6, 1, 5, 0, 1] |

## GB: E2 fine-z relaxation (201 z in [-0.5, 0.5], 20k Euler steps)
Prediction: piecewise-constant end state, plateaus 0.01-0.1 wide; noise control should keep its end state.

- n_end_states: 57
- n_runs: 65
- plateau_width_median: 0.009999990463256836
- plateau_width_max: 0.11999988555908203
- relaxed_residual_median: 4.128336868992871e-10
- noise_control_frac_same: 0.8
- generated_step_rms_median: 0.0002772400657886428
- figure: experiments/ginn_exact/results/night/GB_E2_fine/gb_labels.png

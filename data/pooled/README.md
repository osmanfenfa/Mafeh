# Pooled PaySim + MoMTSim research dataset

Built by `python scripts/build_pooled_dataset.py`. Do not edit by hand; rebuild instead.

## Files
| File | Purpose |
|---|---|
| `transactions.csv.gz` | All valid transactions from both simulators in one harmonised schema with a `split` column. Used for **accuracy** (model training and evaluation). |
| `simulated_demographics.csv.gz` | One row per sender account: **simulated** sex, residence and income band under scenario A (independent) and scenario B (behaviour-linked). Used only for the **fairness stress test**; join on `sender_token`. |
| `group_counts.csv` | Rows, fraud and legitimate counts per split, source, attribute and group (operational and simulated). |
| `manifest.json` | Source hashes, licences, row accounting, split cut-offs, scenario rules, seeds, software versions, git commit. |
| `DATA_DICTIONARY.md` | Column definitions. |

## Splits (chronological within each source)
| Source | Split | Steps | Rows | Fraud | Fraud rate |
|---|---|---|---|---|---|
| paysim | train | 1-281 | 3,820,599 | 3,193 | 0.0836% |
| paysim | validation | 282-335 | 961,244 | 556 | 0.0578% |
| paysim | threshold | 336-378 | 662,160 | 458 | 0.0692% |
| paysim | test | 379-743 | 918,617 | 4,006 | 0.4361% |
| momtsim | train | 0-76 | 1,035,820 | 94,301 | 9.1040% |
| momtsim | validation | 77-106 | 262,168 | 36,400 | 13.8842% |
| momtsim | threshold | 107-126 | 168,070 | 24,254 | 14.4309% |
| momtsim | test | 127-143 | 254,123 | 20,563 | 8.0918% |

Roles: **train** fits models; **validation** selects the model/feature set and fits probability calibration;
**threshold** chooses the decision threshold for the final fitted model (no refit afterwards) and fits
ThresholdOptimizer; **test** is used once, for final reporting.

## What the demographic columns are and are not
They are **simulated**. Neither PaySim nor MoMTSim contains people's demographics. Scenario A assigns groups at
random using census-level shares (a null check). Scenario B links groups to account balance by stated assumption
(a stress test). Scenario C links groups to how much of the account's activity is transfers (a mitigation stress test:
the model's false alerts concentrate in transfers). Results on these columns describe how the model behaves under those constructions; they are
**not** evidence about Sierra Leonean customers and must not be reported as demographic fairness findings.

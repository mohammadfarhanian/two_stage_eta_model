# ETA portfolio upgrade tracker

Audit snapshot: `d06227b53e7f99f8c99d7e676163be484c1d3dbe` (main, 2026-07-15). Reviewed 2026-12-11. No remote edits made. The Phase A patch has been tested on a separate 48-row synthetic fixture; repository dataset training and local lint checks remain pending.

| ID | Verified finding | Priority | Proposed change | Resources | Risk | Status | Acceptance |
|---|---|---|---|---|---|---|---|
| ETA-01 | Final test labels passed as early-stopping evaluation sets; split uses duration labels | Critical | Seeded target-independent split, predefined model configuration, record row positions and IDs | Existing CSV, CatBoost, sklearn | Medium: old metrics are not comparable | Patch ready; local verification pending | Holdout label perturbation leaves predictions unchanged; no holdout in fit |
| ETA-02 | OOF excluded labels used for early stopping | Critical | Fixed iterations, train each fold only on other rows, assert complete coverage | Existing CatBoost and KFold | Medium: performance may change | Patch ready; local verification pending | Fold-label perturbation, coverage and stage-2 feature tests pass |
| ETA-03 | No raw or simple baselines | Critical | Raw, scalar least-squares correction, linear regression, single-stage and stacked CatBoost | Existing CSV and sklearn | Medium: simple model may win | Patch ready; actual learned benchmark pending | Same 100 holdout rows, MAE/RMSE/R², raw vs final adjustment and improvement reported |
| ETA-04 | Duplicated 10/70 m heuristic; discontinuity at 10 m; applies to duration | High | Configurable policy, boundary tests, full upstream/no-rule ablation | Existing fixture and new near-zero cases | Medium: behavior compatibility | Partial centralization in Phase A; full work pending | Compare full pipeline with/without heuristic and document motivation/limits |
| ETA-05 | Invalid numeric rows silently removed, no full finite/range checks | High | Explicit errors, coordinate and missing/infinite validation | Malformed CSV fixtures | Medium: input contract change | Pending | Invalid inputs rejected clearly; accepted rows retain IDs/order |
| ETA-06 | Negative targets, duplicate IDs and invalid split/fold configs incompletely checked | High | Validate targets, identifiers and CLI configuration | Small CSV fixtures | Low | Fold/split guards added; remaining pending | Invalid configuration and target tests pass |
| ETA-07 | Random synthetic split only; no time/group/region validation | Document/defer | Explain limits, optional labeled simulation stress test | Real data unavailable | High: cannot claim generalization | Pending documentation; real-world test deferred | No real-world claims; clear OOD limitations |
| ETA-08 | Single 11.6 KB script | Medium | Refactor focused functions/modules only when beneficial | Existing Python source | Medium: CLI regression | Pending | Existing train/predict interface works; clean organization |
| ETA-09 | CI smoke test only, no pytest suite | High | Add focused tests and CI checks | pytest, Ruff, GitHub Actions | Low | Six Phase A tests included; CI update pending | Complete regression suite and final CI pass |
| ETA-10 | Minimal metadata; no compatibility validation at load | High | Version schema, dataset checksum, configuration, library versions, validate loading | CatBoost CBM, metadata JSON | Medium: old artifact compatibility | Split and model params added; remaining pending | Native artifact round-trip and invalid-metadata tests |
| ETA-11 | No uv lockfile, broad dependency ranges | High | uv lock, dev deps, clean sync, keep compatible versions | uv and package index | Low | Pending | Clean locked sync, Ruff and pytest pass |
| ETA-12 | Legacy synthetic CSV has no generator; zero 10–70 m cases | High | Deterministic separate benchmark generator, documented assumptions | NumPy/pandas | Medium: simulation bias | Pending | Seed reproducibility and distance-range coverage tests |
| ETA-13 | No committed measured benchmark or plots | High | Actual same-split report, plots, dataset and protocol provenance | Local CPU, plotting library | Low | Raw baseline verified; learned results pending | Report generated from actual execution; no fabricated numbers |
| ETA-14 | Basic README with no results/comparison or architecture diagram | Medium | Concise technical README and GitHub metadata | Actual final metrics | Low | Pending | Commands verified; results and limitations accurately stated |
| ETA-15 | No root LICENSE; README says operational data excluded | Approval required | Inspect tracked files/history and verify rights with owner | Owner authorization | High: rights cannot be inferred | No license changes; review pending | Owner explicitly approves licensing/publication decisions |

## Phase A protocol

Preserve the historical CSV and CLI. Use the fixed existing CatBoost configuration (300 iterations, depth 6, learning rate 0.05, MAE loss, L2 regularization 8), three OOF folds, seed 42, 80/20 split. CPU thread count is bounded at two. Do not select or tune models from this holdout; the historical dataset has already been inspected and is not a new independent real-world dataset. Historical early-stopped results are invalid as independent holdout estimates.

The raw OSRM benchmark was recomputed from the GitHub CSV (blob `9d5f0aec78c60a8652d48640957dfb6bc9d07206`) on the 100 row positions selected by sklearn's seeded split. These are genuine raw baseline metrics, not fitted model results:

| Target | MAE | RMSE | R² |
|---|---:|---:|---:|
| Distance (m) | 868.6205 | 1021.170994 | 0.9906848444 |
| Duration (s) | 692.3424 | 824.337481 | 0.6237930240 |

The Phase A comparison records before-final-adjustment and legacy-adjusted output variants. Both duration variants of the two-stage architecture still use legacy-adjusted upstream distance to preserve the historical architecture. A true fully unadjusted pipeline ablation belongs to ETA-04, not this patch. The multiplicative baseline uses a development-only least-squares scalar without intercept. OLS and CatBoost use the same original input features. No model selection was performed. The current reader still silently removes malformed numeric rows before splitting; strict validation is Phase B and must be completed before treating this as a robust input contract. Valid finite holdout label perturbations are covered by regression tests.

## Verification

Builder environment: CatBoost 1.2.8, NumPy 2.3.5, pandas 2.2.3, sklearn 1.8.0. Six pytest tests passed on a separate synthetic fixture. Ruff unavailable in builder; actual 500-row dataset fitting not executed in builder. Local execution, locked install, complete validation, benchmark plots, final CI and rights review remain open.


## Phase A local verification — 2026-12-11

Local Python 3.14.8 / CatBoost 1.2.10: Ruff lint and format passed; six tests passed in 3.03 s. Training and 500-row inference completed. The 100-row holdout results confirmed the raw baseline. Linear regression had the best adjusted MAE for distance (113.13 m) and duration (164.44 s), versus CatBoost distance (598.03 m) and two-stage duration (188.59 s). The two-stage architecture did not justify its complexity on this fixture. ETA-01 through ETA-03 verified locally. Full pipeline heuristic ablation remains pending; no fresh real-world validation claimed.

## Phase B implementation

ETA-05 and ETA-06: strict validation and CLI configuration guards implemented; local verification pending. ETA-12: separate deterministic synthetic generator and coverage tests implemented; local verification pending. ETA-07: limitations documented; real-world validation deferred. Existing sample CSV and model configuration preserved. Subsequent comparisons on the original holdout are repeated benchmarks, not new independent confirmatory evidence. No tuning from holdout results.


## Phase B local verification — 2026-12-11

Local Python 3.14.8: Ruff lint and format passed; 32 tests passed in 0.97 s. Generator produced 1,000 rows at seed 2027, with byte-identical repeated output. Training (800/200) and inference (1,000 rows) passed. Distance MAE: raw 997.23 m, multiplicative 788.81 m, CatBoost 959.68 m. Duration MAE: raw 354.35 s, linear 298.68 s, two-stage 310.86 s. ETA-05, ETA-06 and ETA-12 verified; ETA-07 documented, real-world validation deferred.

## Phase C implementation

ETA-04: legacy heuristic isolated, boundary tests and fully unadjusted stacking comparison added. ETA-08: focused package for validation, route rules and artifact contract; existing CLI retained. ETA-10: versioned metadata and validated native model loading. ETA-11: Python 3.12 reference and pytest dependency; local lock refresh and clean installation pending. All Phase C acceptance checks pending local verification. No holdout tuning, licensing changes or publication.

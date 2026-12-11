# Technical decisions and validation

## Why CatBoost and stacking?

CatBoost provides a useful nonlinear regression benchmark for heterogeneous tabular features, with fixed CPU training and native model serialization. The hypothesized relationship is that correcting route distance helps predict travel duration. The second model sees predicted distance during training, not the reference distance that would be unavailable in production. The OOF procedure avoids training on unrealistically accurate in-sample predictions. Predicted distance is derived from the original features, so it need not introduce new information; it can also propagate errors or discard useful original distance information. A direct regression is a necessary comparison.

## What was corrected?

The original version used final holdout labels for CatBoost early stopping and used excluded fold labels for early stopping within OOF training. Both violate strict independence of the corresponding predictions. Its results cannot be interpreted as independent holdout estimates. The corrected pipeline uses target-independent splits and a fixed training budget, fitting every distance fold only on its training rows. No final evaluation labels enter fitting. Tests perturb holdout labels and verify predictions remain unchanged.

## Baselines and error measures

The multiplicative correction is fitted by least squares without an intercept on development data; linear regression uses the original six inputs. Direct and stacked CatBoost use the same per-model fixed configuration, although stacking costs more total fits. MAE is the main criterion, RMSE penalizes larger errors, and R² measures explained variation relative to the evaluation mean. Rankings are point estimates, not significance tests. Compare the fully unadjusted stack with unadjusted baselines to isolate the architecture; compare legacy variants separately to understand the heuristic.

## Final benchmark design

The legacy fixture and seed-2027 simulator are previously inspected within-dataset splits. A seed-2028 sample evaluates the frozen models fitted only on the 80% development subset of seed 2027; no rows from seed 2028 enter fitting. Both generated samples include explicit boundary distances, but their random geometry and noise differ. This is a fresh same-simulator check, not real data or a distribution-shift experiment. Do not select or tune a model based on the fresh evaluation and then report the same sample as confirmation.

## Publication and limitations

The public repository describes its original fixture as synthetic. The original generator is unavailable. Publication rights and the provenance of any work originating from an employer or customer cannot be established by automated checks alone. The owner must confirm authorization for public source and data. No open-source license is added without explicit approval. The repository does not establish real-world ETA accuracy or production readiness.

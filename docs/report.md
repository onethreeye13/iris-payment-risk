# Evaluation | What failed in December?

The XGBoost model ranked fraud above most legitimate transactions in aggregate, yet the chosen review policy missed 653 of 678 fraud labels. A senior reviewer should reject deployment on this evidence.

## Protocol

| 2024 window | Payments | Fraud | Role |
|---|---:|---:|---|
| Jan–Jul | 213,958 | 638 | Fit transformations and models |
| Aug–Sep | 61,654 | 148 | Select within each family by AP and maximize validation F1 |
| Oct–Dec | 92,877 | 678 | Evaluate locked models and thresholds |

The same senders may recur. This measures future activity for continuing accounts. It does not estimate generalization to unseen customers. No resampling of validation or test cases. Thresholds are inclusive. The first maximum on ascending cutoffs wins ties. The same validation sample serves two selection steps, increasing optimism.

| Family | Search order | Validation AP in order | Selected |
|---|---|---|---|
| Logistic regression | C 0.01, 1 | .03305, .03323 | 1 |
| Random forest | depth 7, 13 | .57851, .48997 | 7 |
| XGBoost | depth 3, 6 | .67469, .75052 | 6 |

Logistic regression fits a linear log-odds surface after training-only standardization. The forest averages 60 randomized trees with at least five observations per leaf. Both use balanced class weights. XGBoost fits 110 sequential trees at learning rate .09, weighting positive cases 15 times to emphasize rare errors without imposing the full inverse class ratio. Seed 42 controls stochastic estimators and the explanation sample. XGBoost had the strongest validation AP and powers the simulator. The other two models supply frozen holdout scores only.

## Test results at validation cutoffs

| Model | Cutoff | TN | FP | FN | TP | FPR | FNR | AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic | .917041 | 88,790 | 3,409 | 629 | 49 | 3.697% | 92.77% | .03515 |
| Forest | .929636 | 92,143 | 56 | 662 | 16 | .061% | 97.64% | .04308 |
| XGBoost | .842071 | 92,184 | 15 | 653 | 25 | .016% | 96.31% | .09049 |

[Full precision metrics](evaluation.csv) include PR AUC by trapezoidal integration and average precision (AP) by recall-weighted precision steps. The two integrations differ slightly. The UI reports AP. ROC AUC summarizes pairwise ranking. At 0.730% prevalence, always predicting legitimate achieves 99.27% accuracy and catches nothing. AP should be compared with the prevalence baseline.

### XGBoost policy sensitivity

| Cutoff | Alerts | Correct alerts | False alarms | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Validation optimum | 40 | 25 | 15 | 3.69% | 62.50% |
| .50 | 394 | 44 | 350 | 6.49% | 11.17% |
| .10 | 3,880 | 222 | 3,658 | 32.74% | 5.72% |

At .10 the queue grows 97-fold. These are retrospective scenarios. No test-based retuning was applied. F1 weights precision and recall symmetrically and ignores financial loss, investigator capacity and verification friction. The simulator adds a heuristic verification band from half the validation cutoff to below it. Lower scores suggest approval, higher scores at or above the cutoff suggest manual review. Only high risk counts as a positive in the default binary evaluation.

## Temporal failure

[Monthly breakdown](drift.csv) shows 19/64 detected in October, 6/13 in November and 0/601 in December. December still has AP .104, but no positive reaches the frozen cutoff. Absolute score separation has changed. A pooled ROC AUC of .906 cannot guarantee a useful operating point. Small monthly positive counts also make estimates unstable. These observations alone cannot distinguish generator scheduling from shifts in fraud mix or customer behavior.

TreeSHAP attributes each raw XGBoost margin to a baseline and seven signed contributions. The sigmoid maps their sum to a weighted score. The model is uncalibrated. Mean absolute contributions on a seeded 4,096-row Q4 sample emphasize geography. They describe learned associations, with credit shared among correlated inputs. They cannot establish causal effects or justify adverse customer decisions.

Before any operational use, evaluate rolling time windows with label delays and separate calibration data, compare recall under a fixed review budget, audit errors by geography and customer group, and test on independently governed representative data. This prototype has no live integration, authentication, monitoring, production privacy controls or loss model.

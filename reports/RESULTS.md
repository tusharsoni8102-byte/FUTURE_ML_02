# Evaluation note

## Setup

The training script cleaned the CSV and used a seeded, stratified 75/25 train/test split. It trained separate TF-IDF + Logistic Regression pipelines for category and priority. The holdout contains 72 examples from the included synthetic dataset.

| Target | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Category | 1.000 | 1.000 | 1.000 | 1.000 |
| Priority | 1.000 | 1.000 | 1.000 | 1.000 |

The test split had 18 examples per category and 24 examples per priority. See `metrics.json` for class-level scores and `*_confusion_matrix.png` for the corresponding confusion matrices.

## Interpretation

These perfect scores reflect the intentionally small, balanced, template-based synthetic dataset: category phrases and urgency wording are clearly expressed and repeated across generated examples. The random holdout shares the same generation patterns as training. This is a reproducibility/demo check, not evidence that the models will achieve these results on real tickets.

Before using the project for actual routing, replace the sample with permissioned, anonymized historical tickets, establish priority labels from the business's impact and SLA policy, and evaluate on a representative holdout (preferably later in time and separated by customer or conversation). Inspect per-class precision/recall and review errors with support staff before deployment.

## Business use

The suggested category can help an agent find the right queue. The suggested priority can help surface potentially urgent messages for human review. Keep a human in the loop, especially for outage, security, safety, or account-compromise reports. Model confidence is an estimate from the classifier and should not be treated as a calibrated probability.

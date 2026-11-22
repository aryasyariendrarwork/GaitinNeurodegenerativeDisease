# Expanded gait analysis — development results

Binary task: pooled PD, HD and ALS versus healthy controls. PhysioNet Gait in
Neurodegenerative Disease Database v1.0.0: https://physionet.org/content/gaitndd/1.0.0/
Use the dataset citation and licence provided by the source. This file supplements
the team's repository README; confirm the exact dataset licence there before submission.

## Environment

From the project root on macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r expanded_analysis/requirements-expanded-lock.txt
```

The lock file records the installed analysis packages and active dependencies on
the machine running finalize_development_results.py. Record the Python version
from outputs/finalized_development/metric_verification.json. Cross-platform
installation may require adjustment and must be checked by a teammate.

## Reproduction order

Run from the project root; scripts are inside expanded_analysis:

```bash
python expanded_analysis/build_participant_table.py
python expanded_analysis/check_double_support.py
python expanded_analysis/prepare_model_data.py
python expanded_analysis/compare_models.py
python expanded_analysis/explain_gait_features.py
python expanded_analysis/analyze_classification_errors.py
python expanded_analysis/examine_error_factors.py
python expanded_analysis/examine_severity_errors.py
python expanded_analysis/compare_importance_versions.py
python expanded_analysis/make_analysis_table_one.py
python expanded_analysis/make_model_comparison_table.py
python expanded_analysis/finalize_development_results.py
```

The first script downloads public data into a local cache. Keep those downloaded
recordings and participant data out of Git. Keep the scripts and document the data
source instead. Check ignore rules before staging files; do not use git add .
without reviewing what would be included.

## Outputs and evaluation

- Table I: outputs/manuscript_tables/*analysis63* (all 63 analysis participants).
- Updated Table II: outputs/finalized_development/table_II_with_auprc.html.
- Updated numeric results: development_model_comparison_with_auprc.csv in that folder.
- Feature importance: outputs/feature_importance and outputs/importance_stability.
- Errors by diagnosis: outputs/classification_errors.
- Descriptive participant-characteristic checks: outputs/error_factors.
- Severity/duration checks: outputs/severity_errors.

Table II compares dummy, logistic regression and MLP models across four input sets.
Use the updated table with AUPRC; retain old files as historical outputs, not as an
alternative final result. The table-formatting script never fits models.

hunt20 is excluded in both model-data versions. Its cause is unconfirmed. The
sensitivity rule omits flagged double-support values only; it does not exclude
other participants. There are 50 development participants and 13 previously
examined test participants. New comparisons use development data only. Repeated
predictions are not independent people. All preprocessing is fitted inside folds.
These are fixed-setting exploratory comparisons, not tuned or externally validated
models. No clinical diagnosis or disease-specific classifier is established.

## Before submission

1. Teammate independently reproduces outputs in a fresh environment and records differences.
2. Resolve and disclose historical test use; do not describe the test set as untouched.
3. Select and document the final model and data rule using development evidence and methodology.
4. Add a verified model card after that choice, including actual test history and limitations.
5. Ensure any interface uses that same model, preprocessing and feature definitions.
6. Complete the root README headline table, compatible licence, CRediT and AI statements.
7. Check instructor/TA access, individual commits, and that raw data/secrets are not tracked.

AI assisted with these scripts. Team members must review, understand and verify
them and disclose assistance in the required course statement.

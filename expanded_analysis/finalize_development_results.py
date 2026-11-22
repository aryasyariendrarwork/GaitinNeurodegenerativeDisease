"""Add trapezoidal AUPRC from saved development predictions and format Table II.
Also record the installed analysis environment and reproduction instructions.
No training, tuning, test evaluation, source-data edits or old-result overwrites.
Run: .venv/bin/python expanded_analysis/finalize_development_results.py
"""
from pathlib import Path
import json
import hashlib
import platform
import sys
from importlib.metadata import version, requires
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, auc
from compare_models import score_predictions

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
DEST = OUT / 'finalized_development'
KEYS = ['dataset', 'feature_set', 'model', 'seed']
FEATURES = {'baseline': ('Class-prior baseline', 0), 'original_stride': ('Stride duration', 8),
            'expanded_gait_seconds': ('Expanded gait', 28),
            'participant_characteristics': ('Participant characteristics', 5),
            'combined': ('Expanded gait + participant characteristics', 33)}
MODELS = {'dummy_prior': 'Dummy classifier', 'logistic_regression': 'Logistic regression', 'mlp': 'MLP neural network'}
METRICS = {'auroc': 'AUROC', 'auprc_trapezoidal': 'AUPRC (trapezoidal)',
           'average_precision': 'Average precision (AP)', 'balanced_accuracy': 'Balanced accuracy',
           'sensitivity': 'Sensitivity', 'specificity': 'Specificity'}


def capture_requirements():
    # Record direct analysis packages plus their active transitive dependencies.
    names, pending = set(), ['numpy', 'pandas', 'scikit-learn', 'matplotlib', 'packaging']
    while pending:
        name = canonicalize_name(pending.pop())
        if name in names:
            continue
        installed = version(name)
        names.add(name)
        for dependency in requires(name) or []:
            requirement = Requirement(dependency)
            if requirement.marker is None or requirement.marker.evaluate({'extra': ''}):
                pending.append(requirement.name)
    text = '# Captured from the environment that generated these results.\n'
    text += '# Platform-specific dependencies may differ on another operating system.\n'
    text += '\n'.join(f'{name}=={version(name)}' for name in sorted(names)) + '\n'
    (ROOT / 'requirements-expanded-lock.txt').write_text(text, encoding='utf-8')


def make_table(summary, dataset):
    rows = []
    for feature in FEATURES:
        for model in MODELS:
            part = summary.loc[(summary.dataset == dataset) & (summary.feature_set == feature) & (summary.model == model)]
            if part.empty:
                continue
            assert len(part) == 1
            row = part.iloc[0]
            record = {'Model': MODELS[model], 'Inputs': FEATURES[feature][0], 'Predictors, n': FEATURES[feature][1]}
            for metric, label in METRICS.items():
                record[label] = f'{row[metric + "_mean"]:.3f} ± {row[metric + "_std"]:.3f}'
            rows.append(record)
    assert len(rows) == 9
    return pd.DataFrame(rows)


def main():
    DEST.mkdir(exist_ok=True)
    folder = OUT / 'development_comparisons'
    prediction_path = folder / 'development_predictions.csv'
    data = pd.read_csv(prediction_path)
    previous = pd.read_csv(folder / 'development_metrics_by_repeat.csv')
    split = pd.read_csv(folder / 'participant_split.csv')
    ids = set(split.loc[split['split'] == 'development', 'participant_id'])
    assert len(ids) == 50 and len(split) == 63 and split.participant_id.is_unique
    assert not data.duplicated(KEYS + ['participant_id']).any()
    assert not previous.duplicated(KEYS).any()
    rows = []
    for key, group in data.groupby(KEYS, sort=True):
        if len(group) != 50 or set(group.participant_id) != ids:
            raise ValueError('Incomplete development run or unexpected participant.')
        assert set(group.actual) == {0, 1} and group.probability.between(0, 1).all()
        assert ((group.probability >= .5).astype(int) == group.predicted).all()
        scores = score_predictions(group.actual.to_numpy(), group.probability.to_numpy())
        mask = np.ones(len(previous), dtype=bool)
        for field, value in zip(KEYS, key):
            mask &= previous[field].to_numpy() == value
        old = previous.loc[mask]
        assert len(old) == 1
        for metric, value in scores.items():
            if not np.isclose(value, old.iloc[0][metric], atol=1e-10, rtol=1e-10):
                raise ValueError('Saved predictions do not reproduce earlier metric: ' + metric)
        precision, recall, _ = precision_recall_curve(group.actual, group.probability, pos_label=1)
        scores['auprc_trapezoidal'] = float(auc(recall, precision))
        rows.append(dict(zip(KEYS, key), participants=50,
                         convergence_warning_count=int(old.iloc[0].convergence_warning_count), **scores))
    metrics = pd.DataFrame(rows)
    assert len(metrics) == len(previous) == 90
    assert set(metrics.seed) == {42, 43, 44, 45, 46}
    metrics.to_csv(DEST / 'development_metrics_with_auprc_by_repeat.csv', index=False)
    summary = metrics.groupby(KEYS[:-1])[list(METRICS)].agg(['mean', 'std'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(DEST / 'development_model_comparison_with_auprc.csv', index=False)
    first = make_table(summary, 'as_recorded')
    second = make_table(summary, 'double_support_sensitivity')
    first.to_csv(DEST / 'table_II_development_with_auprc.csv', index=False)
    second.to_csv(DEST / 'sensitivity_table_with_auprc.csv', index=False)
    note = (
        'Development cross-validation only (n=50: 37 disease cases and 13 controls). Values are '
        'mean ± SD across five stratified five-fold CV repetitions, using partition seeds 42–46. '
        'Within each repetition, metrics use one pooled out-of-fold prediction per participant. '
        'SD measures variation across partitions, not a confidence interval. AUROC: area under the '
        'receiver operating characteristic curve. AUPRC: area under the precision–recall curve, '
        'computed by trapezoidal integration of precision_recall_curve output. AP: average precision, '
        'computed using average_precision_score. AP and trapezoidal AUPRC use different integration '
        'conventions and are reported separately. Disease is the positive class. Sensitivity is the '
        'proportion of disease cases identified; specificity is the proportion of controls identified; '
        'balanced accuracy is their average. Classification threshold: 0.5. Fold-specific baseline '
        'class priors can cause pooled baseline AUROC to differ from 0.5. '
        'No test evaluation was performed. Previously examined test results must be disclosed separately.'
    )
    html = '<html><head><meta charset="utf-8"><style>body{font-family:Arial;padding:24px}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #ccc}th{background:#eaf1f5}p{max-width:1200px;line-height:1.4}</style></head><body>'
    html += '<h2>Table II. Development model comparison with explicitly defined AUPRC</h2>' + first.to_html(index=False) + '<p>' + note + '</p>'
    html += '<h2>Companion table. Double-support sensitivity analysis</h2>' + second.to_html(index=False)
    html += '<p>Same participants, folds and model settings; only double-support summaries were recomputed after omitting flagged values. Flags are not confirmed recording errors. Main and sensitivity results must both be reported; choose data handling on methodological grounds.</p></body></html>'
    (DEST / 'table_II_with_auprc.html').write_text(html, encoding='utf-8')
    (DEST / 'metric_definitions.txt').write_text(note, encoding='utf-8')
    capture_requirements()
    provenance = {'python': sys.version, 'platform': platform.platform(),
                  'saved_predictions_sha256': hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
                  'models_retrained': False, 'test_evaluated': False,
                  'original_metrics_reproduced': True, 'runs': 90,
                  'participants_per_run': 50, 'metric_definition': note}
    (DEST / 'metric_verification.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    readme = '''# Expanded gait analysis — development results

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
'''
    (ROOT / 'README-expanded-analysis.md').write_text(readme, encoding='utf-8')
    print('Verified all 90 runs against saved predictions.')
    print('Added trapezoidal AUPRC; preserved average precision separately.')
    print('Saved updated tables:', DEST)
    print('Saved README-expanded-analysis.md and requirements-expanded-lock.txt beside this script.')
    print('No models retrained and no test predictions evaluated.')


if __name__ == '__main__':
    main()

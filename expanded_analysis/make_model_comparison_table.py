"""Format saved development results into manuscript tables; no model fitting.
Run: .venv/bin/python expanded_analysis/make_model_comparison_table.py
Requires pandas. Produces HTML and CSV; no test scores are inferred or fabricated.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
DEST = OUT / 'manuscript_tables'
FEATURES = {'baseline': ('Class-prior baseline', 0),
            'original_stride': ('Stride duration', 8),
            'expanded_gait_seconds': ('Expanded gait', 28),
            'participant_characteristics': ('Participant characteristics', 5),
            'combined': ('Expanded gait + participant characteristics', 33)}
MODELS = {'dummy_prior': 'Dummy classifier', 'logistic_regression': 'Logistic regression',
          'mlp': 'MLP neural network'}
METRICS = {'auroc': 'AUROC', 'average_precision': 'Average precision (AP)',
           'balanced_accuracy': 'Balanced accuracy', 'sensitivity': 'Sensitivity',
           'specificity': 'Specificity'}


def formatted(source, version):
    records = []
    for feature in FEATURES:
        for model in MODELS:
            part = source.loc[(source.dataset == version) & (source.feature_set == feature) & (source.model == model)]
            if part.empty:
                continue
            if len(part) != 1:
                raise ValueError('Duplicate result.')
            row = part.iloc[0]
            values = {'Model': MODELS[model], 'Inputs': FEATURES[feature][0], 'Predictors, n': FEATURES[feature][1]}
            for metric, label in METRICS.items():
                values[label] = f'{row[metric + "_mean"]:.3f} ± {row[metric + "_std"]:.3f}'
            records.append(values)
    assert len(records) == 9
    return pd.DataFrame(records)


def main():
    DEST.mkdir(exist_ok=True)
    source = pd.read_csv(OUT / 'development_comparisons' / 'development_model_comparison.csv')
    assert len(source) == 18
    assert set(source.dataset) == {'as_recorded', 'double_support_sensitivity'}
    assert not source.duplicated(['dataset', 'feature_set', 'model']).any()
    for metric in METRICS:
        assert source[metric + '_mean'].between(0, 1).all()
        assert source[metric + '_std'].ge(0).all()
    main_table = formatted(source, 'as_recorded')
    sensitivity = formatted(source, 'double_support_sensitivity')
    main_table.to_csv(DEST / 'table_II_development_model_comparisons.csv', index=False)
    sensitivity.to_csv(DEST / 'double_support_sensitivity_model_comparisons.csv', index=False)
    note = (
        'Values are mean ± standard deviation across five repetitions of stratified five-fold '
        'cross-validation on the same 50 development participants (37 disease cases, 13 controls). '
        'Within each repetition, metrics were calculated from pooled out-of-fold predictions, '
        'one prediction per participant. SD describes variability across CV partitions, not a '
        'confidence interval or results from independent cohorts. Imputation, encoding and scaling '
        'were fitted within training folds. Cross-validation partition seeds were 42–46; the '
        'neural-network initialization seed was fixed at 42. No hyperparameter tuning was performed. '
        'Sensitivity is the fraction of disease cases correctly identified; specificity is the '
        'fraction of controls correctly identified. Balanced accuracy is their average. Binary '
        'predictions used a probability threshold of 0.5. AUROC: area under the receiver operating '
        'characteristic curve. AP: average precision, computed with average_precision_score; '
        'it is not trapezoidal area under the precision–recall curve. '
        'The baseline used class proportions from each training fold and no predictor variables. '
        'Its pooled out-of-fold AUROC may differ from 0.5 because class priors differ between folds. '
        'The 13 previously examined test participants were not evaluated in these new comparisons. '
        'These exploratory development results must be reported separately from historical or '
        'subsequent test evaluations; they are not final test performance.'
    )
    feature_note = (
        'Stride duration: mean, standard deviation, median and interquartile range for each foot '
        '(8 predictors). Expanded gait adds corresponding summaries for left/right swing time, '
        'left/right stance time and double-support time (28 predictors total). Participant '
        'characteristics: age, recorded gender, height, weight and walking speed (5 variables). '
        'Combined inputs contain all 33 variables. MLP: multilayer perceptron.'
    )
    sensitivity_note = (
        'The sensitivity analysis uses the same 63-person analysis sample excluding hunt20, '
        'the same 50 development participants, identical CV folds and fixed model settings. '
        'Only double-support summaries were recomputed after omitting values with negative '
        'seconds or percentages outside 0–100. Flags are not confirmed recording errors. '
        'Stride-only and participant-characteristic results are repeated here for completeness '
        'and should be unchanged. Data handling must not be selected to maximize scores.'
    )
    html = '<html><head><meta charset="utf-8"><style>body{font-family:Arial;padding:24px;color:#19242e}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #ccc;text-align:left}th{background:#eaf1f5}p{max-width:1200px;line-height:1.45}h2{margin-top:32px}</style></head><body>'
    html += '<h2>Table II. Development cross-validation performance by model and input set</h2>'
    html += main_table.to_html(index=False) + '<p>' + note + '</p><p>' + feature_note + '</p>'
    html += '<h2>Companion table. Double-support sensitivity analysis — development results</h2>'
    html += sensitivity.to_html(index=False) + '<p>' + sensitivity_note + '</p>'
    html += '<h2>Test evaluation status</h2><p>No new test results are included. Historical test results require verification against the corresponding model, inputs, split and saved predictions before being added to the manuscript.</p></body></html>'
    (DEST / 'table_II_model_comparisons.html').write_text(html, encoding='utf-8')
    (DEST / 'table_II_methods_and_notes.txt').write_text(note + '\n\n' + feature_note + '\n\n' + sensitivity_note, encoding='utf-8')
    print(main_table.to_string(index=False))
    print('\nSaved tables:', DEST)
    print('Open table_II_model_comparisons.html. Development results only; no models rerun.')


if __name__ == '__main__':
    main()

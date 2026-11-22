"""Descriptive participant characteristics versus development error frequency.
No model fitting, significance tests, imputation or test evaluation.
Run beside analyze_classification_errors.py; requires pandas, numpy, matplotlib.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
DEST = OUT / 'error_factors'
CHARACTERISTICS = {'age_years': 'Age (years)', 'height_m': 'Height (m)',
                   'weight_kg': 'Weight (kg)', 'walking_speed_m_s': 'Walking speed (m/s)'}
DIAGNOSES = ['Control', 'PD', 'HD', 'ALS']
MODELS = ['logistic_regression', 'mlp']


def describe(values):
    values = pd.to_numeric(values, errors='coerce').dropna()
    if values.empty:
        return 'Not available'
    return f'{values.median():.2f} [{values.quantile(.25):.2f}–{values.quantile(.75):.2f}]'


def main():
    DEST.mkdir(exist_ok=True)
    errors = pd.read_csv(OUT / 'classification_errors' / 'participant_error_frequency.csv')
    metadata = pd.read_csv(OUT / 'expanded_participant_table.csv')
    split = pd.read_csv(OUT / 'development_comparisons' / 'participant_split.csv')
    ids = set(split.loc[split['split'] == 'development', 'participant_id'])
    if len(ids) != 50 or set(errors.participant_id) != ids:
        raise ValueError('Expected only 50 development participants.')
    keys = ['dataset', 'model', 'participant_id']
    if errors.duplicated(keys).any() or metadata.participant_id.duplicated().any():
        raise ValueError('Duplicate participant records.')
    assert (errors.predictions == 5).all()
    assert errors.times_incorrect.between(0, 5).all()
    fields = ['participant_id', 'recorded_gender'] + list(CHARACTERISTICS)
    people = errors.merge(metadata[fields], on='participant_id', how='left', validate='many_to_one', indicator=True)
    assert (people['_merge'] == 'both').all()
    people = people.drop(columns='_merge')
    people['error_frequency'] = people.times_incorrect / 5
    people['error_pattern'] = np.select([people.times_incorrect == 0, people.times_incorrect == 5],
                                        ['Never misclassified', 'Misclassified in all 5 runs'],
                                        default='Misclassified in 1–4 runs')
    people.to_csv(DEST / 'participant_characteristics_and_errors.csv', index=False)
    rows = []
    patterns = ['Never misclassified', 'Misclassified in 1–4 runs', 'Misclassified in all 5 runs']
    # Each diagnosis is summarized separately to avoid mixing disease and control errors.
    for (dataset, model, diagnosis), group in people.groupby(['dataset', 'model', 'diagnosis']):
        for pattern in patterns:
            part = group.loc[group.error_pattern == pattern]
            row = dict(dataset=dataset, model=model, diagnosis=diagnosis,
                       error_pattern=pattern, participants=len(part))
            for field, label in CHARACTERISTICS.items():
                row[label + ' median [Q1–Q3]'] = describe(part[field])
                row[label + ' missing, n'] = int(part[field].isna().sum())
            for gender in ['f', 'm']:
                row['Recorded gender ' + gender + ', n'] = int((part.recorded_gender == gender).sum())
            row['Recorded gender missing, n'] = int(part.recorded_gender.isna().sum())
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(DEST / 'characteristics_by_diagnosis_and_error_pattern.csv', index=False)
    primary = summary.loc[summary.dataset == 'as_recorded'].drop(columns='dataset')
    note = (
        'Exploratory development analysis only: the same 50 participants, each predicted once per '
        'cross-validation run in five runs. Each person contributes once to each model/data-version summary. '
        'Never = 0 errors; sometimes = 1–4 errors; always = 5 errors. These categories are descriptive, '
        'not validated participant risk groups. Values are median [25th–75th percentile] of available '
        'measurements; missing values remain missing. Very small or empty cells may be uninformative. '
        'Groups are separated by diagnosis. Comparisons are unadjusted and cannot establish that age, '
        'gender, height, weight or speed causes errors or independently affects performance. '
        'Recorded gender f/m is reproduced from the source. Both data versions are in the CSV; '
        'the HTML and figures show as-recorded data. No significance testing or model changes. '
        'Do not exclude difficult participants based on these results.'
    )
    (DEST / 'interpretation_notes.txt').write_text(note, encoding='utf-8')
    html = '<html><head><meta charset="utf-8"><style>body{font-family:Arial;padding:24px}table{border-collapse:collapse;font-size:12px}td,th{padding:8px;border:1px solid #ccc}th{background:#eaf1f5}</style></head><body>'
    html += '<h2>Participant characteristics and development classification errors</h2><p>' + note + '</p>'
    for model in MODELS:
        html += '<h3>' + ('Logistic regression' if model == 'logistic_regression' else 'Neural network') + '</h3>'
        html += primary.loc[primary.model == model].drop(columns='model').to_html(index=False)
    html += '</body></html>'
    (DEST / 'error_factors_summary.html').write_text(html, encoding='utf-8')
    # Plot participant-level points for all four numeric characteristics.
    for model in MODELS:
        part = people.loc[(people.dataset == 'as_recorded') & (people.model == model)]
        fig, axes = plt.subplots(1, 4, figsize=(14, 4.3), sharey=True)
        styles = {'Control': ('#976d36', 'o'), 'PD': ('#246b8e', 's'),
                  'HD': ('#b44b62', '^'), 'ALS': ('#4b8268', 'D')}
        for ax, (field, label) in zip(axes, CHARACTERISTICS.items()):
            missing = int(part[field].isna().sum())
            for diagnosis in DIAGNOSES:
                subset = part.loc[(part.diagnosis == diagnosis) & part[field].notna()]
                color, marker = styles[diagnosis]
                ax.scatter(subset[field], subset.error_frequency * 100, label=diagnosis,
                           color=color, marker=marker, alpha=.7, s=35)
            ax.set_xlabel(label)
            ax.set_title(f'Missing: {missing}')
            ax.set_ylim(-5, 105)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.grid(alpha=.2)
        axes[0].set_ylabel('CV runs with incorrect prediction (%)')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4)
        title = 'Logistic regression' if model == 'logistic_regression' else 'Neural network'
        fig.suptitle(title + ' — participant characteristics and error frequency\nDevelopment only; each point is one participant (overlap possible)')
        fig.tight_layout(rect=[0, .10, 1, .94])
        for ext in ['png', 'pdf']:
            fig.savefig(DEST / ('error_factors_' + model + '.' + ext), dpi=300, bbox_inches='tight')
        plt.close(fig)
    print('Saved:', DEST)
    print('Open error_factors_summary.html and error_factors_mlp.png.')
    print('Descriptive only: these comparisons do not establish causes of errors.')


if __name__ == '__main__':
    main()

"""Describe severity/duration and saved development errors, separately by disease.
No training, significance tests, imputation, control placeholders, or test evaluation.
Run: .venv/bin/python expanded_analysis/examine_severity_errors.py
"""
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
DEST = OUT / 'severity_errors'
VALUE = 'severity_duration_source_value'
MEASURE = 'severity_duration_measure'
PATTERNS = ['Never missed', 'Missed in 1–4 runs', 'Missed in all 5 runs']
LABELS = {'PD': ('Hoehn and Yahr score', 'Higher score indicates more advanced disease'),
          'HD': ('Total functional capacity score', 'Lower score indicates greater impairment'),
          'ALS': ('Months since diagnosis', 'Duration measure; not a direct severity score')}


def main():
    DEST.mkdir(exist_ok=True)
    errors = pd.read_csv(OUT / 'classification_errors' / 'participant_error_frequency.csv')
    source = pd.read_csv(OUT / 'expanded_participant_table.csv')
    split = pd.read_csv(OUT / 'development_comparisons' / 'participant_split.csv')
    dev_ids = set(split.loc[split['split'] == 'development', 'participant_id'])
    assert len(dev_ids) == 50 and set(errors.participant_id) == dev_ids
    assert not source.participant_id.duplicated().any()
    assert not errors.duplicated(['dataset', 'model', 'participant_id']).any()
    assert (errors.predictions == 5).all() and errors.times_incorrect.between(0, 5).all()
    source = source[['participant_id', 'diagnosis', VALUE, MEASURE]].rename(columns={'diagnosis': 'source_diagnosis'})
    data = errors.merge(source, on='participant_id', how='left', validate='many_to_one', indicator=True)
    assert (data['_merge'] == 'both').all()
    assert (data.diagnosis == data.source_diagnosis).all()
    # Control zeros are placeholders, not disease-severity measurements.
    data = data.loc[data.diagnosis.isin(LABELS)].drop(columns=['_merge', 'source_diagnosis']).copy()
    data[VALUE] = pd.to_numeric(data[VALUE], errors='raise')
    for diagnosis in LABELS:
        assert data.loc[data.diagnosis == diagnosis, MEASURE].nunique() == 1
    data['missed_run_percentage'] = 100 * data.times_incorrect / 5
    data['error_pattern'] = np.select([data.times_incorrect == 0, data.times_incorrect == 5],
                                     [PATTERNS[0], PATTERNS[2]], default=PATTERNS[1])
    data.to_csv(DEST / 'participant_severity_and_errors.csv', index=False)
    rows = []
    for (dataset, model, diagnosis), group in data.groupby(['dataset', 'model', 'diagnosis']):
        for pattern in PATTERNS:
            part = group.loc[group.error_pattern == pattern]
            values = part[VALUE].dropna()
            rows.append(dict(dataset=dataset, model=model, diagnosis=diagnosis,
                measure=LABELS[diagnosis][0], error_pattern=pattern, participants=len(part),
                available_n=len(values), missing_n=int(part[VALUE].isna().sum()),
                median=values.median(), q25=values.quantile(.25), q75=values.quantile(.75),
                minimum=values.min(), maximum=values.max()))
    summary = pd.DataFrame(rows)
    summary.to_csv(DEST / 'severity_by_error_pattern.csv', index=False)
    note = (
        'Exploratory development description only, using the expanded-gait models. '
        'The same disease participants are predicted once in each of five CV runs. '
        'Each person contributes once per model and data version, not five independent observations. '
        'Controls are excluded because their severity value is a placeholder. '
        'PD, HD and ALS measures have different meanings and must not be pooled. '
        'ALS months since diagnosis is not equivalent to clinical severity. '
        'Missing values remain missing. Small groups and overlapping participant values limit interpretation. '
        'No significance tests, causal conclusions, adjustment for covariates, model changes, '
        'participant exclusions based on errors, or test evaluation are performed. '
        'CSV files include both data versions; figures and HTML show as-recorded data.'
    )
    (DEST / 'interpretation_notes.txt').write_text(note, encoding='utf-8')
    display = summary.loc[summary.dataset == 'as_recorded'].copy()
    def format_values(row):
        if row.available_n == 0:
            return 'Not available'
        return f'{row["median"]:.2f} [{row.q25:.2f}–{row.q75:.2f}]'
    display['Median [Q1–Q3]'] = display.apply(format_values, axis=1)
    display = display[['model', 'diagnosis', 'measure', 'error_pattern', 'participants', 'available_n', 'missing_n', 'Median [Q1–Q3]']]
    html = '<html><head><meta charset="utf-8"><style>body{font-family:Arial;padding:24px}td,th{padding:9px;border:1px solid #ccc}table{border-collapse:collapse}th{background:#eaf1f5}</style></head><body><h2>Disease severity/duration and missed cases</h2><p>' + escape(note) + '</p>'
    for model in ['logistic_regression', 'mlp']:
        title = 'Logistic regression' if model == 'logistic_regression' else 'Neural network'
        html += '<h3>' + title + '</h3>' + display.loc[display.model == model].drop(columns='model').to_html(index=False)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
        for ax, diagnosis in zip(axes, LABELS):
            part = data.loc[(data.dataset == 'as_recorded') & (data.model == model) & (data.diagnosis == diagnosis)]
            available = part.loc[part[VALUE].notna()]
            ax.scatter(available[VALUE], available.missed_run_percentage, color='#246b8e', alpha=.7, s=55)
            ax.set_title(f'{diagnosis}: n={len(part)}, missing={int(part[VALUE].isna().sum())}')
            ax.set_xlabel(LABELS[diagnosis][0] + '\n' + LABELS[diagnosis][1], fontsize=9)
            ax.set_ylim(-5, 105)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.grid(alpha=.2)
        axes[0].set_ylabel('CV runs in which disease was missed (%)')
        fig.suptitle(title + ' — severity/duration and missed disease cases\nDevelopment only; each point is one participant (points may overlap)')
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(DEST / ('severity_errors_' + model + '.' + ext), dpi=300, bbox_inches='tight')
        plt.close(fig)
    html += '</body></html>'
    (DEST / 'severity_error_summary.html').write_text(html, encoding='utf-8')
    print(display.to_string(index=False))
    print('\nSaved figures and tables:', DEST)
    print('No models changed. Descriptive development analysis only.')


if __name__ == '__main__':
    main()

"""Describe saved development predictions; no models trained or test scores computed.
Run: .venv/bin/python expanded_analysis/analyze_classification_errors.py
Requires pandas, numpy, matplotlib. Uses expanded-gait models and threshold 0.5.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs' / 'classification_errors'
DIAGNOSES = ['Control', 'PD', 'HD', 'ALS']
MODELS = ['logistic_regression', 'mlp']
SEEDS = {42, 43, 44, 45, 46}


def main():
    OUTPUT.mkdir(exist_ok=True)
    folder = ROOT / 'outputs' / 'development_comparisons'
    predictions = pd.read_csv(folder / 'development_predictions.csv')
    split = pd.read_csv(folder / 'participant_split.csv')
    dev_ids = set(split.loc[split['split'] == 'development', 'participant_id'])
    data = predictions.loc[predictions.feature_set == 'expanded_gait_seconds'].copy()
    if set(data.participant_id) != dev_ids or len(dev_ids) != 50:
        raise ValueError('Expected only the 50 development participants.')
    if data.duplicated(['dataset', 'model', 'seed', 'participant_id']).any():
        raise ValueError('Duplicate prediction within a CV run.')
    assert np.isfinite(data.probability).all() and data.probability.between(0, 1).all()
    assert ((data.probability >= .5).astype(int) == data.predicted).all()
    assert set(data.diagnosis) == set(DIAGNOSES)
    assert ((data.diagnosis != 'Control').astype(int) == data.actual).all()
    data['incorrect'] = (data.actual != data.predicted).astype(int)
    run_rows, diagnosis_rows = [], []
    for (dataset, model, seed), group in data.groupby(['dataset', 'model', 'seed']):
        if len(group) != 50 or set(group.participant_id) != dev_ids:
            raise ValueError('Incomplete run.')
        tn = int(((group.actual == 0) & (group.predicted == 0)).sum())
        fp = int(((group.actual == 0) & (group.predicted == 1)).sum())
        fn = int(((group.actual == 1) & (group.predicted == 0)).sum())
        tp = int(((group.actual == 1) & (group.predicted == 1)).sum())
        run_rows.append(dict(dataset=dataset, model=model, seed=seed,
                             true_negatives=tn, false_positives=fp,
                             false_negatives=fn, true_positives=tp))
        for diagnosis in DIAGNOSES:
            part = group.loc[group.diagnosis == diagnosis]
            errors = int(part.incorrect.sum())
            diagnosis_rows.append(dict(dataset=dataset, model=model, seed=seed,
                                       diagnosis=diagnosis, participants=len(part),
                                       errors=errors, error_rate=errors / len(part),
                                       error_type='false_positive' if diagnosis == 'Control' else 'false_negative'))
    run = pd.DataFrame(run_rows)
    by_diagnosis = pd.DataFrame(diagnosis_rows)
    assert set(run.seed) == SEEDS
    for _, group in run.groupby(['dataset', 'model']):
        assert set(group.seed) == SEEDS and len(group) == 5
    run.to_csv(OUTPUT / 'confusion_counts_by_cv_run.csv', index=False)
    by_diagnosis.to_csv(OUTPUT / 'diagnosis_errors_by_cv_run.csv', index=False)
    summary = by_diagnosis.groupby(['dataset', 'model', 'diagnosis', 'error_type']).agg(
        participants=('participants', 'first'), errors_mean=('errors', 'mean'),
        errors_sd=('errors', 'std'), error_rate_mean=('error_rate', 'mean'),
        error_rate_sd=('error_rate', 'std')).reset_index()
    summary.to_csv(OUTPUT / 'diagnosis_error_summary.csv', index=False)
    people = data.groupby(['dataset', 'model', 'participant_id', 'diagnosis', 'actual']).agg(
        predictions=('seed', 'count'), times_incorrect=('incorrect', 'sum'),
        probability_mean=('probability', 'mean'), probability_sd=('probability', 'std')).reset_index()
    assert (people.predictions == 5).all()
    people['error_type'] = np.where(people.actual == 0, 'false_positive', 'false_negative')
    people.sort_values(['dataset', 'model', 'times_incorrect'], ascending=[True, True, False]).to_csv(
        OUTPUT / 'participant_error_frequency.csv', index=False)
    # Plot averages across runs, never sum repeated predictions as new people.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, model in zip(axes, MODELS):
        part = run.loc[(run.dataset == 'as_recorded') & (run.model == model)]
        fields = ['true_negatives', 'false_positives', 'false_negatives', 'true_positives']
        means = part[fields].mean().to_numpy().reshape(2, 2)
        sds = part[fields].std().to_numpy().reshape(2, 2)
        ax.imshow(means, cmap='Blues', vmin=0, vmax=37)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{means[i,j]:.1f} ± {sds[i,j]:.1f}', ha='center', va='center',
                        color='white' if means[i,j] > 20 else 'black', fontsize=13)
        ax.set_xticks([0, 1], ['Control', 'Disease'])
        ax.set_yticks([0, 1], ['Control (n=13)', 'Disease (n=37)'])
        ax.set_xlabel('Predicted group')
        ax.set_ylabel('Actual group')
        ax.set_title('Logistic regression' if model == 'logistic_regression' else 'Neural network')
    fig.suptitle('Development classification errors — expanded gait models\nMean counts ± SD across five cross-validation runs (50 participants)')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUTPUT / ('development_confusion_matrices.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, model in zip(axes, MODELS):
        part = summary.loc[(summary.dataset == 'as_recorded') & (summary.model == model)].set_index('diagnosis').loc[DIAGNOSES]
        ax.bar(np.arange(4), 100 * part.error_rate_mean, yerr=100 * part.error_rate_sd,
               capsize=4, color=['#976d36', '#246b8e', '#246b8e', '#246b8e'])
        ax.set_xticks(np.arange(4), [f'{d}\n(n={int(part.loc[d,"participants"])})' for d in DIAGNOSES])
        ax.set_title('Logistic regression' if model == 'logistic_regression' else 'Neural network')
        ax.set_ylim(0, 100)
        ax.set_ylabel('Incorrect classifications (%)')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Development errors by diagnosis — expanded gait models\nControls: false positives; PD, HD and ALS: missed disease cases')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUTPUT / ('development_errors_by_diagnosis.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    note = (
        'Exploratory development error analysis only; not final test performance. '
        'Uses saved out-of-fold predictions from expanded_gait_seconds (28 features) at threshold 0.5. '
        'Both models and data versions are in the CSV files; figures show as_recorded data. '
        'Each of the same 50 participants is predicted once per CV run, in five runs. '
        'Figures average errors across runs; repeated predictions are not additional participants. '
        'Error bars are SD across the five runs, not confidence intervals. Fractional confusion counts '
        'are averages, not fractional people. Disease-group errors are false negatives; control errors '
        'are false positives. Diagnostic subgroups are small: report denominators and avoid claims of '
        'reliable disease-specific performance. No tuning, feature selection, test evaluation, or '
        'changes to source data are performed. Participant error frequency is descriptive and must '
        'not be used to remove difficult cases to improve scores.'
    )
    (OUTPUT / 'error_analysis_notes.txt').write_text(note, encoding='utf-8')
    print(summary.loc[summary.dataset == 'as_recorded', ['model', 'diagnosis', 'participants', 'errors_mean', 'errors_sd']].round(2).to_string(index=False))
    print('\nSaved figures and tables:', OUTPUT)
    print('Development only. Repeated predictions do not increase the sample size.')


if __name__ == '__main__':
    main()

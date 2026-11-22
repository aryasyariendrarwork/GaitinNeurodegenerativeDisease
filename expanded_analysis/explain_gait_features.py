"""Development-only permutation importance; run beside compare_models.py.
Requires numpy, pandas, scikit-learn 1.6.1 and matplotlib.
Test participants are never fitted or scored. No feature selection is performed.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from compare_models import make_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
RESULT = OUT / 'feature_importance'
PERMUTATIONS = 10
SEEDS = [42, 43, 44, 45, 46]


def main():
    RESULT.mkdir(exist_ok=True)
    split = pd.read_csv(OUT / 'development_comparisons' / 'participant_split.csv')
    folds = pd.read_csv(OUT / 'development_comparisons' / 'validation_folds.csv')
    columns = json.loads((OUT / 'feature_sets.json').read_text())['expanded_gait_seconds']
    development_ids = split.loc[split['split'] == 'development', 'participant_id'].tolist()
    assert len(development_ids) == 50 and len(set(development_ids)) == 50
    targets = [('individual', c, [c]) for c in columns]
    # Shuffle related columns together to preserve their internal relationships.
    for name, prefixes in [('Stride duration', ['left_stride_', 'right_stride_']),
                           ('Swing time', ['left_swing_', 'right_swing_']),
                           ('Stance time', ['left_stance_', 'right_stance_']),
                           ('Double-support time', ['double_support_'])]:
        targets.append(('group', name, [c for c in columns if any(c.startswith(p) for p in prefixes)]))
    rows = []
    warning_count = 0
    for dataset, filename in [('as_recorded', 'model_data_as_recorded_63.csv'),
                              ('double_support_sensitivity', 'model_data_double_support_sensitivity_63.csv')]:
        source = pd.read_csv(OUT / filename).set_index('participant_id')
        assert source.index.is_unique
        dev = source.loc[development_ids]
        X = dev[columns]
        y = dev.disease.to_numpy(dtype=int)
        for model_name in ['logistic_regression', 'mlp']:
            for seed in SEEDS:
                assignment = folds.loc[folds.seed == seed].set_index('participant_id')['fold']
                assert assignment.index.is_unique and set(assignment.index) == set(development_ids)
                membership = assignment.loc[development_ids].to_numpy()
                baseline = np.full(50, np.nan)
                shuffled = np.full((len(targets), PERMUTATIONS, 50), np.nan)
                for fold in range(1, 6):
                    training = np.flatnonzero(membership != fold)
                    validation = np.flatnonzero(membership == fold)
                    model = make_model(columns, model_name)
                    with warnings.catch_warnings(record=True) as observed:
                        warnings.simplefilter('always', ConvergenceWarning)
                        model.fit(X.iloc[training], y[training])
                    warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in observed)
                    positive = list(model.classes_).index(1)
                    valid_X = X.iloc[validation]
                    baseline[validation] = model.predict_proba(valid_X)[:, positive]
                    # Same permutations for all targets/models/data versions within a fold.
                    rng = np.random.default_rng(seed * 100 + fold)
                    orders = [rng.permutation(len(validation)) for _ in range(PERMUTATIONS)]
                    for target_index, (_, _, selected) in enumerate(targets):
                        batch = []
                        for order in orders:
                            changed = valid_X.copy()
                            changed.loc[:, selected] = valid_X.iloc[order][selected].to_numpy()
                            batch.append(changed)
                        probabilities = model.predict_proba(pd.concat(batch, ignore_index=True))[:, positive]
                        shuffled[target_index, :, validation] = probabilities.reshape(PERMUTATIONS, len(validation)).T
                assert np.isfinite(baseline).all() and np.isfinite(shuffled).all()
                reference_auc = roc_auc_score(y, baseline)
                for i, (kind, name, _) in enumerate(targets):
                    for repeat in range(PERMUTATIONS):
                        rows.append(dict(dataset=dataset, model=model_name, seed=seed,
                                         kind=kind, measurement=name, permutation=repeat + 1,
                                         baseline_auroc=reference_auc,
                                         auroc_decrease=reference_auc - roc_auc_score(y, shuffled[i, repeat])))
                print('Completed:', dataset, model_name, 'seed', seed, flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(RESULT / 'permutation_importance_details.csv', index=False)
    # First average permutation randomness within each CV run, then summarize runs.
    per_run = raw.groupby(['dataset', 'model', 'kind', 'measurement', 'seed'], as_index=False)['auroc_decrease'].mean()
    per_run.to_csv(RESULT / 'importance_by_cv_run.csv', index=False)
    summary = per_run.groupby(['dataset', 'model', 'kind', 'measurement'])['auroc_decrease'].agg(['mean', 'std']).reset_index()
    summary.to_csv(RESULT / 'feature_importance_summary.csv', index=False)
    # Verify refits reproduce the earlier AUROC results before making figures.
    earlier = pd.read_csv(OUT / 'development_comparisons' / 'development_metrics_by_repeat.csv')
    for (dataset, model, seed), part in raw.groupby(['dataset', 'model', 'seed']):
        expected = earlier.loc[(earlier.dataset == dataset) & (earlier.model == model) &
                               (earlier.seed == seed) & (earlier.feature_set == 'expanded_gait_seconds'), 'auroc'].iloc[0]
        if not np.isclose(part.baseline_auroc.iloc[0], expected, atol=1e-10):
            raise ValueError('Refitted AUROC differs from previous run; investigate before using figures.')
    for kind in ['group', 'individual']:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5 if kind == 'group' else 7))
        for ax, model in zip(axes, ['logistic_regression', 'mlp']):
            view = summary.loc[(summary.dataset == 'as_recorded') & (summary.model == model) & (summary.kind == kind)].sort_values('mean')
            if kind == 'individual':
                view = view.tail(12)
            labels = view.measurement.str.replace('_sec', '', regex=False).str.replace('_', ' ', regex=False)
            ax.barh(labels, view['mean'], xerr=view['std'], color='#246b8e', capsize=3)
            ax.axvline(0, color='black', linewidth=.7)
            ax.set_title('Logistic regression' if model == 'logistic_regression' else 'Neural network')
            ax.set_xlabel('Decrease in AUROC after shuffling')
            ax.grid(axis='x', alpha=.2)
        fig.suptitle('Gait measurement importance — development cross-validation')
        fig.tight_layout()
        for extension in ['png', 'pdf']:
            fig.savefig(RESULT / ('gait_' + kind + '_importance.' + extension), dpi=300, bbox_inches='tight')
        plt.close(fig)
    note = (
        'Development participants only (n=50); same five CV runs and models as compare_models.py. '
        'Within each validation fold, shuffle one column or a gait group jointly, without retraining. '
        'Importance is baseline pooled out-of-fold AUROC minus shuffled pooled out-of-fold AUROC. '
        'Ten permutations are averaged per CV run. Error bars show SD across five CV-run averages, '
        'not confidence intervals or variation across independent cohorts. Figures use as-recorded data; '
        'CSV includes double-support sensitivity analysis. Individual plot shows the top 12 of 28 '
        'measurements separately for each model. SD = standard deviation; IQR = interquartile range. '
        'Higher importance means greater reliance by this model, not causation or diagnostic validity. '
        'Correlated measurements can share or mask importance; grouped results complement individual results. '
        'Negative values mean shuffling improved AUROC in these evaluations. '
        'No test evaluation or automated feature selection was performed. '
        'Convergence warnings: ' + str(warning_count)
    )
    (RESULT / 'figure_methods_and_cautions.txt').write_text(note, encoding='utf-8')
    print('\nConvergence warnings:', warning_count)
    print('Saved figures and tables:', RESULT)
    print('Next: open gait_group_importance.png. These are development results only.')


if __name__ == '__main__':
    main()

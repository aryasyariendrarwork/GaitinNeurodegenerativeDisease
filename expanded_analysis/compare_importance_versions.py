"""Compare saved permutation importance across double-support data versions.
Run: .venv/bin/python expanded_analysis/compare_importance_versions.py
No training or test evaluation. Requires pandas, numpy, matplotlib.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
DEST = OUT / 'importance_stability'
VERSIONS = ['as_recorded', 'double_support_sensitivity']
MODELS = ['logistic_regression', 'mlp']
GROUPS = ['Stance time', 'Stride duration', 'Swing time', 'Double-support time']


def main():
    DEST.mkdir(exist_ok=True)
    data = pd.read_csv(OUT / 'feature_importance' / 'feature_importance_summary.csv')
    keys = ['model', 'kind', 'measurement']
    if data.duplicated(['dataset'] + keys).any():
        raise ValueError('Duplicate importance summary rows.')
    assert set(data.dataset) == set(VERSIONS)
    assert set(data.model) == set(MODELS)
    first = data.loc[data.dataset == VERSIONS[0]].drop(columns='dataset').rename(columns={'mean': 'as_recorded_mean', 'std': 'as_recorded_sd'})
    second = data.loc[data.dataset == VERSIONS[1]].drop(columns='dataset').rename(columns={'mean': 'sensitivity_mean', 'std': 'sensitivity_sd'})
    comparison = first.merge(second, on=keys, how='outer', validate='one_to_one', indicator=True)
    assert (comparison['_merge'] == 'both').all()
    comparison = comparison.drop(columns='_merge')
    comparison['importance_change'] = comparison.sensitivity_mean - comparison.as_recorded_mean
    for prefix in ['as_recorded', 'sensitivity']:
        comparison[prefix + '_rank'] = comparison.groupby(['model', 'kind'])[prefix + '_mean'].rank(ascending=False, method='min')
    comparison.to_csv(DEST / 'importance_version_comparison.csv', index=False)
    # Common x scale makes importance magnitudes comparable across both models.
    grouped = comparison.loc[comparison.kind == 'group']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for ax, model in zip(axes, MODELS):
        part = grouped.loc[grouped.model == model].set_index('measurement').loc[GROUPS]
        y = np.arange(len(GROUPS))
        ax.barh(y - .18, part.as_recorded_mean, height=.34, xerr=part.as_recorded_sd,
                color='#246b8e', capsize=3, label='As recorded')
        ax.barh(y + .18, part.sensitivity_mean, height=.34, xerr=part.sensitivity_sd,
                color='#b17e3d', capsize=3, label='Flagged double-support values omitted')
        ax.set_yticks(y, GROUPS)
        ax.invert_yaxis()
        ax.axvline(0, color='black', linewidth=.7)
        ax.set_xlabel('Decrease in AUROC after shuffling')
        ax.set_title('Logistic regression' if model == 'logistic_regression' else 'Neural network')
        ax.grid(axis='x', alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9)
    fig.suptitle('Gait importance across double-support data versions\nDevelopment cross-validation; mean ± SD across five runs')
    fig.tight_layout(rect=[0, .10, 1, 1])
    for ext in ['png', 'pdf']:
        fig.savefig(DEST / ('importance_data_versions.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    display = grouped[['model', 'measurement', 'as_recorded_mean', 'as_recorded_sd',
                       'sensitivity_mean', 'sensitivity_sd', 'as_recorded_rank', 'sensitivity_rank']].round(3)
    note = (
        'Development analysis only; uses the saved expanded-gait permutation-importance results. '
        'Both data versions exclude hunt20 and use identical participant splits, folds and model settings. '
        'The sensitivity version recomputed double-support summaries after omitting measurements '
        'with negative seconds or percentages outside 0–100, retaining other gait summaries unchanged. '
        'Flags are not proof of recording error; source definitions and algorithms need review. '
        'Models were refitted separately for each version in the earlier importance script. '
        'Consequently, importance can change for stance, stride and swing even though their input '
        'values were unchanged. Importance measures model reliance, not causation. '
        'Bars show mean importance; error bars are SD across five CV-run averages, not confidence '
        'intervals. Correlated features can share importance; groups contain different numbers of '
        'features (8 each for stride, stance and swing; 4 for double support). '
        'Do not select the data-handling rule based on better scores or preferred rankings. '
        'These comparisons cannot establish stability in an independent population.'
    )
    html = '<html><head><meta charset="utf-8"><style>body{font-family:Arial;padding:24px}td,th{padding:9px;border:1px solid #ccc}table{border-collapse:collapse}</style></head><body><h2>Feature-importance sensitivity comparison</h2><p>' + note + '</p>' + display.to_html(index=False) + '</body></html>'
    (DEST / 'importance_stability_summary.html').write_text(html, encoding='utf-8')
    (DEST / 'interpretation_notes.txt').write_text(note, encoding='utf-8')
    print(display.to_string(index=False))
    print('\nSaved:', DEST)
    print('No models retrained; no test predictions evaluated.')


if __name__ == '__main__':
    main()

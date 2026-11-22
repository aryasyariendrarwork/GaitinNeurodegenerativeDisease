"""Development-only comparisons. Run from project root:
.venv/bin/python expanded_analysis/compare_models.py
Requires numpy, pandas, scikit-learn 1.6.1.
Uses original participant order to reproduce Trecey's seed-42 80:20 split.
Previously examined test results must still be disclosed in the manuscript.
"""
from pathlib import Path
import json
import warnings
import hashlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'outputs'
RESULTS = INPUT / 'development_comparisons'
SEEDS = [42, 43, 44, 45, 46]
THRESHOLD = 0.5


def make_model(columns, model_name):
    """Preprocessing is fitted separately inside each training fold."""
    numeric = [c for c in columns if c != 'recorded_gender']
    categorical = [c for c in columns if c == 'recorded_gender']
    transformations = []
    if numeric:
        transformations.append(('numeric', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ]), numeric))
    if categorical:
        transformations.append(('categorical', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore',
                                     sparse_output=False, drop='if_binary')),
        ]), categorical))
    preprocess = ColumnTransformer(transformations, remainder='drop')
    if model_name == 'logistic_regression':
        classifier = LogisticRegression(C=1.0, penalty='l2',
                                        class_weight='balanced',
                                        max_iter=2000, random_state=42)
    elif model_name == 'mlp':
        classifier = MLPClassifier(hidden_layer_sizes=(32, 16),
                                   activation='relu', solver='adam',
                                   alpha=0.001, max_iter=5000,
                                   random_state=42)
    else:
        raise ValueError(model_name)
    return Pipeline([('preprocess', preprocess), ('classifier', classifier)])


def score_predictions(y, probability):
    predicted = (probability >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(auroc=roc_auc_score(y, probability),
                average_precision=average_precision_score(y, probability),
                balanced_accuracy=balanced_accuracy_score(y, predicted),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                true_negatives=int(tn), false_positives=int(fp),
                false_negatives=int(fn), true_positives=int(tp))


def main():
    RESULTS.mkdir(exist_ok=True)
    reference_path = ROOT / 'source_cache' / 'trecey_gait_features.csv'
    reference = pd.read_csv(reference_path)
    order = reference.loc[reference.participant_id != 'hunt20',
                          'participant_id'].tolist()
    if len(order) != 63 or len(set(order)) != 63:
        raise ValueError('Expected 63 unique reference participants.')
    feature_sets = json.loads((INPUT / 'feature_sets.json').read_text())
    feature_sets = {name: feature_sets[name] for name in
                    ['original_stride', 'expanded_gait_seconds',
                     'participant_characteristics', 'combined']}
    if [len(feature_sets[k]) for k in feature_sets] != [8, 28, 5, 33]:
        raise ValueError('Unexpected feature-set sizes.')
    forbidden = {'participant_id', 'diagnosis', 'disease', 'source_group',
                 'severity_duration_source_value', 'severity_duration_measure'}
    assert not forbidden.intersection(c for cs in feature_sets.values() for c in cs)
    datasets = {
        'as_recorded': INPUT / 'model_data_as_recorded_63.csv',
        'double_support_sensitivity':
            INPUT / 'model_data_double_support_sensitivity_63.csv',
    }
    primary = pd.read_csv(datasets['as_recorded']).set_index('participant_id')
    if not primary.index.is_unique or set(primary.index) != set(order):
        raise ValueError('Participant IDs do not match reference.')
    primary = primary.loc[order].reset_index()
    y = primary.disease.to_numpy(dtype=int)
    development_indices, test_indices = train_test_split(
        np.arange(len(primary)), test_size=0.20, stratify=y, random_state=42)
    assignments = primary[['participant_id', 'diagnosis', 'disease']].copy()
    assignments['split'] = 'development'
    assignments.loc[test_indices, 'split'] = 'previously_examined_test'
    split_path = RESULTS / 'participant_split.csv'
    if split_path.exists():
        previous = pd.read_csv(split_path)
        if not previous.equals(assignments):
            raise ValueError('Saved split differs. Investigate rather than overwrite.')
    else:
        assignments.to_csv(split_path, index=False)
    development = primary.iloc[development_indices].reset_index(drop=True)
    y_dev = development.disease.to_numpy(dtype=int)
    print('Development:', len(development), 'participants;',
          int((y_dev == 0).sum()), 'controls.', flush=True)
    print('Test:', len(test_indices), 'participants; NOT evaluated.', flush=True)
    metric_rows, prediction_rows, fold_rows = [], [], []
    for seed in SEEDS:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True,
                                     random_state=seed).split(development, y_dev))
        for fold, (_, validation) in enumerate(splits, 1):
            for i in validation:
                fold_rows.append(dict(participant_id=development.iloc[i].participant_id,
                                      seed=seed, fold=fold))
    for dataset_name, path in datasets.items():
        source = pd.read_csv(path).set_index('participant_id')
        if not source.index.is_unique or set(source.index) != set(order):
            raise ValueError(f'{dataset_name}: inconsistent participants.')
        source = source.loc[order].reset_index()
        if not source[['participant_id', 'diagnosis', 'disease']].equals(
                primary[['participant_id', 'diagnosis', 'disease']]):
            raise ValueError('Labels or order differ between data versions.')
        dev = source.iloc[development_indices].reset_index(drop=True)
        experiments = [('baseline', 'dummy_prior', feature_sets['original_stride'])]
        experiments += [(name, model, columns) for name, columns in feature_sets.items()
                        for model in ['logistic_regression', 'mlp']]
        for feature_set, model_name, columns in experiments:
            X = dev[columns]
            for seed in SEEDS:
                probabilities = np.full(len(dev), np.nan)
                folds = np.zeros(len(dev), dtype=int)
                convergence_warnings = 0
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                for fold, (training, validation) in enumerate(cv.split(X, y_dev), 1):
                    if model_name == 'dummy_prior':
                        model = DummyClassifier(strategy='prior')
                        X_fit = np.zeros((len(dev), 1))
                        train_X, valid_X = X_fit[training], X_fit[validation]
                    else:
                        model = make_model(columns, model_name)
                        train_X, valid_X = X.iloc[training], X.iloc[validation]
                    with warnings.catch_warnings(record=True) as observed:
                        warnings.simplefilter('always', ConvergenceWarning)
                        model.fit(train_X, y_dev[training])
                    convergence_warnings += sum(issubclass(w.category, ConvergenceWarning)
                                                for w in observed)
                    positive = list(model.classes_).index(1)
                    probabilities[validation] = model.predict_proba(valid_X)[:, positive]
                    folds[validation] = fold
                assert np.isfinite(probabilities).all() and (folds > 0).all()
                metrics = score_predictions(y_dev, probabilities)
                metric_rows.append(dict(dataset=dataset_name, feature_set=feature_set,
                                        model=model_name, seed=seed,
                                        evaluation='development_out_of_fold',
                                        participants=len(dev),
                                        convergence_warning_count=convergence_warnings,
                                        **metrics))
                for i, person in dev.iterrows():
                    prediction_rows.append(dict(dataset=dataset_name,
                        feature_set=feature_set, model=model_name, seed=seed,
                        fold=int(folds[i]), participant_id=person.participant_id,
                        diagnosis=person.diagnosis, actual=int(y_dev[i]),
                        probability=float(probabilities[i]),
                        predicted=int(probabilities[i] >= THRESHOLD)))
            print('Completed:', dataset_name, feature_set, model_name, flush=True)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULTS / 'development_metrics_by_repeat.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(RESULTS / 'development_predictions.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(RESULTS / 'validation_folds.csv', index=False)
    names = ['auroc', 'average_precision', 'balanced_accuracy', 'sensitivity', 'specificity']
    summary = metrics.groupby(['dataset', 'feature_set', 'model'])[names].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(RESULTS / 'development_model_comparison.csv', index=False)
    warning_total = int(metrics.convergence_warning_count.sum())
    configuration = dict(split_seed=42, test_fraction=0.20, cv_seeds=SEEDS,
        folds=5, threshold=THRESHOLD, feature_sets=feature_sets,
        preprocessing='Numeric median imputation and scaling; categorical imputation and encoding; all fitted inside training folds',
        logistic_regression='L2, C=1, balanced class weights, max_iter=2000',
        mlp='32,16 hidden units; ReLU; Adam; alpha=.001; max_iter=5000; random_state=42; no class weighting',
        tuning='None; fixed settings; exploratory development comparisons',
        uncertainty='SD across five repeated out-of-fold evaluations, not a confidence interval',
        precision_recall_metric='average_precision_score; not trapezoidal PR AUC',
        test_history='Test results were previously examined in earlier work; not evaluated by this script',
        convergence_warning_count=warning_total,
        input_sha256={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in datasets.items()})
    (RESULTS / 'analysis_configuration.json').write_text(json.dumps(configuration, indent=2))
    print('\nDEVELOPMENT RESULTS ONLY — NOT FINAL TEST PERFORMANCE')
    print(summary.round(3).to_string(index=False))
    print('\nConvergence warnings:', warning_total,
          '(investigate before manuscript use if nonzero)')
    print('Saved:', RESULTS)
    print('Repeated predictions are not independent additional participants.')

if __name__ == '__main__':
    main()

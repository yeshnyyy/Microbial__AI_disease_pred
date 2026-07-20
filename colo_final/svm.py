
import numpy as np
import pandas as pd
import os
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn import metrics

# ==========================================
# PARAMETERS
# ==========================================
abundance_file = "colo_matrix.csv"
splits_dir     = "splits"
results_dir    = "results"
model_name     = "SVM_MetAML"
random_seed    = 42

os.makedirs(results_dir, exist_ok=True)

# SVM grid — exactly as MetAML
cv_grid = [
    {'C': [1, 10, 100, 1000], 'kernel': ['linear']},
    {'C': [1, 10, 100, 1000], 'gamma': [0.001, 0.0001], 'kernel': ['rbf']}
]
cv_folds_inner = 5        # inner CV folds for GridSearchCV
cv_scoring     = 'accuracy'  # MetAML SVM default

# ==========================================
# LOAD DATA — same order as RF
# ==========================================
sample_order = pd.read_csv(f"{splits_dir}/sample_order.csv")['SampleID'].tolist()
f = pd.read_csv(abundance_file, index_col=0).loc[sample_order]
l = pd.read_csv(f"{splits_dir}/labels.csv", index_col=0).loc[sample_order]

feat     = list(f.columns)
f_values = f.values.astype(float)   # no normalization
y        = l.values.flatten().astype(int)

print(f"Samples: {len(sample_order)}, Features: {len(feat)}")
print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
print(f"Data range: min={f_values.min():.4f}  max={f_values.max():.4f}  (no normalization applied)")

# ==========================================
# LOAD SPLITS — same split_index.csv as RF
# ==========================================
splits_df  = pd.read_csv(f"{splits_dir}/split_index.csv")
runs_n     = splits_df['run'].nunique()
cv_folds   = splits_df['fold'].nunique()

print(f"\nLoaded {len(splits_df)} splits  ({runs_n} run × {cv_folds} folds)")

# ==========================================
# TRAIN & EVALUATE
# ==========================================
all_metrics = []
METRIC_COLS = ['acc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc', 'f1_max']

# print header
print(f"\n{'='*80}")
print(f"  {model_name}  |  {runs_n} run × {cv_folds} folds")
print(f"  inner_cv={cv_folds_inner}  |  scoring={cv_scoring}  |  no normalization")
print(f"{'='*80}")
print(f"{'Fold':>6} | " + "  ".join(f"{c:>10}" for c in METRIC_COLS) + f"  {'best_params'}")
print(f"{'-'*90}")

for _, row in splits_df.iterrows():
    run  = int(row['run'])
    fold = int(row['fold'])

    train_idx = np.load(f"{splits_dir}/run{run}_fold{fold}_train.npy")
    test_idx  = np.load(f"{splits_dir}/run{run}_fold{fold}_test.npy")

    X_train = f_values[train_idx]
    X_test  = f_values[test_idx]
    y_train = y[train_idx]
    y_test  = y[test_idx]

    # Inner CV for hyperparameter tuning — exactly MetAML SVM
    inner_cv = StratifiedKFold(n_splits=cv_folds_inner, shuffle=True, random_state=random_seed)
    clf = GridSearchCV(
        SVC(probability=True),
        cv_grid,
        cv=inner_cv,
        scoring=cv_scoring,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    # Best estimator chosen by GridSearchCV
    best = clf.best_estimator_
    best_params = clf.best_params_

    # Predict
    # Predict
    y_pred = best.predict(X_test)
    y_prob = best.predict_proba(X_test)[:, 1]

    prob_df = pd.DataFrame({
        'sample_idx': test_idx,
        'y_true': y_test,  # use y_test from current fold
        'y_prob': y_prob  # SVM predicted probabilities
    })
    prob_df.to_csv(f"{results_dir}/SVM_MetAML_run{run}_fold{fold}_probs.csv", index=False)

    # PR curve
    prec_curve, rec_curve, thresholds = metrics.precision_recall_curve(y_test, y_prob)
    f1_scores = (2 * prec_curve[:-1] * rec_curve[:-1] /
                 (prec_curve[:-1] + rec_curve[:-1] + 1e-10))

    fold_m = {
        'model':         model_name,
        'run':           run,
        'fold':          fold,
        'acc':           metrics.accuracy_score(y_test, y_pred),
        'f1':            metrics.f1_score(y_test, y_pred, average='binary'),
        'precision':     metrics.precision_score(y_test, y_pred, average='binary', zero_division=0),
        'recall':        metrics.recall_score(y_test, y_pred, average='binary', zero_division=0),
        'roc_auc':       metrics.roc_auc_score(y_test, y_prob),
        'pr_auc':        metrics.auc(rec_curve, prec_curve),
        'f1_max':        float(np.max(f1_scores)),
        'f1_max_thresh': float(thresholds[np.argmax(f1_scores)]),
        'best_C':        best_params.get('C'),
        'best_kernel':   best_params.get('kernel'),
        'best_gamma':    best_params.get('gamma', 'NA')
    }

    all_metrics.append(fold_m)

    # print fold row
    params_str = f"C={best_params.get('C')} kernel={best_params.get('kernel')} gamma={best_params.get('gamma','NA')}"
    print(f"{fold+1:>6} | " + "  ".join(f"{fold_m[c]:>10.4f}" for c in METRIC_COLS) + f"  {params_str}")

# ==========================================
# FINAL SUMMARY
# ==========================================
results_df = pd.DataFrame(all_metrics)

print(f"\n{'='*80}")
print(f"  FINAL SUMMARY — {model_name}  ({len(splits_df)} folds)")
print(f"{'='*80}")
print(f"  {'Metric':<15} {'Mean':>10}   {'Std':>10}   {'Min':>10}   {'Max':>10}")
print(f"  {'-'*55}")
for c in METRIC_COLS:
    arr = results_df[c].values
    print(f"  {c:<15} {arr.mean():>10.4f}   {arr.std():>10.4f}   {arr.min():>10.4f}   {arr.max():>10.4f}")
print(f"{'='*80}")

# Best params summary
print(f"\n  Best hyperparameters per fold:")
print(f"  {'Fold':<6} {'C':>8} {'kernel':>10} {'gamma':>10}")
print(f"  {'-'*35}")
for _, r in results_df.iterrows():
    print(f"  {int(r['fold'])+1:<6} {str(r['best_C']):>8} {str(r['best_kernel']):>10} {str(r['best_gamma']):>10}")

# ==========================================
# SAVE RESULTS
# ==========================================
results_df.to_csv(f"{results_dir}/{model_name}_fold_results.csv", index=False)

print(f"\nResults → {results_dir}/{model_name}_fold_results.csv")
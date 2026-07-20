import os
for f in sorted(os.listdir("results")):
    if f.endswith("_probs.csv"):
        print(f)
# #!/usr/bin/env python3
# """
# RF model faithful to MetAML architecture, modernized for Python 3.
# Key MetAML design choices preserved:
#   - NO normalization (data already normalized 0-1)
#   - No class_weight balancing
#   - Fixed 500 trees, no hyperparameter tuning
#   - Same metrics: accuracy, f1, precision, recall, auc
#   - Feature importance averaged across all folds
# """
#
# import numpy as np
# import pandas as pd
# import os
# from sklearn.ensemble import RandomForestClassifier
# from sklearn import metrics
#
# ==========================================
# # PARAMETERS
# # ==========================================
# abundance_file = "ibd_matrix.csv"
# splits_dir     = "splits"
# results_dir    = "results"
# model_name     = "RF_MetAML"
# n_trees        = 500
# random_seed    = 42
#
# os.makedirs(results_dir, exist_ok=True)
#
# # ==========================================
# # LOAD DATA — in split-defined sample order
# # ==========================================
# sample_order = pd.read_csv(f"{splits_dir}/sample_order.csv")['SampleID'].tolist()
# f = pd.read_csv(abundance_file, index_col=0).loc[sample_order]
# l = pd.read_csv(f"{splits_dir}/labels.csv", index_col=0).loc[sample_order]
#
#
# feat     = list(f.columns)
# f_values = f.values.astype(float)
# y        = l.values.flatten().astype(int)
#
# print(f"Samples: {len(sample_order)}, Features: {len(feat)}")
# print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
# print(f"Data range: min={f_values.min():.4f}  max={f_values.max():.4f}  (no normalization applied)")
#
# # ==========================================
# # LOAD SPLITS
# # ==========================================
# splits_df  = pd.read_csv(f"{splits_dir}/split_index.csv")
# runs_n     = splits_df['run'].nunique()
# cv_folds   = splits_df['fold'].nunique()
#
# print(f"\nLoaded {len(splits_df)} splits  ({runs_n} run × {cv_folds} folds)")
#
# # ==========================================
# # TRAIN & EVALUATE
# # ==========================================
# all_metrics = []
# all_fi      = np.zeros(len(feat))
#
# METRIC_COLS = ['acc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc', 'f1_max']
#
# # print header
# print(f"\n{'='*80}")
# print(f"  {model_name}  |  {runs_n} run × {cv_folds} folds")
# # print(f"  n_estimators={n_trees}  |  no normalization  |  no class_weight")
# print(f"{'='*80}")
# print(f"{'Fold':>6} | " + "  ".join(f"{c:>10}" for c in METRIC_COLS))
# print(f"{'-'*80}")
#
# for _, row in splits_df.iterrows():
#     run  = int(row['run'])
#     fold = int(row['fold'])
#
#     train_idx = np.load(f"{splits_dir}/run{run}_fold{fold}_train.npy")
#     test_idx  = np.load(f"{splits_dir}/run{run}_fold{fold}_test.npy")
#     print(f"Run{run} Fold{fold} | train_idx first 5: {train_idx[:5]} | test_idx first 5: {test_idx[:5]}") #sa,e split indexes
#
#
#
#     X_train = f_values[train_idx]
#     X_test  = f_values[test_idx]
#     y_train = y[train_idx]
#     y_test  = y[test_idx]
#
#     # Train — exactly MetAML RF params
#     clf = RandomForestClassifier(
#         n_estimators=n_trees,
#         max_depth=None,
#         min_samples_split=2,
#         n_jobs=-1,
#         random_state=random_seed
#         # No class_weight — faithful to MetAML
#     )
#     clf.fit(X_train, y_train)
#
#     # Predict
#     y_pred = clf.predict(X_test)
#     y_prob = clf.predict_proba(X_test)[:, 1]
#
#     prob_df = pd.DataFrame({
#         'sample_idx': test_idx,
#         'y_true': y_test,
#         'y_prob': y_prob
#     })
#     prob_df.to_csv(f"{results_dir}/RF_MetAML_run{run}_fold{fold}_probs.csv", index=False)
#
#     # PR curve
#     prec_curve, rec_curve, thresholds = metrics.precision_recall_curve(y_test, y_prob)
#     f1_scores = (2 * prec_curve[:-1] * rec_curve[:-1] /
#                  (prec_curve[:-1] + rec_curve[:-1] + 1e-10))
#
#     fold_m = {
#         'model':         model_name,
#         'run':           run,
#         'fold':          fold,
#         'acc':           metrics.accuracy_score(y_test, y_pred),
#         'f1':            metrics.f1_score(y_test, y_pred, average='binary'),
#         'precision':     metrics.precision_score(y_test, y_pred, average='binary', zero_division=0),
#         'recall':        metrics.recall_score(y_test, y_pred, average='binary', zero_division=0),
#         'roc_auc':       metrics.roc_auc_score(y_test, y_prob),
#         'pr_auc':        metrics.auc(rec_curve, prec_curve),
#         'f1_max':        float(np.max(f1_scores)),
#         'f1_max_thresh': float(thresholds[np.argmax(f1_scores)])
#     }
#
#     all_metrics.append(fold_m)
#     all_fi += clf.feature_importances_
#
#     # print fold row
#     print(f"{fold+1:>6} | " + "  ".join(f"{fold_m[c]:>10.4f}" for c in METRIC_COLS))
#
# # ==========================================
# # FINAL SUMMARY
# # ==========================================
# results_df = pd.DataFrame(all_metrics)
#
# print(f"\n{'='*80}")
# print(f"  FINAL SUMMARY — {model_name}  ({len(splits_df)} folds)")
# print(f"{'='*80}")
# print(f"  {'Metric':<15} {'Mean':>10}   {'Std':>10}   {'Min':>10}   {'Max':>10}")
# print(f"  {'-'*55}")
# for c in METRIC_COLS:
#     arr = results_df[c].values
#     print(f"  {c:<15} {arr.mean():>10.4f}   {arr.std():>10.4f}   {arr.min():>10.4f}   {arr.max():>10.4f}")
# print(f"{'='*80}")
#
# # ==========================================
# # SAVE RESULTS
# # ==========================================
# results_df.to_csv(f"{results_dir}/{model_name}_fold_results.csv", index=False)
#
# # Average feature importance across all folds
# all_fi /= len(splits_df)
# fi_df = pd.DataFrame({
#     'feature':    feat,
#     'importance': all_fi
# }).sort_values('importance', ascending=False)
# fi_df.to_csv(f"{results_dir}/{model_name}_feature_importance.csv", index=False)
#
# print(f"\nResults            -> {results_dir}/{model_name}_fold_results.csv")
# print(f"Feature importance -> {results_dir}/{model_name}_feature_importance.csv")
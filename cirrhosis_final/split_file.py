import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import os

# ==========================================
# PARAMETERS — same across ALL models
# ==========================================
abundance_file = "cirrhosis_matrix.csv"
labels_file    = "cirrhosis_labels.csv"
splits_dir     = "splits"
random_seed    = 42
runs_n         = 1
runs_cv_folds  = 10

os.makedirs(splits_dir, exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================
f = pd.read_csv(abundance_file, index_col=0)
l = pd.read_csv(labels_file).set_index('SampleID')['Condition'].astype(int)
common = f.index.intersection(l.index)
f = f.loc[common]
l = l.loc[common]


sample_ids = list(common)  # e.g. ['S1','S2',...,'S232']

labels_arr = l.values.flatten()

print(f"Samples: {len(common)}, Features: {f.shape[1]}")
print(f"Class distribution: {dict(zip(*np.unique(labels_arr, return_counts=True)))}")

# ==========================================
# GENERATE ALL SPLITS
# ==========================================
split_records  = []   # one row per fold → split_index.csv
sample_records = []   # one row per sample per fold → fold_sample_assignments.csv

for run in range(runs_n):
    skf = StratifiedKFold(n_splits=runs_cv_folds, shuffle=True, random_state=run)

    for fold, (train_idx, test_idx) in enumerate(skf.split(f.values, labels_arr)):

        # ── save .npy indices ──────────────────────────────────────────
        np.save(f"{splits_dir}/run{run}_fold{fold}_train.npy", train_idx)
        np.save(f"{splits_dir}/run{run}_fold{fold}_test.npy",  test_idx)

        # ── split_index row ────────────────────────────────────────────
        split_records.append({
            'run':        run,
            'fold':       fold,
            'train_size': len(train_idx),
            'test_size':  len(test_idx),
            'train_file': f"run{run}_fold{fold}_train.npy",
            'test_file':  f"run{run}_fold{fold}_test.npy"
        })

        # ── one row per TRAIN sample ───────────────────────────────────
        for idx in train_idx:
            sample_records.append({
                'run':       run,
                'fold':      fold,
                'sample_id': sample_ids[idx],
                'label':     labels_arr[idx],
                'split':     'train'
            })

        # ── one row per TEST sample ────────────────────────────────────
        for idx in test_idx:
            sample_records.append({
                'run':       run,
                'fold':      fold,
                'sample_id': sample_ids[idx],
                'label':     labels_arr[idx],
                'split':     'test'
            })

# ==========================================
# SAVE split_index.csv
# ==========================================
splits_df = pd.DataFrame(split_records)
splits_df.to_csv(f"{splits_dir}/split_index.csv", index=False)

# ==========================================
# SAVE fold_sample_assignments.csv
# One row per sample per fold — shows exactly which samples
# are in train/test for every run/fold combination
# ==========================================
samples_df = pd.DataFrame(sample_records)
samples_df.to_csv(f"{splits_dir}/fold_sample_assignments.csv", index=False)

# ==========================================
# SAVE sample_order.csv and labels.csv
# ==========================================
pd.DataFrame({'SampleID': common}).to_csv(f"{splits_dir}/sample_order.csv", index=False)
l.loc[common].to_csv(f"{splits_dir}/labels.csv")

# ==========================================
# PRINT SUMMARY
# ==========================================
print(f"\nGenerated {len(split_records)} splits  ({runs_n} runs × {runs_cv_folds} folds)")
print(f"Saved to '{splits_dir}/' folder")

print(f"\n{'='*55}")
print(f"  Files saved:")
print(f"  split_index.csv            → {len(splits_df)} rows (one per fold)")
print(f"  fold_sample_assignments.csv → {len(samples_df)} rows (one per sample per fold)")
print(f"  sample_order.csv           → {len(common)} rows")
print(f"  labels.csv                 → {len(common)} rows")
print(f"  .npy files                 → {len(split_records)*2} files")
print(f"{'='*55}")

print(f"\nSplit index (first 5 rows):")
print(splits_df.head(5).to_string(index=False))

print(f"\nFold sample assignments (first 10 rows):")
print(samples_df.head(10).to_string(index=False))

# ── verify stratification ──────────────────────────────────────────────
print(f"\nStratification check (run=0):")
print(f"  {'Fold':<6} {'Train_0':>8} {'Train_1':>8} {'Test_0':>8} {'Test_1':>8}")
for fold in range(runs_cv_folds):
    sub = samples_df[(samples_df['run']==0) & (samples_df['fold']==fold)]
    tr  = sub[sub['split']=='train']['label'].value_counts().sort_index()
    te  = sub[sub['split']=='test']['label'].value_counts().sort_index()
    print(f"  {fold:<6} {tr.get(0,0):>8} {tr.get(1,0):>8} {te.get(0,0):>8} {te.get(1,0):>8}")




import pandas as pd
import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
import copy
import os
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, precision_recall_curve, auc)

# ----------------------------
# Reproducibility
# ----------------------------
torch.manual_seed(42)
np.random.seed(42)

# ----------------------------
# Parameters
# ----------------------------
splits_dir  = "splits"
results_dir = "results"
model_name  = "MLP"
os.makedirs(results_dir, exist_ok=True)

# ----------------------------
# Load Data
# ----------------------------
sample_order = pd.read_csv(f"{splits_dir}/sample_order.csv")['SampleID'].tolist()
f = pd.read_csv("obesity_matrix.csv", index_col=0).loc[sample_order]
l = pd.read_csv(f"{splits_dir}/labels.csv", index_col=0).loc[sample_order]

X = f.values.astype(np.float32)
y = l.values.flatten().astype(np.int64)   # keep as numpy

print(f"Samples: {len(sample_order)}, Features: {X.shape[1]}")
print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

# ----------------------------
# Dataset
# ----------------------------
class MicrobiomeDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = MicrobiomeDataset(X, y)  # create once

# ----------------------------
# MLP Model
# ----------------------------
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)

# ----------------------------
# Fold loop
# ----------------------------
splits_df   = pd.read_csv(f"{splits_dir}/split_index.csv")
fold_metrics = []
METRIC_COLS  = ['acc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc', 'f1_max']

print(f"\nLoaded {len(splits_df)} splits")

for _, row in splits_df.iterrows():
    run  = int(row['run'])
    fold = int(row['fold'])

    train_idx = np.load(f"{splits_dir}/run{run}_fold{fold}_train.npy")
    test_idx  = np.load(f"{splits_dir}/run{run}_fold{fold}_test.npy")
    #print(f"Run{run} Fold{fold} | train_idx first 5: {train_idx[:5]} | test_idx first 5: {test_idx[:5]}")

    # val split from train (for early stopping only)
    y_all_train = y[train_idx]   # numpy, safe for stratify
    train_sub_idx, val_sub_idx = train_test_split(
        train_idx,
        test_size=0.15,
        stratify=y_all_train,
        random_state=42
    )

    train_loader = DataLoader(Subset(dataset, train_sub_idx), batch_size=16, shuffle=True)
    val_loader   = DataLoader(Subset(dataset, val_sub_idx),   batch_size=16, shuffle=False)
    test_loader  = DataLoader(Subset(dataset, test_idx),      batch_size=16, shuffle=False)

    # model, loss, optimizer — fresh each fold
    model     = MLP(input_dim=X.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)

    # early stopping
    epochs        = 100
    best_val_loss = float('inf')
    patience      = 15
    counter       = 0
    best_state    = None

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x).squeeze(1), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                val_loss += criterion(model(batch_x).squeeze(1), batch_y).item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = copy.deepcopy(model.state_dict())
            counter       = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_state)

    # evaluate on test set
    # After training, evaluate on test set
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            outputs = model(batch_x)
            probs = torch.sigmoid(outputs).squeeze(1)
            all_probs.extend(probs.numpy())
            all_labels.extend(batch_y.numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = (all_probs > 0.5).astype(int)  # fixed 0.5, same as RF


    prob_df = pd.DataFrame({
        'sample_idx': test_idx,
        'y_true': all_labels,
        'y_prob': all_probs
    })
    prob_df.to_csv(f"{results_dir}/MLP_run{run}_fold{fold}_probs.csv", index=False)


    # PR curve
    prec_curve, rec_curve, thresholds = precision_recall_curve(all_labels, all_probs)
    f1_scores = (2 * prec_curve[:-1] * rec_curve[:-1] /
                 (prec_curve[:-1] + rec_curve[:-1] + 1e-10))

    # Metrics dict — identical structure to RF
    fold_m = {
        'model': 'CNN1D',
        'run': run,
        'fold': fold,
        'acc': accuracy_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds, average='binary'),
        'precision': precision_score(all_labels, all_preds, average='binary', zero_division=0),
        'recall': recall_score(all_labels, all_preds, average='binary', zero_division=0),
        'roc_auc': roc_auc_score(all_labels, all_probs),
        'pr_auc': auc(rec_curve, prec_curve),
        'f1_max': float(np.max(f1_scores)),
        'f1_max_thresh': float(thresholds[np.argmax(f1_scores)])
    }
    fold_metrics.append(fold_m)
# ---------------------------
# Average metrics across folds
# ---------------------------
metric_cols = ['acc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc', 'f1_max']
print(f"\n{'=' * 20} Average 10-Fold Metrics {'=' * 20}")
for c in metric_cols:
    arr = np.array([fm[c] for fm in fold_metrics])
    print(f"{c:<10} Mean: {arr.mean():.4f}  Std: {arr.std():.4f}  Min: {arr.min():.4f}  Max: {arr.max():.4f}")
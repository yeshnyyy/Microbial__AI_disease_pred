import pandas as pd
import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
import copy
import os
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.model_selection import train_test_split
import scipy.sparse as sp
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, precision_recall_curve, auc)

torch.manual_seed(42)
np.random.seed(42)

# ----------------------------
# Parameters
# ----------------------------
splits_dir  = "splits"
results_dir = "results"
model_name  = "TwoBranchGCN"
os.makedirs(results_dir, exist_ok=True)

# ----------------------------
# Load Data
# ----------------------------
sample_order = pd.read_csv(f"{splits_dir}/sample_order.csv")['SampleID'].tolist()
features_df  = pd.read_csv("obesity_matrix.csv", index_col=0).loc[sample_order].astype(np.float32)
labels_df    = pd.read_csv(f"{splits_dir}/labels.csv", index_col=0).loc[sample_order].astype(np.float32)

y = labels_df["Condition"].values.astype(np.int64)  # keep as numpy



print(f"Samples: {len(sample_order)}, Features: {features_df.shape[1]}")
print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

# ----------------------------
# Load adjacency matrix
# ----------------------------
adj      = np.load("p_obesity_adj_matrix.npy")  # same adjacency as GCN
adj_coo  = sp.coo_matrix(adj)
edge_index = torch.tensor(
    np.vstack((adj_coo.row, adj_coo.col)), dtype=torch.long
)

# ----------------------------
# Load correlation matrix
# ----------------------------
corr_df    = pd.read_csv("obesity_correlation_matrix.csv", index_col=0)
corr_tensor = torch.tensor(corr_df.values, dtype=torch.float32)

# ----------------------------
# Create PyG dataset
# ----------------------------
dataset = []
for i in range(len(features_df)):
    x = torch.tensor(features_df.iloc[i].values, dtype=torch.float32).unsqueeze(1)
    y_val = torch.tensor([labels_df.iloc[i]["Condition"]], dtype=torch.float32)
    dataset.append(Data(x=x, edge_index=edge_index, y=y_val))

# ----------------------------
# TwoBranchGCN Model
# ----------------------------
class TwoBranchGCN(nn.Module):
    def __init__(self, gcn_hidden=64, corr_hidden=64):
        super().__init__()
        # GCN branch
        self.conv1 = GCNConv(1, gcn_hidden)
        self.conv2 = GCNConv(gcn_hidden, gcn_hidden)
        self.lin_gcn = nn.Linear(gcn_hidden, 32)

        # Correlation branch
        self.lin_corr1 = nn.Linear(corr_tensor.numel(), corr_hidden)
        self.lin_corr2 = nn.Linear(corr_hidden, 32)

        # Final classifier
        self.classifier = nn.Linear(32+32, 1)
        self.dropout    = nn.Dropout(0.3)

    def forward(self, x, edge_index, batch):
        # --- GCN branch ---
        gcn_x = F.relu(self.conv1(x, edge_index))
        gcn_x = self.dropout(gcn_x)
        gcn_x = F.relu(self.conv2(gcn_x, edge_index))
        gcn_x = self.dropout(gcn_x)
        gcn_x = global_mean_pool(gcn_x, batch)
        gcn_x = F.relu(self.lin_gcn(gcn_x))
        gcn_x = self.dropout(gcn_x)

        # --- Correlation branch ---
        corr_x = corr_tensor.flatten()
        corr_x = F.relu(self.lin_corr1(corr_x))
        corr_x = F.relu(self.lin_corr2(corr_x))
        corr_x = corr_x.unsqueeze(0).repeat(gcn_x.size(0), 1)

        # --- Combine ---
        combined = torch.cat([gcn_x, corr_x], dim=1)
        return self.classifier(combined).view(-1)

# ----------------------------
# Evaluate function
# ----------------------------
def evaluate(model, loader, criterion):
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            out  = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(out, batch.y.float().view(-1))  # FIXED: added .float()
            total_loss += loss.item()
            probs = torch.sigmoid(out)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    return total_loss / len(loader), np.array(all_probs), np.array(all_labels)

# ----------------------------
# Fold loop
# ----------------------------
splits_df    = pd.read_csv(f"{splits_dir}/split_index.csv")
fold_metrics = []
METRIC_COLS  = ['acc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc', 'f1_max']

print(f"\n{'='*80}")
print(f"  {model_name}  |  {splits_df['run'].nunique()} run × {splits_df['fold'].nunique()} folds")
print(f"{'='*80}")
print(f"{'Fold':>6} | " + "  ".join(f"{c:>10}" for c in METRIC_COLS))
print(f"{'-'*80}")

for _, row in splits_df.iterrows():
    run  = int(row['run'])
    fold = int(row['fold'])

    train_idx = np.load(f"{splits_dir}/run{run}_fold{fold}_train.npy")
    test_idx  = np.load(f"{splits_dir}/run{run}_fold{fold}_test.npy")

    y_train = y[train_idx]
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32)

    # ✅ ADDED: threshold based on class prior — fair across all models
    threshold = pos_count / (neg_count + pos_count)

    y_all_train = y[train_idx]
    train_sub_idx, val_sub_idx = train_test_split(
        train_idx, test_size=0.15, stratify=y_all_train, random_state=42
    )

    train_loader = DataLoader([dataset[i] for i in train_sub_idx], batch_size=16,  shuffle=True)
    val_loader   = DataLoader([dataset[i] for i in val_sub_idx],   batch_size=16,  shuffle=False)
    test_loader  = DataLoader([dataset[i] for i in test_idx],      batch_size=16,  shuffle=False)

    model     = TwoBranchGCN()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)

    best_val_loss = float('inf')
    patience      = 20
    counter       = 0
    best_state    = None

    for epoch in range(150):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            out  = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(out, batch.y.float().view(-1))
            loss.backward()
            optimizer.step()

        val_loss, _, _ = evaluate(model, val_loader, criterion)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = copy.deepcopy(model.state_dict())
            counter       = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_state)

    # evaluate on test set — fixed 0.5 threshold same as RF
    _, test_probs, test_labels = evaluate(model, test_loader, criterion)
    test_preds = (test_probs > 0.5).astype(int)

    # save probs for ensemble
    prob_df = pd.DataFrame({
        'sample_idx': test_idx,
        'y_true':     test_labels,
        'y_prob':     test_probs
    })
    prob_df.to_csv(f"{results_dir}/TwoBranchGCN_run{run}_fold{fold}_probs.csv", index=False)

    prec_curve, rec_curve, thresholds = precision_recall_curve(test_labels, test_probs)
    f1_scores = (2 * prec_curve[:-1] * rec_curve[:-1] /
                 (prec_curve[:-1] + rec_curve[:-1] + 1e-10))

    fold_m = {
        'model':         model_name,
        'run':           run,
        'fold':          fold,
        'acc':           accuracy_score(test_labels, test_preds),
        'f1':            f1_score(test_labels, test_preds, average='binary'),
        'precision':     precision_score(test_labels, test_preds, average='binary', zero_division=0),
        'recall':        recall_score(test_labels, test_preds, average='binary', zero_division=0),
        'roc_auc':       roc_auc_score(test_labels, test_probs),
        'pr_auc':        auc(rec_curve, prec_curve),
        'f1_max':        float(np.max(f1_scores)),
        'f1_max_thresh': float(thresholds[np.argmax(f1_scores)])
    }
    fold_metrics.append(fold_m)
    print(f"{fold+1:>6} | " + "  ".join(f"{fold_m[c]:>10.4f}" for c in METRIC_COLS))

results_df = pd.DataFrame(fold_metrics)
print(f"\n{'='*80}")
print(f"  FINAL SUMMARY — {model_name}  ({len(splits_df)} folds)")
print(f"{'='*80}")
print(f"  {'Metric':<15} {'Mean':>10}   {'Std':>10}   {'Min':>10}   {'Max':>10}")
print(f"  {'-'*55}")
for c in METRIC_COLS:
    arr = results_df[c].values
    print(f"  {c:<15} {arr.mean():>10.4f}   {arr.std():>10.4f}   {arr.min():>10.4f}   {arr.max():>10.4f}")
print(f"{'='*80}")
results_df.to_csv(f"{results_dir}/{model_name}_fold_results.csv", index=False)
print(f"\nResults -> {results_dir}/{model_name}_fold_results.csv")
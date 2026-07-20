import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import copy
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score,
    precision_recall_curve, auc
)
import os

# =====================================================
# Reproducibility — fix all random seeds
# =====================================================
torch.manual_seed(42)
np.random.seed(42)

splits_dir  = "splits"
results_dir = "results"
model_name  = "MicrobiomeGCN"
os.makedirs(results_dir, exist_ok=True)

# =====================================================
# 1️⃣ LOAD DATA
# =====================================================
# Load the consistent sample order used across all models
sample_order = pd.read_csv(f"{splits_dir}/sample_order.csv")['SampleID'].tolist()

# Load feature matrix and align rows to sample_order
features_df = pd.read_csv("obesity_matrix.csv", index_col=0).loc[sample_order].astype(np.float32)

# Load labels and align to same sample_order
labels_df = pd.read_csv(f"{splits_dir}/labels.csv", index_col=0).loc[sample_order].astype(np.float32)

# Keep y as a numpy array for indexing in the fold loop
# NOTE: do NOT reassign y anywhere below — it is used throughout
y = labels_df["Condition"].values.astype(np.int64)


neg_count  = (y == 0).sum()
pos_count  = (y == 1).sum()
pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32)
print(f"Class imbalance — pos_weight: {pos_weight.item():.4f}  (neg={neg_count}, pos={pos_count})")

print(f"Samples: {len(sample_order)}, Features: {features_df.shape[1]}")
print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

# Build microbe name → integer index mapping (used to construct graph edges)
microbe_names  = list(features_df.columns)
microbe_to_idx = {name: idx for idx, name in enumerate(microbe_names)}
num_nodes      = len(microbe_names)

# =====================================================
# 2️⃣ BUILD ADJACENCY FROM EDGE FILE
# =====================================================
def build_adjacency(edge_file, microbe_to_idx, pos_threshold=0.3, neg_threshold=0.1):
    """
    Reads a CSV of (Microbe1, Microbe2, Weight) edges and separates them into:
      - Positive edges  : weight >= +pos_threshold  (co-occurrence / cooperation)
      - Negative edges  : weight <= -neg_threshold  (competition / exclusion)
      - Weak edges      : dropped entirely (too noisy)

    Both directions are added (i→j and j→i) to make the graph undirected.
    Negative weights are stored as their absolute value so GCNConv can use them.
    """
    edge_df = pd.read_csv(edge_file)



    pos_edge_index, pos_edge_weight = [], []
    neg_edge_index, neg_edge_weight = [], []

    for _, row in edge_df.iterrows():
        src, tgt, w = row['Microbe1'], row['Microbe2'], row['Weight']

        # Only include edges where both microbes appear in the feature matrix
        if src in microbe_to_idx and tgt in microbe_to_idx:
            i = microbe_to_idx[src]
            j = microbe_to_idx[tgt]

            if w >= pos_threshold:
                # Strong positive correlation → positive branch
                pos_edge_index.append([i, j])
                pos_edge_index.append([j, i])   # undirected
                pos_edge_weight.append(w)
                pos_edge_weight.append(w)

            elif w <= -neg_threshold:
                # Strong negative correlation → negative branch
                neg_edge_index.append([i, j])
                neg_edge_index.append([j, i])   # undirected
                neg_edge_weight.append(abs(w))  # store magnitude, sign handled by separate branch
                neg_edge_weight.append(abs(w))

            # Weak edges (-neg_threshold < w < pos_threshold) are dropped

    # Convert to tensors — shape [2, num_edges] for edge_index
    pos_edge_index  = torch.tensor(pos_edge_index,  dtype=torch.long).t()
    pos_edge_weight = torch.tensor(pos_edge_weight, dtype=torch.float)
    neg_edge_index  = torch.tensor(neg_edge_index,  dtype=torch.long).t()
    neg_edge_weight = torch.tensor(neg_edge_weight, dtype=torch.float)

    print(f"Positive edges: {pos_edge_index.shape[1]}")
    print(f"Negative edges: {neg_edge_index.shape[1]}")

    return pos_edge_index, pos_edge_weight, neg_edge_index, neg_edge_weight


# Build the shared graph structure (same topology for every sample)
pos_edge_index, pos_edge_weight, neg_edge_index, neg_edge_weight = build_adjacency(
    "obesity_edge_list.csv", microbe_to_idx
)

# =====================================================
# 3️⃣ CREATE PyG GRAPH DATASET
# =====================================================
# Each sample becomes one graph:
#   - Nodes     = microbes (features_df columns)
#   - Node feat = that sample's abundance for each microbe, shape [num_nodes, 1]
#   - Edges     = shared correlation structure (same for all samples)
#   - Label     = binary condition (0 or 1)

graph_list = []

for i in range(len(features_df)):
    # Node feature: abundance vector for sample i, unsqueeze → [num_nodes, 1]
    x = torch.tensor(features_df.iloc[i].values, dtype=torch.float).unsqueeze(1)

    # Per-sample label as a float tensor for BCEWithLogitsLoss
    # FIX: use 'label' variable here, NOT the numpy 'y' array
    label = torch.tensor([labels_df["Condition"].iloc[i]], dtype=torch.float)

    data = Data(
        x               = x,
        pos_edge_index  = pos_edge_index,   # positive correlation edges
        pos_edge_weight = pos_edge_weight,
        neg_edge_index  = neg_edge_index,   # negative correlation edges
        neg_edge_weight = neg_edge_weight,
        y               = label             # scalar label for this sample
    )
    graph_list.append(data)   # FIX: append inside loop

# FIX: assign dataset AFTER the loop, not inside it
dataset = graph_list

# =====================================================
# 4️⃣ MODEL — MicrobiomeGCN (dual-branch GCN)
# =====================================================
class MicrobiomeGCN(nn.Module):
    """
    Dual-branch GCN that processes positive and negative edges separately.

    Positive branch : learns cooperative microbe relationships
    Negative branch : learns competitive microbe relationships

    Both branches are pooled independently then concatenated before
    the final classifier, so the model can distinguish both signal types.
    """
    def __init__(self, in_dim=1, hidden_dim=32):
        super().__init__()

        # ── Positive branch ──────────────────────────────────────────
        self.conv1_pos = GCNConv(in_dim,     hidden_dim)
        self.conv2_pos = GCNConv(hidden_dim, hidden_dim)
        self.bn1_pos   = nn.BatchNorm1d(hidden_dim)
        self.bn2_pos   = nn.BatchNorm1d(hidden_dim)

        # ── Negative branch ──────────────────────────────────────────
        self.conv1_neg = GCNConv(in_dim,     hidden_dim)
        self.conv2_neg = GCNConv(hidden_dim, hidden_dim)
        self.bn1_neg   = nn.BatchNorm1d(hidden_dim)
        self.bn2_neg   = nn.BatchNorm1d(hidden_dim)

        # ── Classifier ───────────────────────────────────────────────
        # Input is hidden_dim*2 because pos and neg pools are concatenated
        self.fc1     = nn.Linear(hidden_dim * 2, 16)
        self.fc2     = nn.Linear(16, 1)
        self.dropout = nn.Dropout(0.4)

    def forward(self, data):
        x = data.x  # [total_nodes_in_batch, 1]

        # ── Positive branch ──────────────────────────────────────────
        x_pos = self.conv1_pos(x, data.pos_edge_index, edge_weight=data.pos_edge_weight)
        x_pos = self.bn1_pos(x_pos)
        x_pos = F.relu(x_pos)
        x_pos = self.dropout(x_pos)

        x_pos = self.conv2_pos(x_pos, data.pos_edge_index, edge_weight=data.pos_edge_weight)
        x_pos = self.bn2_pos(x_pos)
        x_pos = F.relu(x_pos)
        x_pos = self.dropout(x_pos)

        # ── Negative branch ──────────────────────────────────────────
        x_neg = self.conv1_neg(x, data.neg_edge_index, edge_weight=data.neg_edge_weight)
        x_neg = self.bn1_neg(x_neg)
        x_neg = F.relu(x_neg)
        x_neg = self.dropout(x_neg)

        x_neg = self.conv2_neg(x_neg, data.neg_edge_index, edge_weight=data.neg_edge_weight)
        x_neg = self.bn2_neg(x_neg)
        x_neg = F.relu(x_neg)
        x_neg = self.dropout(x_neg)

        # ── Pool each branch separately, then concatenate ────────────
        # global_mean_pool collapses all nodes in each graph to one vector
        x_pos = global_mean_pool(x_pos, data.batch)      # [batch_size, hidden_dim]
        x_neg = global_mean_pool(x_neg, data.batch)      # [batch_size, hidden_dim]
        x     = torch.cat([x_pos, x_neg], dim=1)         # [batch_size, hidden_dim*2]

        # ── Classifier ───────────────────────────────────────────────
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x.view(-1)   # [batch_size] — raw logits for BCEWithLogitsLoss


# =====================================================
# 5️⃣ EVALUATE FUNCTION
# =====================================================
def evaluate(model, loader, criterion):
    """
    Runs inference on a DataLoader and returns:
      - average loss
      - predicted probabilities (after sigmoid)
      - true labels
    FIX: model is called with the full batch object (not separate args),
         matching MicrobiomeGCN.forward(data) signature.
    """
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            out  = model(batch)                          # FIX: pass full batch object
            loss = criterion(out, batch.y.float().view(-1))  # FIX: explicit .float()
            total_loss += loss.item()

            probs = torch.sigmoid(out)                   # convert logits → probabilities
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())

    return total_loss / len(loader), np.array(all_probs), np.array(all_labels)


# =====================================================
# 6️⃣ FOLD LOOP — Cross-validation training
# =====================================================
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

    # Load pre-saved train/test indices for this run/fold
    train_idx = np.load(f"{splits_dir}/run{run}_fold{fold}_train.npy")
    test_idx  = np.load(f"{splits_dir}/run{run}_fold{fold}_test.npy")

    # Carve out a validation set from training data for early stopping
    # Stratified so class balance is preserved in validation
    y_all_train = y[train_idx]
    train_sub_idx, val_sub_idx = train_test_split(
        train_idx,
        test_size=0.15,
        stratify=y_all_train,
        random_state=42
    )

    # Build PyG DataLoaders by indexing into the dataset list
    train_loader = DataLoader([dataset[i] for i in train_sub_idx], batch_size=16, shuffle=True)
    val_loader   = DataLoader([dataset[i] for i in val_sub_idx],   batch_size=16, shuffle=False)
    test_loader  = DataLoader([dataset[i] for i in test_idx],      batch_size=16, shuffle=False)

    # Fresh model, loss, and optimizer for each fold
    model     = MicrobiomeGCN()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)   # expects raw logits, applies sigmoid internally
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)

    # Early stopping state
    best_val_loss = float('inf')
    patience      = 20
    counter       = 0
    best_state    = None

    # ── Training loop ────────────────────────────────────────────────
    for epoch in range(150):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            out  = model(batch)                              # FIX: pass full batch object
            loss = criterion(out, batch.y.float().view(-1)) # FIX: explicit .float()
            loss.backward()
            optimizer.step()

        # Check validation loss for early stopping
        val_loss, _, _ = evaluate(model, val_loader, criterion)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = copy.deepcopy(model.state_dict())  # save best weights
            counter       = 0
        else:
            counter += 1
            if counter >= patience:
                break   # stop early if no improvement for 'patience' epochs

    # Restore the best weights found during training
    model.load_state_dict(best_state)

    # ── Test evaluation ──────────────────────────────────────────────
    # Use fixed 0.5 threshold (same as RF and CNN1D for fair comparison)
    _, test_probs, test_labels = evaluate(model, test_loader, criterion)
    test_preds = (test_probs > 0.5).astype(int)

    # Save per-sample probabilities for ensemble use later
    prob_df = pd.DataFrame({
        'sample_idx': test_idx,
        'y_true':     test_labels,
        'y_prob':     test_probs
    })
    prob_df.to_csv(f"{results_dir}//GCN_correlation_run{run}_fold{fold}_probs.csv", index=False)

    # Compute PR curve and find best F1 across all thresholds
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

# =====================================================
# 7️⃣ FINAL SUMMARY
# =====================================================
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

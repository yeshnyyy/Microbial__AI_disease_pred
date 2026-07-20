import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix,auc,precision_recall_curve
import warnings
import random
import copy

warnings.filterwarnings('ignore')

# ---------------------------
# Set random seeds for reproducibility
# ---------------------------
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ----------------------------
# Parameters
# ----------------------------
splits_dir  = "splits"
results_dir = "results"
model_name  = "CNN1D"

# ---------------------------
# Load data
# ---------------------------
sample_order = pd.read_csv("splits/sample_order.csv")['SampleID'].tolist()
f = pd.read_csv("ibd_matrix.csv", index_col=0).loc[sample_order]
l = pd.read_csv("splits/labels.csv", index_col=0).loc[sample_order]

X = f.values.astype(np.float32)
y = l.values.flatten().astype(np.int64)

# Reshape for CNN: (samples, channels=1, num_species)
X = X[:, np.newaxis, :]
input_length = X.shape[2]

# ---------------------------
# Dataset class
# ---------------------------
class MicrobiomeDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = MicrobiomeDataset(X, y)

# ---------------------------
# CNN Model
# ---------------------------
class CNN1D(nn.Module):
    def __init__(self, input_length):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=1)

        L = input_length
        L = (L + 2*1 - 5)//1 + 1
        L = L//2
        L = (L + 2*1 - 5)//1 + 1
        L = L//2

        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(L*32, 1)
        self.final_len = L

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)

# ---------------------------
# Stratified 10-Fold Cross-Validation
# ---------------------------
fold_metrics = []
METRIC_COLS = ['acc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc', 'f1_max']

splits_df = pd.read_csv("splits/split_index.csv")

print(f"\n{'=' * 80}")
print(f"  CNN1D  |  {splits_df['run'].nunique()} run × {splits_df['fold'].nunique()} folds")
print(f"{'=' * 80}")
print(f"{'Fold':>6} | " + "  ".join(f"{c:>10}" for c in METRIC_COLS))
print(f"{'-' * 80}")

for _, row in splits_df.iterrows():

    run = int(row['run'])
    fold = int(row['fold'])

    print(f"\n{'=' * 20} Fold {fold} {'=' * 20}")

    train_idx = np.load(f"splits/run{run}_fold{fold}_train.npy")
    test_idx = np.load(f"splits/run{run}_fold{fold}_test.npy")
    #print(f"Run{run} Fold{fold} | train_idx first 5: {train_idx[:5]} | test_idx first 5: {test_idx[:5]}")

    from sklearn.model_selection import train_test_split

    y_all_train = y[train_idx]
    train_sub_idx, val_sub_idx = train_test_split(
        train_idx,
        test_size=0.15,
        stratify=y_all_train,
        random_state=42
    )

    train_subset = Subset(dataset, train_sub_idx)
    val_subset = Subset(dataset, val_sub_idx)
    test_subset = Subset(dataset, test_idx)

    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=16, shuffle=False)

    y_train = y[train_sub_idx]
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    pos_weight = torch.tensor([np.sqrt(neg_count / pos_count)], dtype=torch.float32)


    model = CNN1D(input_length=input_length)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)

    epochs = 150
    best_val_loss = float('inf')
    patience = 25
    counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred.squeeze(1), batch_y.float())
            loss.backward()
            optimizer.step()

        # Validation loss for early stopping
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                out = model(batch_x)
                val_loss += criterion(out.squeeze(1), batch_y.float()).item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_state)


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
    prob_df.to_csv(f"{results_dir}/CNN1D_run{run}_fold{fold}_probs.csv", index=False)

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
    print(f"{fold + 1:>6} | " + "  ".join(f"{fold_m[c]:>10.4f}" for c in METRIC_COLS))


# ---------------------------
# Final summary — same format as RF
# ---------------------------
results_df = pd.DataFrame(fold_metrics)
print(f"\n{'='*80}")
print(f"  FINAL SUMMARY — CNN1D  ({len(splits_df)} folds)")
print(f"{'='*80}")
print(f"  {'Metric':<15} {'Mean':>10}   {'Std':>10}   {'Min':>10}   {'Max':>10}")
print(f"  {'-'*55}")
for c in METRIC_COLS:
    arr = results_df[c].values
    print(f"  {c:<15} {arr.mean():>10.4f}   {arr.std():>10.4f}   {arr.min():>10.4f}   {arr.max():>10.4f}")
print(f"{'='*80}")
results_df.to_csv(f"{results_dir}/CNN1D_fold_results.csv", index=False)
print(f"\nResults -> {results_dir}/CNN1D_fold_results.csv")
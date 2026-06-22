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
from sklearn.metrics import (roc_auc_score, roc_curve,
                             precision_recall_curve, auc, average_precision_score)
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')

# ----------------------------
# Reproducibility
# ----------------------------
torch.manual_seed(42)
np.random.seed(42)

# ----------------------------
# Device
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------------------
# Parameters
# ----------------------------
splits_dir  = "splits"
results_dir = "results_microbiomegcn_tuning"
os.makedirs(results_dir, exist_ok=True)

# ----------------------------
# Hyperparameter grid
# hidden_dim → both pos and neg branch hidden dimensions
# fc1_out    → first fully connected layer output size
# ----------------------------
LEARNING_RATES = [0.1, 0.01, 0.001]

MICROBIOMEGCN_CONFIGS = {
    "MicrobiomeGCN_Small"  : {"hidden_dim": 32,  "fc1_out": 16},
    "MicrobiomeGCN_Medium" : {"hidden_dim": 64,  "fc1_out": 16},   # ← original
    "MicrobiomeGCN_Large"  : {"hidden_dim": 128, "fc1_out": 32},
    "MicrobiomeGCN_Deep"   : {"hidden_dim": 64,  "fc1_out": 32},
}

config_colors = {
    "MicrobiomeGCN_Small"  : "#2196F3",
    "MicrobiomeGCN_Medium" : "#4CAF50",
    "MicrobiomeGCN_Large"  : "#FF5722",
    "MicrobiomeGCN_Deep"   : "#E91E63",
}
config_ls = {
    "MicrobiomeGCN_Small"  : "-",
    "MicrobiomeGCN_Medium" : "--",
    "MicrobiomeGCN_Large"  : "-.",
    "MicrobiomeGCN_Deep"   : ":",
}

# ----------------------------
# Load Data
# ----------------------------
sample_order = pd.read_csv(f"{splits_dir}/sample_order.csv")['SampleID'].tolist()
features_df  = pd.read_csv("cirrhosis_matrix.csv", index_col=0).loc[sample_order].astype(np.float32)
labels_df    = pd.read_csv(f"{splits_dir}/labels.csv", index_col=0).loc[sample_order].astype(np.float32)

y = labels_df["Condition"].values.astype(np.int64)

print(f"Samples: {len(sample_order)}, Features: {features_df.shape[1]}")
print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

microbe_names  = list(features_df.columns)
microbe_to_idx = {name: idx for idx, name in enumerate(microbe_names)}

# ----------------------------
# Build adjacency
# ----------------------------
def build_adjacency(edge_file, microbe_to_idx, pos_threshold=0.3, neg_threshold=0.1):
    edge_df = pd.read_csv(edge_file)
    pos_edge_index, pos_edge_weight = [], []
    neg_edge_index, neg_edge_weight = [], []

    for _, row in edge_df.iterrows():
        src, tgt, w = row['Microbe1'], row['Microbe2'], row['Weight']
        if src in microbe_to_idx and tgt in microbe_to_idx:
            i = microbe_to_idx[src]
            j = microbe_to_idx[tgt]
            if w >= pos_threshold:
                pos_edge_index.append([i, j]); pos_edge_index.append([j, i])
                pos_edge_weight.append(w);     pos_edge_weight.append(w)
            elif w <= -neg_threshold:
                neg_edge_index.append([i, j]); neg_edge_index.append([j, i])
                neg_edge_weight.append(abs(w)); neg_edge_weight.append(abs(w))

    pos_edge_index  = torch.tensor(pos_edge_index,  dtype=torch.long).t().to(device)
    pos_edge_weight = torch.tensor(pos_edge_weight, dtype=torch.float).to(device)
    neg_edge_index  = torch.tensor(neg_edge_index,  dtype=torch.long).t().to(device)
    neg_edge_weight = torch.tensor(neg_edge_weight, dtype=torch.float).to(device)

    print(f"Positive edges: {pos_edge_index.shape[1]}")
    print(f"Negative edges: {neg_edge_index.shape[1]}")
    return pos_edge_index, pos_edge_weight, neg_edge_index, neg_edge_weight

pos_edge_index, pos_edge_weight, neg_edge_index, neg_edge_weight = build_adjacency(
    "cirrhosis_edge_list.csv", microbe_to_idx
)

# ----------------------------
# Create PyG dataset
# ----------------------------
dataset = []
for i in range(len(features_df)):
    x     = torch.tensor(features_df.iloc[i].values, dtype=torch.float).unsqueeze(1)
    label = torch.tensor([labels_df["Condition"].iloc[i]], dtype=torch.float)
    data  = Data(
        x               = x,
        pos_edge_index  = pos_edge_index,
        pos_edge_weight = pos_edge_weight,
        neg_edge_index  = neg_edge_index,
        neg_edge_weight = neg_edge_weight,
        y               = label
    )
    dataset.append(data)

# ----------------------------
# Flexible MicrobiomeGCN
# ----------------------------
class MicrobiomeGCN(nn.Module):
    def __init__(self, hidden_dim, fc1_out):
        super().__init__()
        # Positive branch
        self.conv1_pos = GCNConv(1, hidden_dim)
        self.conv2_pos = GCNConv(hidden_dim, hidden_dim)
        self.bn1_pos   = nn.BatchNorm1d(hidden_dim)
        self.bn2_pos   = nn.BatchNorm1d(hidden_dim)
        # Negative branch
        self.conv1_neg = GCNConv(1, hidden_dim)
        self.conv2_neg = GCNConv(hidden_dim, hidden_dim)
        self.bn1_neg   = nn.BatchNorm1d(hidden_dim)
        self.bn2_neg   = nn.BatchNorm1d(hidden_dim)
        # Classifier
        self.fc1     = nn.Linear(hidden_dim * 2, fc1_out)
        self.fc2     = nn.Linear(fc1_out, 1)
        self.dropout = nn.Dropout(0.4)

    def forward(self, data):
        x = data.x
        # Positive branch
        x_pos = F.relu(self.bn1_pos(self.conv1_pos(x, data.pos_edge_index, edge_weight=data.pos_edge_weight)))
        x_pos = self.dropout(x_pos)
        x_pos = F.relu(self.bn2_pos(self.conv2_pos(x_pos, data.pos_edge_index, edge_weight=data.pos_edge_weight)))
        x_pos = self.dropout(x_pos)
        # Negative branch
        x_neg = F.relu(self.bn1_neg(self.conv1_neg(x, data.neg_edge_index, edge_weight=data.neg_edge_weight)))
        x_neg = self.dropout(x_neg)
        x_neg = F.relu(self.bn2_neg(self.conv2_neg(x_neg, data.neg_edge_index, edge_weight=data.neg_edge_weight)))
        x_neg = self.dropout(x_neg)
        # Pool and combine
        x_pos = global_mean_pool(x_pos, data.batch)
        x_neg = global_mean_pool(x_neg, data.batch)
        x     = torch.cat([x_pos, x_neg], dim=1)
        x     = F.relu(self.fc1(x))
        x     = self.dropout(x)
        return self.fc2(x).view(-1)

# ----------------------------
# Evaluate function
# ----------------------------
def evaluate(model, loader, criterion):
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out   = model(batch)
            loss  = criterion(out, batch.y.float().view(-1))
            total_loss += loss.item()
            all_probs.extend(torch.sigmoid(out).cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    return total_loss / len(loader), np.array(all_probs), np.array(all_labels)

# ----------------------------
# Train one fold
# ----------------------------
def train_fold(train_idx, test_idx, cfg, lr):
    y_train = y[train_idx]
    train_sub, val_sub = train_test_split(
        train_idx, test_size=0.15, stratify=y_train, random_state=42
    )
    train_loader = DataLoader([dataset[i] for i in train_sub], batch_size=16, shuffle=True)
    val_loader   = DataLoader([dataset[i] for i in val_sub],   batch_size=16, shuffle=False)
    test_loader  = DataLoader([dataset[i] for i in test_idx],  batch_size=16, shuffle=False)

    model     = MicrobiomeGCN(cfg["hidden_dim"], cfg["fc1_out"]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    best_val      = float('inf')
    patience      = 20
    counter       = 0
    best_state    = None
    stopped_epoch = 0

    for epoch in range(150):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out  = model(batch)
            loss = criterion(out, batch.y.float().view(-1))
            loss.backward()
            optimizer.step()

        val_loss, _, _ = evaluate(model, val_loader, criterion)
        if val_loss < best_val:
            best_val      = val_loss
            best_state    = copy.deepcopy(model.state_dict())
            counter       = 0
        else:
            counter += 1
            if counter >= patience:
                stopped_epoch = epoch + 1
                break

    model.load_state_dict(best_state)
    _, probs, labels = evaluate(model, test_loader, criterion)
    return np.array(labels), np.array(probs), stopped_epoch

# ----------------------------
# Helpers
# ----------------------------
def smooth(arr, sigma=3):
    return gaussian_filter1d(arr, sigma=sigma)

def compute_fmax(y_true, y_prob):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return float(np.max(f1))

def compute_macro_metrics(fold_results, n_grid=200):
    mean_fpr = np.linspace(0, 1, n_grid)
    mean_rec = np.linspace(0, 1, n_grid)
    tprs, precs, roc_s, ap_s, fm_s = [], [], [], [], []

    for y_true, y_prob, _ in fold_results:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ti = np.interp(mean_fpr, fpr, tpr); ti[0] = 0.0
        tprs.append(ti)
        roc_s.append(auc(fpr, tpr))
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        idx = np.argsort(rec)
        precs.append(np.interp(mean_rec, rec[idx], prec[idx]))
        ap_s.append(average_precision_score(y_true, y_prob))
        fm_s.append(compute_fmax(y_true, y_prob))

    mt = np.mean(tprs, axis=0); mt[-1] = 1.0
    mp = np.mean(precs, axis=0)
    return {
        "mean_fpr"  : mean_fpr, "mean_tpr"  : mt,
        "mean_rec"  : mean_rec, "mean_prec" : mp,
        "macro_roc" : float(np.mean(roc_s)), "std_roc"  : float(np.std(roc_s)),
        "macro_ap"  : float(np.mean(ap_s)),  "std_ap"   : float(np.std(ap_s)),
        "macro_fmax": float(np.mean(fm_s)),  "std_fmax" : float(np.std(fm_s)),
        "baseline"  : float(np.mean([yt.mean() for yt, _, _ in fold_results])),
    }

# ----------------------------
# Main loop
# ----------------------------
splits_df    = pd.read_csv(f"{splits_dir}/split_index.csv")
all_results  = {cfg: {} for cfg in MICROBIOMEGCN_CONFIGS}
summary_rows = []

total = len(MICROBIOMEGCN_CONFIGS) * len(LEARNING_RATES)
done  = 0

for config_name, cfg in MICROBIOMEGCN_CONFIGS.items():
    for lr in LEARNING_RATES:
        done += 1
        tag = f"{config_name}_lr{lr}"
        print(f"\n[{done}/{total}]  {tag}  hidden_dim={cfg['hidden_dim']}  fc1_out={cfg['fc1_out']}")

        fold_results = []
        for _, row in splits_df.iterrows():
            run       = int(row['run'])
            fold      = int(row['fold'])
            train_idx = np.load(f"{splits_dir}/run{run}_fold{fold}_train.npy")
            test_idx  = np.load(f"{splits_dir}/run{run}_fold{fold}_test.npy")

            y_true, y_prob, stopped = train_fold(train_idx, test_idx, cfg, lr)
            fold_results.append((y_true, y_prob, stopped))

            pd.DataFrame({'y_true': y_true, 'y_prob': y_prob}).to_csv(
                f"{results_dir}/{tag}_run{run}_fold{fold}_probs.csv", index=False)
            print(f"  fold {fold} | roc={roc_auc_score(y_true, y_prob):.3f} | stopped @ epoch {stopped}")

        m = compute_macro_metrics(fold_results)
        all_results[config_name][lr] = m

        summary_rows.append({
            "config"    : config_name,
            "hidden_dim": cfg['hidden_dim'],
            "fc1_out"   : cfg['fc1_out'],
            "lr"        : lr,
            "ROC_AUC"   : f"{m['macro_roc']:.3f}±{m['std_roc']:.3f}",
            "PR_AUC"    : f"{m['macro_ap']:.3f}±{m['std_ap']:.3f}",
            "Fmax"      : f"{m['macro_fmax']:.3f}±{m['std_fmax']:.3f}",
        })
        print(f"  ROC={m['macro_roc']:.3f}  PR={m['macro_ap']:.3f}  Fmax={m['macro_fmax']:.3f}")

# Summary CSV
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(f"{results_dir}/microbiomegcn_tuning_summary.csv", index=False)
print(f"\n{'='*70}")
print(summary_df.to_string(index=False))

# ----------------------------
# PLOTS
# ----------------------------
SIGMA = 3

for lr in LEARNING_RATES:

    baseline = list(all_results.values())[0][lr]["baseline"]

    # ── ROC ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], color='#999', linestyle='--', lw=1.4,
            label='Random (AUC=0.500)', zorder=1)

    sorted_cfgs = sorted(MICROBIOMEGCN_CONFIGS.keys(),
                         key=lambda c: all_results[c][lr]['macro_roc'],
                         reverse=True)
    for cfg_name in sorted_cfgs:
        m     = all_results[cfg_name][lr]
        s_tpr = np.clip(smooth(m['mean_tpr'], SIGMA), 0, 1)
        s_tpr[0] = 0.0;  s_tpr[-1] = 1.0
        ax.plot(m['mean_fpr'], s_tpr,
                color=config_colors[cfg_name], linestyle=config_ls[cfg_name], lw=2.2,
                label=f"{cfg_name}  (AUC={m['macro_roc']:.3f}±{m['std_roc']:.3f})")

    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title(f"ROC — MicrobiomeGCN Configs  |  LR = {lr}", fontsize=13, fontweight='bold')
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False);  ax.spines['right'].set_visible(False)
    plt.tight_layout()
    path = f"{results_dir}/ROC_lr{lr}_all_microbiomegcn_configs.png"
    plt.savefig(path, dpi=180, bbox_inches='tight');  plt.show()
    print(f"  Saved → {path}")

    # ── PR ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.axhline(y=baseline, color='#999', linestyle='--', lw=1.4,
               label=f'Random (PR≈{baseline:.3f})', zorder=1)

    sorted_cfgs = sorted(MICROBIOMEGCN_CONFIGS.keys(),
                         key=lambda c: all_results[c][lr]['macro_ap'],
                         reverse=True)
    for cfg_name in sorted_cfgs:
        m      = all_results[cfg_name][lr]
        s_prec = np.clip(smooth(m['mean_prec'], SIGMA), 0, 1)
        ax.plot(m['mean_rec'], s_prec,
                color=config_colors[cfg_name], linestyle=config_ls[cfg_name], lw=2.2,
                label=(f"{cfg_name}  "
                       f"(PR-AUC={m['macro_ap']:.3f}±{m['std_ap']:.3f}, "
                       f"Fmax={m['macro_fmax']:.3f}±{m['std_fmax']:.3f})"))

    ax.set_xlabel("Recall",    fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title(f"PR — MicrobiomeGCN Configs  |  LR = {lr}", fontsize=13, fontweight='bold')
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False);  ax.spines['right'].set_visible(False)
    plt.tight_layout()
    path = f"{results_dir}/PR_lr{lr}_all_microbiomegcn_configs.png"
    plt.savefig(path, dpi=180, bbox_inches='tight');  plt.show()
    print(f"  Saved → {path}")

print(f"\n  All done. Results → {results_dir}/")
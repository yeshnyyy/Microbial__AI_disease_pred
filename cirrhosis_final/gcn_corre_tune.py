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
from sklearn.metrics import (roc_auc_score, roc_curve,
                             precision_recall_curve, auc, average_precision_score)
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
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
results_dir = "results_twobranchgcn_tuning"
os.makedirs(results_dir, exist_ok=True)

# ----------------------------
# Hyperparameter grid
# gcn_hidden → GCN branch hidden dimensions
# corr_hidden → Correlation branch hidden dimension
# ----------------------------
LEARNING_RATES = [0.1, 0.01, 0.001]

TWOBRANCHGCN_CONFIGS = {
    "TwoBranch_Small"  : {"gcn_hidden": 32,  "corr_hidden": 32},
    "TwoBranch_Medium" : {"gcn_hidden": 64,  "corr_hidden": 64},   # ← original
    "TwoBranch_Large"  : {"gcn_hidden": 128, "corr_hidden": 128},
    "TwoBranch_Deep"   : {"gcn_hidden": 64,  "corr_hidden": 128},
}

config_colors = {
    "TwoBranch_Small"  : "#2196F3",
    "TwoBranch_Medium" : "#4CAF50",
    "TwoBranch_Large"  : "#FF5722",
    "TwoBranch_Deep"   : "#E91E63",
}
config_ls = {
    "TwoBranch_Small"  : "-",
    "TwoBranch_Medium" : "--",
    "TwoBranch_Large"  : "-.",
    "TwoBranch_Deep"   : ":",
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

# ----------------------------
# Load adjacency matrix
# ----------------------------
adj       = np.load("ng_cirrho_adj_matrix.npy")
adj_coo   = sp.coo_matrix(adj)
edge_index = torch.tensor(
    np.vstack((adj_coo.row, adj_coo.col)), dtype=torch.long
).to(device)

# ----------------------------
# Load correlation matrix
# ----------------------------
corr_df     = pd.read_csv("cirr_adjacency_matrix.csv", index_col=0)
corr_tensor = torch.tensor(corr_df.values, dtype=torch.float32).to(device)

# ----------------------------
# Create PyG dataset
# ----------------------------
dataset = []
for i in range(len(features_df)):
    x     = torch.tensor(features_df.iloc[i].values, dtype=torch.float32).unsqueeze(1)
    y_val = torch.tensor([labels_df.iloc[i]["Condition"]], dtype=torch.float32)
    dataset.append(Data(x=x, edge_index=edge_index, y=y_val))

# ----------------------------
# Flexible TwoBranchGCN
# ----------------------------
class TwoBranchGCN(nn.Module):
    def __init__(self, gcn_hidden, corr_hidden):
        super().__init__()
        # GCN branch
        self.conv1    = GCNConv(1, gcn_hidden)
        self.conv2    = GCNConv(gcn_hidden, gcn_hidden)
        self.lin_gcn  = nn.Linear(gcn_hidden, 32)

        # Correlation branch
        self.lin_corr1 = nn.Linear(corr_tensor.numel(), corr_hidden)
        self.lin_corr2 = nn.Linear(corr_hidden, 32)

        # Final classifier
        self.classifier = nn.Linear(32 + 32, 1)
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
            batch = batch.to(device)
            out   = model(batch.x, batch.edge_index, batch.batch)
            loss  = criterion(out, batch.y.view(-1))
            total_loss += loss.item()
            all_probs.extend(torch.sigmoid(out).cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    return total_loss / len(loader), np.array(all_probs), np.array(all_labels)

# ----------------------------
# Train one fold → (y_true, y_prob, stopped_epoch)
# ----------------------------
def train_fold(train_idx, test_idx, cfg, lr):
    y_train = y[train_idx]
    train_sub, val_sub = train_test_split(
        train_idx, test_size=0.15, stratify=y_train, random_state=42
    )

    train_loader = DataLoader([dataset[i] for i in train_sub], batch_size=16, shuffle=True)
    val_loader   = DataLoader([dataset[i] for i in val_sub],   batch_size=16, shuffle=False)
    test_loader  = DataLoader([dataset[i] for i in test_idx],  batch_size=16, shuffle=False)

    model     = TwoBranchGCN(cfg["gcn_hidden"], cfg["corr_hidden"]).to(device)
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
            out  = model(batch.x, batch.edge_index, batch.batch)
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
all_results  = {cfg: {} for cfg in TWOBRANCHGCN_CONFIGS}
summary_rows = []

total = len(TWOBRANCHGCN_CONFIGS) * len(LEARNING_RATES)
done  = 0

for config_name, cfg in TWOBRANCHGCN_CONFIGS.items():
    for lr in LEARNING_RATES:
        done += 1
        tag = f"{config_name}_lr{lr}"
        print(f"\n[{done}/{total}]  {tag}  gcn_hidden={cfg['gcn_hidden']}  corr_hidden={cfg['corr_hidden']}")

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
            "config"     : config_name,
            "gcn_hidden" : cfg['gcn_hidden'],
            "corr_hidden": cfg['corr_hidden'],
            "lr"         : lr,
            "ROC_AUC"    : f"{m['macro_roc']:.3f}±{m['std_roc']:.3f}",
            "PR_AUC"     : f"{m['macro_ap']:.3f}±{m['std_ap']:.3f}",
            "Fmax"       : f"{m['macro_fmax']:.3f}±{m['std_fmax']:.3f}",
        })
        print(f"  ROC={m['macro_roc']:.3f}  PR={m['macro_ap']:.3f}  Fmax={m['macro_fmax']:.3f}")

# Summary CSV
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(f"{results_dir}/twobranchgcn_tuning_summary.csv", index=False)
print(f"\n{'='*70}")
print(summary_df.to_string(index=False))

# ----------------------------
# PLOTS — one ROC + one PR per learning rate
# ----------------------------
SIGMA = 3

for lr in LEARNING_RATES:

    baseline = list(all_results.values())[0][lr]["baseline"]

    # ── ROC ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], color='#999', linestyle='--', lw=1.4,
            label='Random (AUC=0.500)', zorder=1)

    sorted_cfgs = sorted(TWOBRANCHGCN_CONFIGS.keys(),
                         key=lambda c: all_results[c][lr]['macro_roc'],
                         reverse=True)

    for cfg_name in sorted_cfgs:
        m     = all_results[cfg_name][lr]
        s_tpr = np.clip(smooth(m['mean_tpr'], SIGMA), 0, 1)
        s_tpr[0] = 0.0;  s_tpr[-1] = 1.0
        ax.plot(m['mean_fpr'], s_tpr,
                color=config_colors[cfg_name],
                linestyle=config_ls[cfg_name],
                lw=2.2,
                label=f"{cfg_name}  (AUC={m['macro_roc']:.3f}±{m['std_roc']:.3f})")

    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title(f"ROC — TwoBranchGCN Configs  |  LR = {lr}",
                 fontsize=13, fontweight='bold')
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    path = f"{results_dir}/ROC_lr{lr}_all_twobranchgcn_configs.png"
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.show()
    print(f"  Saved → {path}")

    # ── PR ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.axhline(y=baseline, color='#999', linestyle='--', lw=1.4,
               label=f'Random (PR≈{baseline:.3f})', zorder=1)

    sorted_cfgs = sorted(TWOBRANCHGCN_CONFIGS.keys(),
                         key=lambda c: all_results[c][lr]['macro_ap'],
                         reverse=True)

    for cfg_name in sorted_cfgs:
        m      = all_results[cfg_name][lr]
        s_prec = np.clip(smooth(m['mean_prec'], SIGMA), 0, 1)
        ax.plot(m['mean_rec'], s_prec,
                color=config_colors[cfg_name],
                linestyle=config_ls[cfg_name],
                lw=2.2,
                label=(f"{cfg_name}  "
                       f"(PR-AUC={m['macro_ap']:.3f}±{m['std_ap']:.3f}, "
                       f"Fmax={m['macro_fmax']:.3f}±{m['std_fmax']:.3f})"))

    ax.set_xlabel("Recall",    fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title(f"PR — TwoBranchGCN Configs  |  LR = {lr}",
                 fontsize=13, fontweight='bold')
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    path = f"{results_dir}/PR_lr{lr}_all_twobranchgcn_configs.png"
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.show()
    print(f"  Saved → {path}")

print(f"\n  All done. Results → {results_dir}/")
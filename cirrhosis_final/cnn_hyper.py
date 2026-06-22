import pandas as pd
import torch
import numpy as np
import torch.nn as nn
import copy
import os
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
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
# Parameters
# ----------------------------
splits_dir  = "splits"
results_dir = "results_cnn1d_tuning"
os.makedirs(results_dir, exist_ok=True)

# ----------------------------
# Hyperparameter grid
# LR  → 3 values  (one plot per LR)
# CNN configs → 4 channel/kernel variants (one curve each)
# ----------------------------
LEARNING_RATES = [0.1, 0.01, 0.001]

# Each config: dict with conv1_out, conv2_out, kernel_size
CNN_CONFIGS = {
    "CNN_Small"  : {"conv1": 8,  "conv2": 16, "kernel": 3},
    "CNN_Medium" : {"conv1": 16, "conv2": 32, "kernel": 5},
    "CNN_Large"  : {"conv1": 32, "conv2": 64, "kernel": 5},
    "CNN_Deep"   : {"conv1": 16, "conv2": 32, "kernel": 7},
}

config_colors = {
    "CNN_Small"  : "#2196F3",
    "CNN_Medium" : "#4CAF50",
    "CNN_Large"  : "#FF5722",
    "CNN_Deep"   : "#E91E63",
}
config_ls = {
    "CNN_Small"  : "-",
    "CNN_Medium" : "--",
    "CNN_Large"  : "-.",
    "CNN_Deep"   : ":",
}

# ----------------------------
# Load Data
# ----------------------------
sample_order = pd.read_csv(f"{splits_dir}/sample_order.csv")['SampleID'].tolist()
X_raw = pd.read_csv("cirrhosis_matrix.csv", index_col=0).loc[sample_order].values.astype(np.float32)
y     = pd.read_csv(f"{splits_dir}/labels.csv", index_col=0).loc[sample_order].values.flatten().astype(np.int64)

# Reshape for CNN1D: (samples, channels=1, features)
X = X_raw[:, np.newaxis, :]
input_length = X.shape[2]

print(f"Samples: {len(sample_order)}, Features: {input_length}")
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

dataset = MicrobiomeDataset(X, y)

# ----------------------------
# Flexible CNN1D
# ----------------------------
class CNN1D(nn.Module):
    def __init__(self, input_length, conv1_out, conv2_out, kernel_size):
        super().__init__()
        pad = kernel_size // 2          # 'same'-ish padding

        self.conv1 = nn.Conv1d(1, conv1_out, kernel_size=kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(conv1_out, conv2_out, kernel_size=kernel_size, padding=pad)
        self.pool  = nn.MaxPool1d(2)
        self.drop  = nn.Dropout(0.5)

        # Compute flattened size
        L = input_length
        L = (L + 2*pad - kernel_size) // 1 + 1   # after conv1
        L = L // 2                                 # after pool1
        L = (L + 2*pad - kernel_size) // 1 + 1   # after conv2
        L = L // 2                                 # after pool2

        self.fc = nn.Linear(L * conv2_out, 1)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.drop(x)
        return self.fc(x)

# ----------------------------
# Train one fold → (y_true, y_prob)
# ----------------------------
def train_fold(train_idx, test_idx, cfg, lr):
    y_train = y[train_idx]
    train_sub, val_sub = train_test_split(
        train_idx, test_size=0.15, stratify=y_train, random_state=42
    )
    train_loader = DataLoader(Subset(dataset, train_sub), batch_size=16, shuffle=True)
    val_loader   = DataLoader(Subset(dataset, val_sub),   batch_size=16, shuffle=False)
    test_loader  = DataLoader(Subset(dataset, test_idx),  batch_size=16, shuffle=False)

    model      = CNN1D(input_length, cfg["conv1"], cfg["conv2"], cfg["kernel"])
    criterion  = nn.BCEWithLogitsLoss()
    optimizer  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)

    best_val   = float('inf')
    patience   = 15
    counter    = 0
    best_state = None

    for epoch in range(100):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx).squeeze(1), by)
            loss.backward()
            optimizer.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                vl += criterion(model(bx).squeeze(1), by).item()
        vl /= len(val_loader)

        if vl < best_val:
            best_val   = vl
            best_state = copy.deepcopy(model.state_dict())
            counter    = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            probs.extend(torch.sigmoid(model(bx)).squeeze(1).numpy())
            labels.extend(by.numpy())
    return np.array(labels), np.array(probs)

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

    for y_true, y_prob in fold_results:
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
        "baseline"  : float(np.mean([yt.mean() for yt, _ in fold_results])),
    }

# ----------------------------
# Main loop — all_results[config][lr] = metrics
# ----------------------------
splits_df    = pd.read_csv(f"{splits_dir}/split_index.csv")
all_results  = {cfg: {} for cfg in CNN_CONFIGS}
summary_rows = []

total = len(CNN_CONFIGS) * len(LEARNING_RATES)
done  = 0

for config_name, cfg in CNN_CONFIGS.items():
    for lr in LEARNING_RATES:
        done += 1
        tag = f"{config_name}_lr{lr}"
        print(f"\n[{done}/{total}]  {tag}  conv=[{cfg['conv1']},{cfg['conv2']}]  kernel={cfg['kernel']}")

        fold_results = []
        for _, row in splits_df.iterrows():
            run       = int(row['run'])
            fold      = int(row['fold'])
            train_idx = np.load(f"{splits_dir}/run{run}_fold{fold}_train.npy")
            test_idx  = np.load(f"{splits_dir}/run{run}_fold{fold}_test.npy")

            y_true, y_prob = train_fold(train_idx, test_idx, cfg, lr)
            fold_results.append((y_true, y_prob))

            pd.DataFrame({'y_true': y_true, 'y_prob': y_prob}).to_csv(
                f"{results_dir}/{tag}_run{run}_fold{fold}_probs.csv", index=False)

            print(f"  fold {fold} | roc={roc_auc_score(y_true, y_prob):.3f}")

        m = compute_macro_metrics(fold_results)
        all_results[config_name][lr] = m

        summary_rows.append({
            "config"  : config_name,
            "conv"    : f"[{cfg['conv1']},{cfg['conv2']}]",
            "kernel"  : cfg['kernel'],
            "lr"      : lr,
            "ROC_AUC" : f"{m['macro_roc']:.3f}±{m['std_roc']:.3f}",
            "PR_AUC"  : f"{m['macro_ap']:.3f}±{m['std_ap']:.3f}",
            "Fmax"    : f"{m['macro_fmax']:.3f}±{m['std_fmax']:.3f}",
        })
        print(f"  ROC={m['macro_roc']:.3f}  PR={m['macro_ap']:.3f}  Fmax={m['macro_fmax']:.3f}")

# Summary CSV
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(f"{results_dir}/cnn1d_tuning_summary.csv", index=False)
print(f"\n{'='*70}")
print(summary_df.to_string(index=False))

# ----------------------------
# PLOTS — one ROC + one PR per learning rate
# Each plot: all 4 CNN configs as curves
# ----------------------------
SIGMA = 3

for lr in LEARNING_RATES:

    baseline = list(all_results.values())[0][lr]["baseline"]

    # ── ROC ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], color='#999', linestyle='--', lw=1.4,
            label='Random (AUC=0.500)', zorder=1)

    sorted_cfgs = sorted(CNN_CONFIGS.keys(),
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
    ax.set_title(f"ROC — CNN1D Configs  |  LR = {lr}",
                 fontsize=13, fontweight='bold')
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    path = f"{results_dir}/ROC_lr{lr}_all_cnn_configs.png"
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.show()
    print(f"  Saved → {path}")

    # ── PR ────────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.axhline(y=baseline, color='#999', linestyle='--', lw=1.4,
               label=f'Random (PR≈{baseline:.3f})', zorder=1)

    sorted_cfgs = sorted(CNN_CONFIGS.keys(),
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
    ax.set_title(f"PR — CNN1D Configs  |  LR = {lr}",
                 fontsize=13, fontweight='bold')
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    path = f"{results_dir}/PR_lr{lr}_all_cnn_configs.png"
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.show()
    print(f"  Saved → {path}")

print(f"\n  All done. Results → {results_dir}/")
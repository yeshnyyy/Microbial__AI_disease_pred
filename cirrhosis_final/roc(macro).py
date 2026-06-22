import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import roc_curve, precision_recall_curve, auc

# ----------------------------
# Parameters
# ----------------------------
results_dir = "results"
disease     = "Cirrhosis"

# ✅ Single source of truth — model names defined once here
# display name → CSV filename prefix
models = {
    "Random Forest"    : "RF_MetAML",
    "SVM"              : "SVM_MetAML",
    "CNN1D"            : "CNN1D",
    "MLP"              : "MLP",
    "GCN+Correlation"  : "TwoBranchGCN",
    "PhyloGCN"         : "GCN",
    "CorrelationGCN"   : "GCN_correlation",
}

# ✅ Keys exactly match models dict above
colors = {
    "Random Forest"    : "#2196F3",   # blue
    "SVM"              : "#FF9800",   # orange
    "CNN1D"            : "#FF5722",   # deep orange
    "MLP"              : "#795548",   # brown
    "GCN+Correlation"  : "#4CAF50",   # green
    "PhyloGCN"         : "#E91E63",   # pink
    "CorrelationGCN"   : "#00BCD4",   # cyan
}

# ✅ Keys exactly match models dict above
linestyles = {
    "Random Forest"    : "-",
    "SVM"              : "--",
    "CNN1D"            : "-.",
    "MLP"              : ":",
    "GCN+Correlation"  : "-",
    "PhyloGCN"         : "-.",
    "CorrelationGCN"   : "--",
}

# ----------------------------
# Load all prob CSVs for a model
# ----------------------------
def load_all_probs(results_dir, prefix):
    all_probs, all_labels = [], []
    files = sorted([
        f for f in os.listdir(results_dir)
        if f.startswith(prefix + "_") and f.endswith("_probs.csv")
    ])
    if not files:
        return np.array([]), np.array([])
    for fname in files:
        df = pd.read_csv(os.path.join(results_dir, fname))
        all_probs.extend(df['y_prob'].values)
        all_labels.extend(df['y_true'].values)
    return np.array(all_labels), np.array(all_probs)

# ----------------------------
# Collect curves for all models
# ----------------------------
roc_results = {}
pr_results  = {}

print(f"\n{'='*60}")
print(f"  Loading probs — {disease}")
print(f"{'='*60}")

for model_name, prefix in models.items():
    y_true, y_prob = load_all_probs(results_dir, prefix)

    if len(y_true) == 0:
        print(f"  ⚠️  SKIPPED {model_name} — no files found (prefix='{prefix}')")
        continue

    fpr, tpr, _  = roc_curve(y_true, y_prob)
    roc_auc      = auc(fpr, tpr)
    roc_results[model_name] = (fpr, tpr, roc_auc)

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc       = auc(rec, prec)
    pr_results[model_name]  = (rec, prec, pr_auc)

    print(f"  ✅ {model_name:<25} ROC-AUC={roc_auc:.3f}   PR-AUC={pr_auc:.3f}   (n={len(y_true)})")

# ----------------------------
# Plot 1 — ROC Curve
# ----------------------------
# ----------------------------
# Plot — MACRO (mean) ROC Curve
# ----------------------------
from sklearn.metrics import roc_curve, auc

fig_roc, ax_roc = plt.subplots(figsize=(8, 7))
ax_roc.plot([0, 1], [0, 1], 'k--', lw=1.2, label='Random (AUC = 0.50)', alpha=0.6)

mean_fpr = np.linspace(0, 1, 100)

macro_roc_results = {}

for model_name, prefix in models.items():

    tprs = []
    aucs = []

    files = sorted([
        f for f in os.listdir(results_dir)
        if f.startswith(prefix + "_") and f.endswith("_probs.csv")
    ])

    if not files:
        print(f"⚠️ SKIPPED {model_name} — no files found")
        continue

    for fname in files:
        df = pd.read_csv(os.path.join(results_dir, fname))

        y_true = df['y_true'].values
        y_prob = df['y_prob'].values

        # skip fold if only one class
        if len(np.unique(y_true)) < 2:
            continue

        fpr, tpr, _ = roc_curve(y_true, y_prob)

        # interpolate TPR to common FPR grid
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0

        tprs.append(interp_tpr)
        aucs.append(auc(fpr, tpr))

    if len(tprs) == 0:
        print(f"⚠️ SKIPPED {model_name} — no valid folds")
        continue

    # mean and std
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0

    mean_auc = auc(mean_fpr, mean_tpr)
    std_auc  = np.std(aucs)

    macro_roc_results[model_name] = (mean_fpr, mean_tpr, mean_auc, std_auc)

    print(f"✅ {model_name:<25} Mean AUC={mean_auc:.3f} ± {std_auc:.3f}")

# Sort by mean AUC
sorted_macro = sorted(macro_roc_results.items(), key=lambda x: x[1][2], reverse=True)

# Plot
for model_name, (fpr, tpr, mean_auc, std_auc) in sorted_macro:
    ax_roc.plot(
        fpr, tpr,
        color=colors[model_name],
        linestyle=linestyles[model_name],
        lw=2,
        label=f"{model_name} (AUC = {mean_auc:.3f} ± {std_auc:.3f})"
    )

ax_roc.set_xlabel("False Positive Rate", fontsize=13)
ax_roc.set_ylabel("True Positive Rate", fontsize=13)
ax_roc.set_title(f"Mean ROC Curves (Macro) — {disease}", fontsize=14, fontweight='bold')
ax_roc.legend(loc="lower right", fontsize=9, framealpha=0.9)
ax_roc.set_xlim([0.0, 1.0])
ax_roc.set_ylim([0.0, 1.02])
ax_roc.grid(True, alpha=0.3)

plt.tight_layout()
roc_path = f"{results_dir}/{disease}_ROC_macro.png"
plt.savefig(roc_path, dpi=150, bbox_inches='tight')
plt.show()

print(f"\nSaved → {roc_path}")
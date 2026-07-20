import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score

# ----------------------------
# Parameters
# ----------------------------
results_dir = "results"
disease     = "Colorectal_cancer"

models = {
    "Random Forest"   : "RF_MetAML",
    "Support Vector Machine"             : "SVM_MetAML",
    "1 Dimensional convolutional Neural Network"           : "CNN1D",
    "Multilayer Perceptron"             : "MLP",
    "GCN(microbial interactions and Phylogeny based)" : "TwoBranchGCN",
    "GCN(Phylogeny-based)"        : "GCN",
    "GCN(Microbial Interactions based)"  : "GCN_correlation",
}

colors = {
    "Random Forest"   : "#2196F3",
    "Support Vector Machine": "#FF9800",
    "1 Dimensional convolutional Neural Network"           : "#FF5722",
    "Multilayer Perceptron"             : "#795548",
    "GCN(microbial interactions and Phylogeny based)" : "#4CAF50",
    "GCN(Phylogeny-based)"        : "#E91E63",
    "GCN(Microbial Interactions based)"  : "#00BCD4",
}

linestyles = {
    "Random Forest"   : "-",
    "Support Vector Machine"             : "--",
    "1 Dimensional convolutional Neural Network"           : "-.",
    "Multilayer Perceptron"             : ":",
    "GCN(microbial interactions and Phylogeny based)" : "-",
    "GCN(Phylogeny-based)"        : "-.",
    "GCN(Microbial Interactions based)"  : "--",
}

# ----------------------------
# Load per-fold CSVs
# ----------------------------
def load_per_fold_probs(results_dir, prefix):
    folds = []
    files = sorted([
        f for f in os.listdir(results_dir)
        if f.startswith(prefix + "_run") and f.endswith("_probs.csv")
    ])
    for fname in files:
        df     = pd.read_csv(os.path.join(results_dir, fname))
        y_true = df['y_true'].values
        y_prob = df['y_prob'].values
        if len(np.unique(y_true)) < 2:
            print(f"    ⚠️  Skipping {fname} — only one class")
            continue
        folds.append((y_true, y_prob))
    return folds

# ----------------------------
# F-max per fold
# ----------------------------
def compute_fmax(y_true, y_prob):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return float(np.max(f1))

# ----------------------------
# Compute ALL metrics in one pass per model
# ----------------------------
def compute_macro_metrics(folds, n_grid=200):
    mean_fpr = np.linspace(0, 1, n_grid)
    mean_rec = np.linspace(0, 1, n_grid)

    tprs, precs          = [], []
    roc_scores           = []
    ap_scores            = []
    fmax_scores          = []

    for y_true, y_prob in folds:
        # --- ROC ---
        fpr, tpr, _   = roc_curve(y_true, y_prob)
        tpr_interp    = np.interp(mean_fpr, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)
        roc_scores.append(auc(fpr, tpr))

        # --- PR ---
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        idx          = np.argsort(rec)
        prec_interp  = np.interp(mean_rec, rec[idx], prec[idx])
        precs.append(prec_interp)
        ap_scores.append(average_precision_score(y_true, y_prob))

        # --- F-max ---
        fmax_scores.append(compute_fmax(y_true, y_prob))

    mean_tpr      = np.mean(tprs,  axis=0)
    mean_tpr[-1]  = 1.0
    mean_prec     = np.mean(precs, axis=0)

    return {
        "mean_fpr"  : mean_fpr,
        "mean_tpr"  : mean_tpr,
        "mean_rec"  : mean_rec,
        "mean_prec" : mean_prec,
        "macro_roc" : float(np.mean(roc_scores)),
        "std_roc"   : float(np.std(roc_scores)),
        "macro_ap"  : float(np.mean(ap_scores)),
        "std_ap"    : float(np.std(ap_scores)),
        "macro_fmax": float(np.mean(fmax_scores)),
        "std_fmax"  : float(np.std(fmax_scores)),
        "baseline"  : float(np.mean([y.mean() for y, _ in folds])),
        "n_folds"   : len(folds),
    }

# ----------------------------
# Run once per model
# ----------------------------
results     = {}
baseline_pr = 0.5

print(f"\n{'='*82}")
print(f"  Macro-Average Metrics — {disease}")
print(f"{'='*82}")
print(f"  {'Model':<25} {'ROC-AUC':>18} {'PR-AUC':>18} {'F-max':>18} {'Folds':>6}")
print(f"  {'-'*82}")

for model_name, prefix in models.items():
    folds = load_per_fold_probs(results_dir, prefix)
    if not folds:
        print(f"  ⚠️  SKIPPED {model_name:<22} — no files (prefix='{prefix}')")
        continue

    m = compute_macro_metrics(folds)
    results[model_name] = m

    if baseline_pr == 0.5:
        baseline_pr = m["baseline"]

    print(f"  ✅ {model_name:<25} "
          f"{m['macro_roc']:.3f} ± {m['std_roc']:.3f}   "
          f"{m['macro_ap']:.3f}  ± {m['std_ap']:.3f}   "
          f"{m['macro_fmax']:.3f} ± {m['std_fmax']:.3f}   "
          f"n={m['n_folds']}")

print(f"{'='*82}\n")

# ----------------------------
# Plot 1 — ROC Curve
# ----------------------------
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot([0, 1], [0, 1], color='#999', linestyle='--',
        lw=1.4, label='Random (AUC = 0.500)', zorder=1)

for model_name, m in sorted(results.items(), key=lambda x: x[1]['macro_roc'], reverse=True):
    ax.plot(
        m['mean_fpr'], m['mean_tpr'],
        color=colors[model_name],
        linestyle=linestyles[model_name],
        lw=2.2, zorder=3,
        label=f"{model_name}  (AUC={m['macro_roc']:.3f}±{m['std_roc']:.3f})"
    )

ax.set_xlabel("False Positive Rate", fontsize=13)
ax.set_ylabel("True Positive Rate",  fontsize=13)
ax.set_title(f"Colorectal_cancer ROC Curves — {disease}", fontsize=14, fontweight='bold')
ax.legend(loc="lower right", fontsize=10, framealpha=0.92)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
ax.grid(True, alpha=0.25, linestyle='--')
plt.tight_layout()
plt.show()

# ----------------------------
# Plot 2 — PR Curve
# ----------------------------
fig, ax = plt.subplots(figsize=(8, 7))
ax.axhline(y=baseline_pr, color='#999', linestyle='--', lw=1.4,
           label=f'Random (PR-AUC ≈ {baseline_pr:.3f})', zorder=1)

for model_name, m in sorted(results.items(), key=lambda x: x[1]['macro_ap'], reverse=True):
    ax.plot(
        m['mean_rec'], m['mean_prec'],
        color=colors[model_name],
        linestyle=linestyles[model_name],
        lw=2.2, zorder=3,
        label=(f"{model_name}  "
               f"(PR-AUC={m['macro_ap']:.3f}±{m['std_ap']:.3f},  "
               f"Fmax={m['macro_fmax']:.3f}±{m['std_fmax']:.3f})")
    )

ax.set_xlabel("Recall",    fontsize=13)
ax.set_ylabel("Precision", fontsize=13)
ax.set_title(f"Cirrhosis PR Curves — {disease}", fontsize=14, fontweight='bold')
ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
ax.grid(True, alpha=0.25, linestyle='--')
plt.tight_layout()
plt.show()
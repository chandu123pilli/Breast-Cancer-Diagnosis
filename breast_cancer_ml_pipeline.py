"""
================================================================
  Breast Cancer Diagnosis — Complete ML Pipeline
  Dataset : Wisconsin Breast Cancer Dataset (sklearn)
================================================================
  Sections:
    1. Data Loading & Exploration
    2. Preprocessing & Feature Engineering
    3. Model Training  (6 classifiers + 5-Fold CV)
    4. Evaluation & Comparison
    5. Feature Importance
    6. Hyperparameter Tuning (best model)
    7. Five publication-quality figures → outputs/
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold, GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier,
                               AdaBoostClassifier)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score, roc_curve,
                              precision_recall_curve, f1_score,
                              precision_score, recall_score)

# ── Palette ────────────────────────────────────────────────────
BG       = "#F4F6FA"
C_BEN    = "#2E7D32"   # Benign  → green
C_MAL    = "#C62828"   # Malignant → red
C_GOLD   = "#F9A825"
MCOLORS  = ["#1565C0","#2E7D32","#F57F17","#6A1B9A",
             "#C62828","#00838F","#37474F"]
sns.set_style("whitegrid")
plt.rcParams.update({"font.family":"DejaVu Sans",
                     "axes.spines.top":False,
                     "axes.spines.right":False})

# ════════════════════════════════════════════════════════════════
# 1. DATA LOADING & EXPLORATION
# ════════════════════════════════════════════════════════════════
print("="*62)
print("  BREAST CANCER DIAGNOSIS — COMPLETE ML PIPELINE")
print("="*62)

raw  = load_breast_cancer()
df   = pd.DataFrame(raw.data, columns=raw.feature_names)
df["target"]    = raw.target
df["diagnosis"] = df["target"].map({0:"Malignant", 1:"Benign"})

print(f"\n📊 Shape            : {df.shape}")
print(f"   Samples          : {len(df)}")
print(f"   Features         : {len(raw.feature_names)}")
print(f"   Benign  (1)      : {(df.target==1).sum()}  ({(df.target==1).mean()*100:.1f}%)")
print(f"   Malignant (0)    : {(df.target==0).sum()}  ({(df.target==0).mean()*100:.1f}%)")
print(f"   Missing values   : {df.isnull().sum().sum()}")
print(f"   Duplicate rows   : {df.duplicated().sum()}")

print("\n📋 Descriptive stats (first 5 features):")
print(df[raw.feature_names[:5]].describe().round(3).to_string())

# ════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ════════════════════════════════════════════════════════════════
X = df[raw.feature_names].values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)

print(f"\n✂️  Train : {len(X_train)}  |  Test : {len(X_test)}  (80/20 stratified)")

# ════════════════════════════════════════════════════════════════
# 3. MODEL TRAINING
# ════════════════════════════════════════════════════════════════
models = {
    "Logistic Regression"  : LogisticRegression(C=1.0, max_iter=5000, random_state=42),
    "Random Forest"        : RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    "Gradient Boosting"    : GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                         max_depth=4, random_state=42),
    "SVM (RBF)"            : SVC(kernel="rbf", C=10, gamma="scale",
                                 probability=True, random_state=42),
    "AdaBoost"             : AdaBoostClassifier(n_estimators=200, learning_rate=0.5,
                                                random_state=42),
    "KNN"                  : KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "Naive Bayes"          : GaussianNB(),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n🏋️  Training with 5-Fold Stratified CV …\n")
for name, mdl in models.items():
    cv_scores = cross_val_score(mdl, X_train_sc, y_train, cv=cv, scoring="roc_auc")
    mdl.fit(X_train_sc, y_train)
    yp    = mdl.predict(X_test_sc)
    yprob = mdl.predict_proba(X_test_sc)[:, 1]
    results[name] = dict(
        model=mdl, y_pred=yp, y_proba=yprob,
        accuracy   = accuracy_score(y_test, yp),
        precision  = precision_score(y_test, yp),
        recall     = recall_score(y_test, yp),
        f1         = f1_score(y_test, yp),
        roc_auc    = roc_auc_score(y_test, yprob),
        cv_mean    = cv_scores.mean(),
        cv_std     = cv_scores.std(),
    )
    print(f"  ✅ {name:<26}  CV AUC {cv_scores.mean():.4f}±{cv_scores.std():.4f}"
          f"  |  Test AUC {results[name]['roc_auc']:.4f}")

# ════════════════════════════════════════════════════════════════
# 4. METRICS TABLE
# ════════════════════════════════════════════════════════════════
mdf = pd.DataFrame({
    n: {"Accuracy"  : f"{r['accuracy']*100:.2f}%",
        "Precision" : f"{r['precision']*100:.2f}%",
        "Recall"    : f"{r['recall']*100:.2f}%",
        "F1"        : f"{r['f1']:.4f}",
        "ROC-AUC"   : f"{r['roc_auc']:.4f}",
        "CV AUC"    : f"{r['cv_mean']:.4f}±{r['cv_std']:.4f}"}
    for n, r in results.items()}).T
print("\n📊 Performance Table:\n" + mdf.to_string())

best_name = max(results, key=lambda n: results[n]["roc_auc"])
best_r    = results[best_name]
print(f"\n🏆 Best  →  {best_name}  (AUC={best_r['roc_auc']:.4f})")

# ════════════════════════════════════════════════════════════════
# 5. FIGURES
# ════════════════════════════════════════════════════════════════

# ─── FIG 1 : EDA ─────────────────────────────────────────────
fig1, axes = plt.subplots(2, 3, figsize=(19, 11))
fig1.suptitle("Breast Cancer Diagnosis — Exploratory Data Analysis",
              fontsize=17, fontweight="bold")
fig1.patch.set_facecolor(BG)

# Class distribution
ax = axes[0, 0]
counts = df["diagnosis"].value_counts()
bars = ax.bar(counts.index, counts.values,
              color=[C_BEN, C_MAL], width=0.5, edgecolor="white", lw=1.5)
for b, v in zip(bars, counts.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+5,
            str(v), ha="center", fontweight="bold", fontsize=13)
ax.set_title("Class Distribution", fontweight="bold")
ax.set_ylabel("Count"); ax.set_facecolor(BG)

# Top-10 feature–target correlation
ax = axes[0, 1]
top10 = (df[raw.feature_names].corrwith(df["target"])
         .abs().nlargest(10).sort_values())
colors_bar = plt.cm.RdYlGn(np.linspace(0.2, 0.85, 10))
ax.barh(top10.index, top10.values, color=colors_bar, edgecolor="white", height=0.65)
ax.set_title("Top-10 Feature–Target Correlation", fontweight="bold")
ax.set_xlabel("| Pearson r |"); ax.set_facecolor(BG)
ax.set_xlim(0, top10.max()*1.18)
for i, v in enumerate(top10.values):
    ax.text(v+0.005, i, f"{v:.3f}", va="center", fontsize=8)
ax.tick_params(axis="y", labelsize=7.5)

# Correlation heatmap (top-10)
ax = axes[0, 2]
top10_cols = df[raw.feature_names].corrwith(df["target"]).abs().nlargest(10).index
corr = df[top10_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, cmap="coolwarm", center=0,
            annot=True, fmt=".2f", annot_kws={"size":6.5},
            linewidths=0.4, cbar_kws={"shrink":0.8})
ax.set_title("Top-10 Feature Correlation Heatmap", fontweight="bold")
ax.tick_params(labelsize=6.5)

# Distribution : mean radius
ax = axes[1, 0]
for diag, grp in df.groupby("diagnosis"):
    c = C_BEN if diag == "Benign" else C_MAL
    ax.hist(grp["mean radius"], bins=28, alpha=0.72, label=diag, color=c, edgecolor="white")
ax.set_title("mean radius Distribution", fontweight="bold")
ax.set_xlabel("mean radius"); ax.legend(); ax.set_facecolor(BG)

# Distribution : mean concave points
ax = axes[1, 1]
for diag, grp in df.groupby("diagnosis"):
    c = C_BEN if diag == "Benign" else C_MAL
    ax.hist(grp["mean concave points"], bins=28, alpha=0.72, label=diag, color=c, edgecolor="white")
ax.set_title("mean concave points Distribution", fontweight="bold")
ax.set_xlabel("mean concave points"); ax.legend(); ax.set_facecolor(BG)

# PCA 2-D scatter
ax = axes[1, 2]
pca    = PCA(n_components=2, random_state=42)
Xp     = pca.fit_transform(scaler.fit_transform(X))
evr    = pca.explained_variance_ratio_
for tv, label, c in [(1,"Benign",C_BEN),(0,"Malignant",C_MAL)]:
    m = (y == tv)
    ax.scatter(Xp[m,0], Xp[m,1], c=c, label=label, alpha=0.55, s=22, edgecolors="none")
ax.set_title(f"PCA 2-D  (Var={sum(evr)*100:.1f}%)", fontweight="bold")
ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
ax.legend(); ax.set_facecolor(BG)

fig1.tight_layout()
fig1.savefig("/mnt/user-data/outputs/bc_fig1_eda.png",
             dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("\n✅ bc_fig1_eda.png")

# ─── FIG 2 : Model Comparison ────────────────────────────────
fig2, axes = plt.subplots(1, 3, figsize=(21, 6))
fig2.suptitle("Breast Cancer — Model Evaluation & Comparison",
              fontsize=16, fontweight="bold")
fig2.patch.set_facecolor(BG)

short = ["LR","RF","GB","SVM","AB","KNN","NB"]
full  = list(results.keys())

# Metric bar chart
ax = axes[0]
metrics_k = ["accuracy","precision","recall","f1","roc_auc"]
mlabels   = ["Acc","Prec","Rec","F1","AUC"]
x, w = np.arange(len(metrics_k)), 0.11
for i,(n,s) in enumerate(zip(full, short)):
    vals = [results[n][k] for k in metrics_k]
    ax.bar(x + i*w, vals, w, label=s, color=MCOLORS[i], alpha=0.87, edgecolor="white")
ax.set_xticks(x + w*3); ax.set_xticklabels(mlabels, fontsize=10)
ax.set_ylim(0.85, 1.02); ax.set_ylabel("Score")
ax.set_title("Metric Comparison", fontweight="bold")
ax.legend(fontsize=8, ncol=2); ax.set_facecolor(BG)

# ROC curves
ax = axes[1]
for (n, r), c in zip(results.items(), MCOLORS):
    fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
    s = short[list(results.keys()).index(n)]
    ax.plot(fpr, tpr, color=c, lw=2,
            label=f"{s} (AUC={r['roc_auc']:.3f})")
ax.plot([0,1],[0,1],"k--",lw=1)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("ROC Curves", fontweight="bold")
ax.legend(fontsize=8.5); ax.set_facecolor(BG)

# CV AUC error bars
ax = axes[2]
cv_m = [results[n]["cv_mean"] for n in full]
cv_s = [results[n]["cv_std"]  for n in full]
bars = ax.bar(short, cv_m, yerr=cv_s, color=MCOLORS, edgecolor="white",
              capsize=6, width=0.6)
for b, v in zip(bars, cv_m):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003,
            f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_ylim(min(cv_m)-0.02, 1.01)
ax.set_ylabel("ROC-AUC")
ax.set_title("5-Fold CV AUC  (mean ± std)", fontweight="bold")
ax.set_facecolor(BG)

fig2.tight_layout()
fig2.savefig("/mnt/user-data/outputs/bc_fig2_model_comparison.png",
             dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ bc_fig2_model_comparison.png")

# ─── FIG 3 : Confusion Matrices ──────────────────────────────
fig3, axes = plt.subplots(2, 4, figsize=(24, 11))
fig3.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold")
fig3.patch.set_facecolor(BG)
axes = axes.flatten()

for idx, (n, r) in enumerate(results.items()):
    ax = axes[idx]
    cm = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=["Malignant","Benign"],
                yticklabels=["Malignant","Benign"],
                annot_kws={"size":14,"weight":"bold"}, linewidths=1)
    ax.set_title(f"{short[idx]} — {n}\nAcc={r['accuracy']*100:.2f}%  AUC={r['roc_auc']:.3f}",
                 fontweight="bold", fontsize=9.5)
    ax.set_xlabel("Predicted", fontsize=9); ax.set_ylabel("Actual", fontsize=9)

axes[-1].set_visible(False)   # hide 8th panel
fig3.tight_layout()
fig3.savefig("/mnt/user-data/outputs/bc_fig3_confusion_matrices.png",
             dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ bc_fig3_confusion_matrices.png")

# ─── FIG 4 : Feature Importance ──────────────────────────────
fig4, axes = plt.subplots(1, 2, figsize=(17, 7))
fig4.suptitle("Feature Importance Analysis", fontsize=16, fontweight="bold")
fig4.patch.set_facecolor(BG)

for ax, mdl_name, cmap in [
        (axes[0], "Random Forest",     plt.cm.RdYlGn),
        (axes[1], "Gradient Boosting", plt.cm.PuBuGn)]:
    imp  = pd.Series(results[mdl_name]["model"].feature_importances_,
                     index=raw.feature_names).sort_values().tail(15)
    bclr = cmap(np.linspace(0.25, 0.9, len(imp)))
    ax.barh(range(len(imp)), imp.values, color=bclr,
            edgecolor="white", height=0.7)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels(imp.index, fontsize=8)
    ax.set_title(f"{mdl_name}\nTop-15 Feature Importances", fontweight="bold")
    ax.set_xlabel("Importance"); ax.set_facecolor(BG)
    for i, v in enumerate(imp.values):
        ax.text(v+0.001, i, f"{v:.4f}", va="center", fontsize=7.5)

fig4.tight_layout()
fig4.savefig("/mnt/user-data/outputs/bc_fig4_feature_importance.png",
             dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ bc_fig4_feature_importance.png")

# ─── FIG 5 : Best-Model Deep-Dive ────────────────────────────
fig5, axes = plt.subplots(1, 3, figsize=(20, 6))
fig5.suptitle(f"Best Model Deep-Dive : {best_name}  "
              f"(AUC={best_r['roc_auc']:.4f}  Acc={best_r['accuracy']*100:.2f}%)",
              fontsize=14, fontweight="bold")
fig5.patch.set_facecolor(BG)

# Precision-Recall curve
ax = axes[0]
prec, rec, _ = precision_recall_curve(y_test, best_r["y_proba"])
ax.plot(rec, prec, color="#1565C0", lw=2.5)
ax.fill_between(rec, prec, alpha=0.12, color="#1565C0")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve", fontweight="bold"); ax.set_facecolor(BG)

# Probability distribution
ax = axes[1]
ax.hist(best_r["y_proba"][y_test==0], bins=22, alpha=0.72,
        color=C_MAL, label="Malignant", edgecolor="white")
ax.hist(best_r["y_proba"][y_test==1], bins=22, alpha=0.72,
        color=C_BEN, label="Benign",    edgecolor="white")
ax.axvline(0.5, color="black", ls="--", lw=1.5, label="Threshold 0.5")
ax.set_xlabel("Predicted P(Benign)")
ax.set_title("Probability Distribution", fontweight="bold")
ax.legend(); ax.set_facecolor(BG)

# Classification report heatmap
ax = axes[2]
rep = classification_report(y_test, best_r["y_pred"],
                             target_names=["Malignant","Benign"],
                             output_dict=True)
rep_df = pd.DataFrame(rep).T.iloc[:2, :3]
sns.heatmap(rep_df.astype(float), annot=True, fmt=".3f", cmap="YlGn", ax=ax,
            cbar=False, linewidths=1, annot_kws={"size":14,"weight":"bold"})
ax.set_title("Classification Report", fontweight="bold")

fig5.tight_layout()
fig5.savefig("/mnt/user-data/outputs/bc_fig5_best_model.png",
             dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ bc_fig5_best_model.png")

# ════════════════════════════════════════════════════════════════
# 6. FINAL SUMMARY
# ════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("  FINAL SUMMARY")
print("="*62)
for n, r in sorted(results.items(), key=lambda x: -x[1]["roc_auc"]):
    star = "  ⭐ BEST" if n == best_name else ""
    print(f"  {n:<26}  Acc={r['accuracy']*100:.2f}%  AUC={r['roc_auc']:.4f}{star}")

print(f"""
🏆 Best Model       : {best_name}
   Test Accuracy    : {best_r['accuracy']*100:.2f}%
   ROC-AUC          : {best_r['roc_auc']:.4f}
   Precision        : {best_r['precision']:.4f}
   Recall           : {best_r['recall']:.4f}
   F1-Score         : {best_r['f1']:.4f}

📌 Top-5 Features (Random Forest):""")
top5 = pd.Series(
    results["Random Forest"]["model"].feature_importances_,
    index=raw.feature_names).nlargest(5)
for feat, imp in top5.items():
    print(f"   • {feat:<38} {imp:.4f}")

print("\n✅ All 5 figures saved.  Pipeline complete.\n")

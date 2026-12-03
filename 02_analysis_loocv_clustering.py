import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest, norm
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ---------------- CONFIGURATION ----------------
FEATURES_CSV = "./results/features_matrix_107.csv"
OUT_DIR = "./results"
RANDOM_SEED = 42
# -----------------------------------------------

df = pd.read_csv(FEATURES_CSV)
pids = df["PatientID"].values
X_base = df.drop(columns=["PatientID"])

# =====================================================================
# 1. ALGEBRAIC VERIFICATION OF SCI AND ADI (RAW, UNSTANDARDIZED)
# =====================================================================
elong = X_base["original_shape_Elongation"]
flat = X_base["original_shape_Flatness"]
major = X_base["original_shape_MajorAxisLength"]
minor = X_base["original_shape_MinorAxisLength"]
least = X_base["original_shape_LeastAxisLength"]

SCI_raw = elong * flat * (major / minor)
ADI_raw = (major - least) / major

max_err_sci = np.max(np.abs(SCI_raw - flat))
max_err_adi = np.max(np.abs(ADI_raw - (1.0 - flat)))
print(f"Max |SCI - Flatness|       = {max_err_sci:.2e}")
print(f"Max |ADI - (1 - Flatness)| = {max_err_adi:.2e}")

# Combined feature matrix (107 + SCI + ADI = 109)
X_comb = X_base.copy()
X_comb["SCI"] = SCI_raw
X_comb["ADI"] = ADI_raw

# =====================================================================
# 2. EXPLORATORY K-MEANS CLUSTERING & GENUINE PCA (FIXES TABLE 2, 3, FIG 3)
# =====================================================================
shape_cols = [
    "original_shape_LeastAxisLength",
    "original_shape_MajorAxisLength",
    "original_shape_MinorAxisLength",
    "original_shape_Elongation",
    "original_shape_Flatness",
]
X_shape_z = StandardScaler().fit_transform(X_base[shape_cols])
df_shape_z = pd.DataFrame(X_shape_z, columns=shape_cols)

kmeans = KMeans(n_clusters=2, random_state=RANDOM_SEED, n_init=20)
clusters = kmeans.fit_predict(X_shape_z)
df_shape_z["Subgroup"] = clusters

# Table 2: Mean Z-scored shape features per exploratory subgroup
table2 = df_shape_z.groupby("Subgroup").mean().T
table2.to_csv(f"{OUT_DIR}/table2_subgroups_zscored.csv")
print("\n--- Table 2 (Z-scored Shape Features by Subgroup) ---")
print(table2.round(3))

# Genuine 2D PCA for Figure 3
pca = PCA(n_components=2, random_state=RANDOM_SEED)
pcs = pca.fit_transform(X_shape_z)
var_exp = pca.explained_variance_ratio_ * 100

table3 = pd.DataFrame({
    "PatientID": pids,
    "Subgroup": clusters,
    "PC1": pcs[:, 0],
    "PC2": pcs[:, 1],
    "Flatness_SCI_Raw": flat.values,
    "ADI_Raw": ADI_raw.values,
})
table3.to_csv(f"{OUT_DIR}/table3_pca_coordinates.csv", index=False)

plt.figure(figsize=(6, 5))
for grp, color, marker in [(0, "#1f77b4", "o"), (1, "#d62728", "s")]:
    idx = clusters == grp
    plt.scatter(pcs[idx, 0], pcs[idx, 1], c=color, marker=marker, s=90, label=f"Subgroup {grp} (n={idx.sum()})")
plt.xlabel(f"PC1 ({var_exp[0]:.1f}% variance explained)")
plt.ylabel(f"PC2 ({var_exp[1]:.1f}% variance explained)")
plt.title("Exploratory PCA of Standardized Whole-Lung Shape Features (n = 8)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig3_pca_exploratory.png", dpi=300)
plt.close()

# =====================================================================
# 3. LEAK-FREE LOOCV SOFTWARE SANITY TEST (SYNTHETIC 4:4 LABELS)
# =====================================================================
rng = np.random.default_rng(RANDOM_SEED)
y_synth = np.array([0, 0, 0, 0, 1, 1, 1, 1])
rng.shuffle(y_synth)

def hanley_mcneil_ci(auc, n1, n2, alpha=0.05):
    q1 = auc / (2 - auc)
    q2 = (2 * auc**2) / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n2 - 1) * (q2 - auc**2)) / (n1 * n2))
    z = norm.ppf(1 - alpha / 2)
    return max(0.0, auc - z * se), min(1.0, auc + z * se)

def run_leak_free_loocv(X, y, model_name):
    loo = LeaveOneOut()
    y_pred, y_prob = np.zeros(len(y), dtype=int), np.zeros(len(y), dtype=float)

    # All preprocessing is strictly inside the Pipeline (fitted on 7 training cases per fold)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var_thresh", VarianceThreshold(threshold=1e-8)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, solver="liblinear", max_iter=1000, random_state=RANDOM_SEED)),
    ])

    for train_idx, test_idx in loo.split(X):
        pipe.fit(X.iloc[train_idx], y[train_idx])
        y_pred[test_idx] = pipe.predict(X.iloc[test_idx])
        y_prob[test_idx] = pipe.predict_proba(X.iloc[test_idx])[:, 1]

    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_prob)
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    acc_ci = binomtest(int(tp + tn), len(y)).proportion_ci(confidence_level=0.95)
    auc_ci = hanley_mcneil_ci(auc, int((y == 1).sum()), int((y == 0).sum()))

    return {
        "Model": model_name,
        "Accuracy": round(acc, 3),
        "Accuracy_95CI": f"{acc_ci.low:.3f}–{acc_ci.high:.3f}",
        "AUC": round(auc, 3),
        "AUC_95CI": f"{auc_ci[0]:.3f}–{auc_ci[1]:.3f}",
        "Sensitivity": round(sens, 3),
        "Specificity": round(spec, 3),
        "Confusion_Matrix_TN_FP_FN_TP": f"{tn},{fp},{fn},{tp}",
    }

res_base = run_leak_free_loocv(X_base, y_synth, "Baseline (107 standard features)")
res_comb = run_leak_free_loocv(X_comb, y_synth, "Combined (107 + SCI + ADI)")

table4 = pd.DataFrame([res_base, res_comb])
table4.to_csv(f"{OUT_DIR}/table4_loocv_sanity_test.csv", index=False)
print("\n--- Table 4 (Leak-Free LOOCV Software Sanity Test) ---")
print(table4.to_string(index=False))
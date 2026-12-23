"""
03_train_ml.py
Train, benchmark, explain (SHAP), and save ML models across 4 sleep-health tasks:
  - Task A: Multi-class classification of sleep_disorder_risk (Healthy/Mild/Moderate/Severe)
            (Both Pre-Sleep leakage-free AND Post-Sleep wearable comparison)
  - Task B: Regression of sleep_quality_score (Pre-Sleep)
  - Task C: Regression of sleep_duration_hrs (Pre-Sleep)
  - Task D: Binary classification of felt_rested (Pre-Sleep)
Saves models to outputs/models/, metrics to outputs/tables/, and charts to outputs/figures/.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, log_loss, confusion_matrix,
    classification_report, mean_squared_error, mean_absolute_error, r2_score
)
import xgboost as xgb
import lightgbm as lgb
import shap

os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["savefig.dpi"] = 150

RANDOM_STATE = 42
RISK_ORDER = ["Healthy", "Mild", "Moderate", "Severe"]
RISK_MAP = {k: i for i, k in enumerate(RISK_ORDER)}

df = pd.read_csv("sleep_health_cleaned.csv")

PRE_NUM = [
    "age", "bmi", "caffeine_mg_before_bed", "alcohol_units_before_bed",
    "screen_time_before_bed_mins", "exercise_day", "steps_that_day",
    "nap_duration_mins", "stress_score", "work_hours_that_day",
    "heart_rate_resting_bpm", "sleep_aid_used", "shift_work",
    "room_temperature_celsius", "weekend_sleep_diff_hrs",
    "has_mental_health_issue", "lifestyle_risk_count",
]
PRE_CAT = [
    "gender", "occupation", "country", "chronotype",
    "mental_health_condition", "season", "day_type",
]
POST_EXTRA_NUM = [
    "sleep_duration_hrs", "rem_percentage", "deep_sleep_percentage",
    "sleep_latency_mins", "wake_episodes_per_night", "sleep_efficiency_proxy",
]

PRE_FEATURES = PRE_NUM + PRE_CAT
POST_FEATURES = PRE_NUM + POST_EXTRA_NUM + PRE_CAT

# Consistent train/test split across all tasks (stratified by sleep_disorder_risk)
train_idx, test_idx = train_test_split(
    df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=df["risk_ordinal"]
)
df_train = df.loc[train_idx].copy()
df_test = df.loc[test_idx].copy()

def make_pre(num_cols, cat_cols, scale=False):
    num_pipe = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

def get_feature_names(fitted_pipe):
    pre = fitted_pipe.named_steps["pre"]
    return [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]

all_cls_metrics = []
all_reg_metrics = []

# =========================================================
# TASK A1: Pre-Sleep Multi-class sleep_disorder_risk
# =========================================================
print(">>> Training Task A1: Pre-Sleep sleep_disorder_risk (4-class)")
y_tr_risk = df_train["risk_ordinal"].values
y_te_risk = df_test["risk_ordinal"].values
X_tr_pre = df_train[PRE_FEATURES]
X_te_pre = df_test[PRE_FEATURES]

cls_models_pre = {
    "LogisticRegression": (
        make_pre(PRE_NUM, PRE_CAT, scale=True),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    ),
    "RandomForest": (
        make_pre(PRE_NUM, PRE_CAT, scale=False),
        RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE),
    ),
    "LightGBM": (
        make_pre(PRE_NUM, PRE_CAT, scale=False),
        lgb.LGBMClassifier(
            objective="multiclass", num_class=4, n_estimators=400, learning_rate=0.05,
            num_leaves=31, subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
        ),
    ),
    "XGBoost": (
        make_pre(PRE_NUM, PRE_CAT, scale=False),
        xgb.XGBClassifier(
            objective="multi:softprob", num_class=4, n_estimators=400, learning_rate=0.05,
            max_depth=6, subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1
        ),
    ),
}

fitted_risk_pre = {}
best_risk_name, best_risk_auc = None, -1.0

for name, (pre, clf) in cls_models_pre.items():
    pipe = Pipeline([("pre", pre), ("model", clf)])
    pipe.fit(X_tr_pre, y_tr_risk)
    proba = pipe.predict_proba(X_te_pre)
    pred = proba.argmax(axis=1)
    acc = accuracy_score(y_te_risk, pred)
    f1_mac = f1_score(y_te_risk, pred, average="macro")
    f1_wt = f1_score(y_te_risk, pred, average="weighted")
    auc = roc_auc_score(y_te_risk, proba, multi_class="ovr", average="macro")
    ll = log_loss(y_te_risk, proba)
    all_cls_metrics.append({
        "task": "sleep_disorder_risk", "feature_set": "Pre-Sleep (no leakage)",
        "model": name, "accuracy": round(acc, 4), "macro_f1": round(f1_mac, 4),
        "weighted_f1": round(f1_wt, 4), "roc_auc_macro": round(auc, 4), "log_loss": round(ll, 4),
    })
    fitted_risk_pre[name] = pipe
    print(f"  {name:20s} | Acc={acc:.4f} MacroF1={f1_mac:.4f} WtF1={f1_wt:.4f} AUC={auc:.4f} LogLoss={ll:.4f}")
    if auc > best_risk_auc:
        best_risk_auc = auc
        best_risk_name = name

best_risk_pre_pipe = fitted_risk_pre[best_risk_name]
joblib.dump(best_risk_pre_pipe, "outputs/models/risk_pre_best.joblib")
print(f"  -> Best Pre-Sleep Risk Model: {best_risk_name} (AUC={best_risk_auc:.4f})")

# Also train balanced LightGBM to check recall on minority Moderate/Severe classes
lgb_bal = Pipeline([
    ("pre", make_pre(PRE_NUM, PRE_CAT, scale=False)),
    ("model", lgb.LGBMClassifier(
        objective="multiclass", num_class=4, class_weight="balanced",
        n_estimators=350, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
    ))
])
lgb_bal.fit(X_tr_pre, y_tr_risk)
proba_bal = lgb_bal.predict_proba(X_te_pre)
pred_bal = proba_bal.argmax(axis=1)
all_cls_metrics.append({
    "task": "sleep_disorder_risk", "feature_set": "Pre-Sleep (class_weight=balanced)",
    "model": "LightGBM-Balanced", "accuracy": round(accuracy_score(y_te_risk, pred_bal), 4),
    "macro_f1": round(f1_score(y_te_risk, pred_bal, average="macro"), 4),
    "weighted_f1": round(f1_score(y_te_risk, pred_bal, average="weighted"), 4),
    "roc_auc_macro": round(roc_auc_score(y_te_risk, proba_bal, multi_class="ovr", average="macro"), 4),
    "log_loss": round(log_loss(y_te_risk, proba_bal), 4),
})

# =========================================================
# TASK A2: Post-Sleep Wearable Comparison (sleep_disorder_risk)
# =========================================================
print("\n>>> Training Task A2: Post-Sleep Wearable sleep_disorder_risk (4-class)")
X_tr_post = df_train[POST_FEATURES]
X_te_post = df_test[POST_FEATURES]

cls_models_post = {
    "LightGBM": lgb.LGBMClassifier(
        objective="multiclass", num_class=4, n_estimators=400, learning_rate=0.05,
        num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        objective="multi:softprob", num_class=4, n_estimators=400, learning_rate=0.05,
        max_depth=6, subsample=0.8, colsample_bytree=0.8,
        eval_metric="mlogloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1
    ),
}
best_post_pipe, best_post_auc, best_post_name = None, -1.0, None
for name, clf in cls_models_post.items():
    pipe = Pipeline([("pre", make_pre(PRE_NUM + POST_EXTRA_NUM, PRE_CAT, scale=False)), ("model", clf)])
    pipe.fit(X_tr_post, y_tr_risk)
    proba = pipe.predict_proba(X_te_post)
    pred = proba.argmax(axis=1)
    acc = accuracy_score(y_te_risk, pred)
    f1_mac = f1_score(y_te_risk, pred, average="macro")
    f1_wt = f1_score(y_te_risk, pred, average="weighted")
    auc = roc_auc_score(y_te_risk, proba, multi_class="ovr", average="macro")
    ll = log_loss(y_te_risk, proba)
    all_cls_metrics.append({
        "task": "sleep_disorder_risk", "feature_set": "Post-Sleep (+Wearable metrics)",
        "model": name, "accuracy": round(acc, 4), "macro_f1": round(f1_mac, 4),
        "weighted_f1": round(f1_wt, 4), "roc_auc_macro": round(auc, 4), "log_loss": round(ll, 4),
    })
    print(f"  {name:20s} | Acc={acc:.4f} MacroF1={f1_mac:.4f} WtF1={f1_wt:.4f} AUC={auc:.4f} LogLoss={ll:.4f}")
    if auc > best_post_auc:
        best_post_auc, best_post_pipe, best_post_name = auc, pipe, name
joblib.dump(best_post_pipe, "outputs/models/risk_post_best.joblib")

# Classification report for best pre-sleep & post-sleep models
rep_pre = pd.DataFrame(classification_report(y_te_risk, best_risk_pre_pipe.predict(X_te_pre), target_names=RISK_ORDER, output_dict=True)).T.round(4)
rep_pre.to_csv("outputs/tables/ml_risk_pre_classification_report.csv")
rep_post = pd.DataFrame(classification_report(y_te_risk, best_post_pipe.predict(X_te_post), target_names=RISK_ORDER, output_dict=True)).T.round(4)
rep_post.to_csv("outputs/tables/ml_risk_post_classification_report.csv")

# =========================================================
# TASK B: Pre-Sleep Regression — sleep_quality_score
# =========================================================
print("\n>>> Training Task B: Pre-Sleep sleep_quality_score (Regression)")
y_tr_q = df_train["sleep_quality_score"].values
y_te_q = df_test["sleep_quality_score"].values

reg_models = {
    "Ridge": (make_pre(PRE_NUM, PRE_CAT, scale=True), Ridge(alpha=1.0)),
    "RandomForest": (make_pre(PRE_NUM, PRE_CAT, scale=False), RandomForestRegressor(n_estimators=150, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE)),
    "LightGBM": (make_pre(PRE_NUM, PRE_CAT, scale=False), lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)),
    "XGBoost": (make_pre(PRE_NUM, PRE_CAT, scale=False), xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1)),
}
best_q_pipe, best_q_rmse, best_q_name = None, 1e9, None
for name, (pre, mdl) in reg_models.items():
    pipe = Pipeline([("pre", pre), ("model", mdl)])
    pipe.fit(X_tr_pre, y_tr_q)
    pred = np.clip(pipe.predict(X_te_pre), 1.0, 10.0)
    rmse = float(np.sqrt(mean_squared_error(y_te_q, pred)))
    mae = float(mean_absolute_error(y_te_q, pred))
    r2 = float(r2_score(y_te_q, pred))
    all_reg_metrics.append({"task": "sleep_quality_score", "feature_set": "Pre-Sleep", "model": name, "rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)})
    print(f"  {name:20s} | RMSE={rmse:.4f} MAE={mae:.4f} R2={r2:.4f}")
    if rmse < best_q_rmse:
        best_q_rmse, best_q_pipe, best_q_name = rmse, pipe, name
joblib.dump(best_q_pipe, "outputs/models/quality_pre_best.joblib")

# =========================================================
# TASK C: Pre-Sleep Regression — sleep_duration_hrs
# =========================================================
print("\n>>> Training Task C: Pre-Sleep sleep_duration_hrs (Regression)")
y_tr_d = df_train["sleep_duration_hrs"].values
y_te_d = df_test["sleep_duration_hrs"].values
best_d_pipe, best_d_rmse, best_d_name = None, 1e9, None
for name in ["Ridge", "LightGBM", "XGBoost"]:
    scale = (name == "Ridge")
    mdl = Ridge(alpha=1.0) if name == "Ridge" else (
        lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        if name == "LightGBM" else
        xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1)
    )
    pipe = Pipeline([("pre", make_pre(PRE_NUM, PRE_CAT, scale=scale)), ("model", mdl)])
    pipe.fit(X_tr_pre, y_tr_d)
    pred = np.clip(pipe.predict(X_te_pre), 3.0, 10.5)
    rmse = float(np.sqrt(mean_squared_error(y_te_d, pred)))
    mae = float(mean_absolute_error(y_te_d, pred))
    r2 = float(r2_score(y_te_d, pred))
    all_reg_metrics.append({"task": "sleep_duration_hrs", "feature_set": "Pre-Sleep", "model": name, "rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)})
    print(f"  {name:20s} | RMSE={rmse:.4f} MAE={mae:.4f} R2={r2:.4f}")
    if rmse < best_d_rmse:
        best_d_rmse, best_d_pipe, best_d_name = rmse, pipe, name
joblib.dump(best_d_pipe, "outputs/models/duration_pre_best.joblib")

# =========================================================
# TASK D: Pre-Sleep Binary Classification — felt_rested
# =========================================================
print("\n>>> Training Task D: Pre-Sleep felt_rested (Binary)")
y_tr_r = df_train["felt_rested"].values
y_te_r = df_test["felt_rested"].values
best_r_pipe, best_r_auc, best_r_name = None, -1.0, None
for name in ["LogisticRegression", "LightGBM", "XGBoost"]:
    scale = (name == "LogisticRegression")
    mdl = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE) if name == "LogisticRegression" else (
        lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        if name == "LightGBM" else
        xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1)
    )
    pipe = Pipeline([("pre", make_pre(PRE_NUM, PRE_CAT, scale=scale)), ("model", mdl)])
    pipe.fit(X_tr_pre, y_tr_r)
    proba = pipe.predict_proba(X_te_pre)[:, 1]
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(y_te_r, pred)
    f1 = f1_score(y_te_r, pred)
    auc = roc_auc_score(y_te_r, proba)
    ll = log_loss(y_te_r, proba)
    all_cls_metrics.append({
        "task": "felt_rested", "feature_set": "Pre-Sleep (no leakage)",
        "model": name, "accuracy": round(acc, 4), "macro_f1": round(f1_score(y_te_r, pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_te_r, pred, average="weighted"), 4), "roc_auc_macro": round(auc, 4), "log_loss": round(ll, 4),
    })
    print(f"  {name:20s} | Acc={acc:.4f} F1={f1:.4f} AUC={auc:.4f} LogLoss={ll:.4f}")
    if auc > best_r_auc:
        best_r_auc, best_r_pipe, best_r_name = auc, pipe, name
joblib.dump(best_r_pipe, "outputs/models/rested_pre_best.joblib")

# Save metric tables
cls_df = pd.DataFrame(all_cls_metrics)
reg_df = pd.DataFrame(all_reg_metrics)
cls_df.to_csv("outputs/tables/ml_classification_metrics.csv", index=False)
reg_df.to_csv("outputs/tables/ml_regression_metrics.csv", index=False)

# =========================================================
# VISUALIZATIONS: Model Comparison & Confusion Matrices
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
fig.suptitle("Sleep Disorder Risk — Normalized Confusion Matrices (Test Set n = 20,000)", fontsize=14, fontweight="bold", y=1.02)

for ax, pipe, title in [
    (axes[0], best_risk_pre_pipe, f"Pre-Sleep Best: {best_risk_name}\n(Macro AUC={best_risk_auc:.3f})"),
    (axes[1], best_post_pipe, f"Post-Sleep (+Wearable): {best_post_name}\n(Macro AUC={best_post_auc:.3f})"),
]:
    cm = confusion_matrix(y_te_risk, pipe.predict(X_te_pre if "Pre-Sleep" in title else X_te_post), normalize="true") * 100
    sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", xticklabels=RISK_ORDER, yticklabels=RISK_ORDER, vmin=0, vmax=100, ax=ax, cbar_kws={"label": "Row %"})
    ax.set_title(title, fontweight="bold", fontsize=11.5)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")

plt.tight_layout()
plt.savefig("outputs/figures/07_confusion_matrices.png")
plt.close()

# Model Comparison Bar Chart
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
fig.suptitle("ML Model Benchmark Across Sleep Health Tasks (Test Set n = 20,000)", fontsize=14, fontweight="bold", y=1.02)

risk_sub = cls_df[(cls_df["task"] == "sleep_disorder_risk")].copy()
risk_sub["label"] = np.where(risk_sub["feature_set"].str.contains("Post"), risk_sub["model"] + "\n(+Wearable)", risk_sub["model"].replace("LightGBM-Balanced", "LGBM\n(Balanced)"))
bars = axes[0].bar(risk_sub["label"], risk_sub["roc_auc_macro"], color=["#4A5568", "#3182CE", "#2B6CB0", "#1E4E8C", "#63B3ED", "#38A169", "#2F855A"][:len(risk_sub)], edgecolor="white")
for b, v in zip(bars, risk_sub["roc_auc_macro"]):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
axes[0].set_ylim(0.5, 1.02)
axes[0].set_title("Disorder Risk (Macro ROC-AUC ↑)", fontweight="bold")
axes[0].tick_params(axis="x", rotation=28, labelsize=8)

q_sub = reg_df[reg_df["task"] == "sleep_quality_score"]
bars = axes[1].bar(q_sub["model"], q_sub["r2"], color=["#A0AEC0", "#4299E1", "#3182CE", "#2B6CB0"], edgecolor="white")
for b, v, rmse in zip(bars, q_sub["r2"], q_sub["rmse"]):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 0.012, f"R²={v:.3f}\nRMSE={rmse:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
axes[1].set_ylim(0, max(q_sub["r2"]) * 1.25)
axes[1].set_title("Sleep Quality Score (Pre-Sleep R² ↑)", fontweight="bold")

d_sub = reg_df[reg_df["task"] == "sleep_duration_hrs"]
bars = axes[2].bar(d_sub["model"], d_sub["r2"], color=["#A0AEC0", "#48BB78", "#2F855A"], edgecolor="white")
for b, v, rmse in zip(bars, d_sub["r2"], d_sub["rmse"]):
    axes[2].text(b.get_x() + b.get_width() / 2, v + 0.012, f"R²={v:.3f}\nRMSE={rmse:.2f}h", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
axes[2].set_ylim(0, max(d_sub["r2"]) * 1.25)
axes[2].set_title("Sleep Duration (Pre-Sleep R² ↑)", fontweight="bold")

plt.tight_layout()
plt.savefig("outputs/figures/08_ml_model_comparison.png")
plt.close()

# =========================================================
# SHAP EXPLAINABILITY (Pre-Sleep Quality & Disorder Risk)
# =========================================================
print("\n>>> Computing SHAP explanations (sample n=2,000)...")
sample_df = df_test.sample(2000, random_state=RANDOM_STATE)
X_sample_pre = sample_df[PRE_FEATURES]

# Quality regression SHAP
X_q_trf = best_q_pipe.named_steps["pre"].transform(X_sample_pre)
q_feat_names = get_feature_names(best_q_pipe)
explainer_q = shap.TreeExplainer(best_q_pipe.named_steps["model"])
shap_q = explainer_q.shap_values(X_q_trf)

# Save global mean |SHAP| table for quality
shap_q_imp = pd.DataFrame({
    "feature": q_feat_names,
    "mean_abs_shap_quality": np.abs(shap_q).mean(axis=0),
}).sort_values("mean_abs_shap_quality", ascending=False)
shap_q_imp.to_csv("outputs/tables/shap_importance_quality.csv", index=False)

# Disorder Risk SHAP (focus on Severe class index 3 & overall mean across 4 classes)
X_risk_trf = best_risk_pre_pipe.named_steps["pre"].transform(X_sample_pre)
risk_feat_names = get_feature_names(best_risk_pre_pipe)
explainer_risk = shap.TreeExplainer(best_risk_pre_pipe.named_steps["model"])
shap_risk = explainer_risk.shap_values(X_risk_trf)
# Handle both list-of-arrays (old shap) and 3D array (n_samples, n_features, n_classes)
if isinstance(shap_risk, list):
    shap_risk_severe = shap_risk[3]
    mean_abs_all = np.mean([np.abs(s).mean(axis=0) for s in shap_risk], axis=0)
else:
    shap_risk_severe = shap_risk[:, :, 3]
    mean_abs_all = np.abs(shap_risk).mean(axis=(0, 2))

shap_risk_imp = pd.DataFrame({
    "feature": risk_feat_names,
    "mean_abs_shap_all_classes": mean_abs_all,
    "mean_abs_shap_severe": np.abs(shap_risk_severe).mean(axis=0),
}).sort_values("mean_abs_shap_all_classes", ascending=False)
shap_risk_imp.to_csv("outputs/tables/shap_importance_risk.csv", index=False)

# Plot Feature Importance (SHAP Bar) + Beeswarm for Quality
fig = plt.figure(figsize=(15.5, 6.8))
ax1 = fig.add_subplot(1, 2, 1)
top18 = shap_risk_imp.head(18).sort_values("mean_abs_shap_all_classes", ascending=True)
ax1.barh(top18["feature"], top18["mean_abs_shap_all_classes"], color="#C83E4D", alpha=0.88)
ax1.set_title(f"Top 18 Drivers of Sleep Disorder Risk\n(Mean |SHAP|, {best_risk_name} Pre-Sleep)", fontweight="bold", fontsize=11.5)
ax1.set_xlabel("Mean |SHAP value| (log-odds impact)")

ax2 = fig.add_subplot(1, 2, 2)
top18_q = shap_q_imp.head(18).sort_values("mean_abs_shap_quality", ascending=True)
ax2.barh(top18_q["feature"], top18_q["mean_abs_shap_quality"], color="#2B6CB0", alpha=0.88)
ax2.set_title(f"Top 18 Drivers of Sleep Quality Score\n(Mean |SHAP|, {best_q_name} Pre-Sleep)", fontweight="bold", fontsize=11.5)
ax2.set_xlabel("Mean |SHAP value| (quality score points)")

plt.tight_layout()
plt.savefig("outputs/figures/09_shap_feature_importance.png")
plt.close()

# SHAP Beeswarm for Sleep Quality (shows directionality!)
plt.figure(figsize=(11, 7.2))
shap.summary_plot(shap_q, X_q_trf, feature_names=q_feat_names, max_display=16, show=False)
plt.title(f"SHAP Beeswarm: Direction of Impact on Sleep Quality ({best_q_name})", fontsize=12.5, fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig("outputs/figures/10_shap_beeswarm_quality.png")
plt.close()

print("\n=== SAVED ALL MODELS & METRICS ===")
print(f"Best Risk (Pre):  {best_risk_name} | Best Risk (Post): {best_post_name}")
print(f"Best Quality:     {best_q_name} | Best Duration: {best_d_name} | Best Rested: {best_r_name}")

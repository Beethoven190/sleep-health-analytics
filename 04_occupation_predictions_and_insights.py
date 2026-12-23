"""
04_occupation_predictions_and_insights.py
Occupation-level ML predictions, calibration check, subgroup trend heatmaps,
counterfactual "What-If" intervention simulations, and K-Means Sleep Persona clustering.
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
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

os.makedirs("outputs/tables", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["savefig.dpi"] = 150

RANDOM_STATE = 42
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
PRE_FEATURES = PRE_NUM + PRE_CAT

def recompute_lifestyle_risk(frame):
    frame["has_mental_health_issue"] = (frame["mental_health_condition"] != "Healthy").astype(int)
    frame["lifestyle_risk_count"] = (
        (frame["caffeine_mg_before_bed"] >= 100).astype(int)
        + (frame["alcohol_units_before_bed"] >= 1).astype(int)
        + (frame["screen_time_before_bed_mins"] >= 60).astype(int)
        + (frame["exercise_day"] == 0).astype(int)
        + (frame["stress_score"] >= 7.0).astype(int)
        + (frame["shift_work"] == 1).astype(int)
    )
    return frame

df = pd.read_csv("sleep_health_cleaned.csv")
df["mod_severe_actual"] = df["sleep_disorder_risk"].isin(["Moderate", "Severe"]).astype(int)

# Recreate exact same holdout split for unbiased Actual vs Predicted evaluation
_, test_idx = train_test_split(
    df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=df["risk_ordinal"]
)
df_test = df.loc[test_idx].copy()

risk_model = joblib.load("outputs/models/risk_pre_best.joblib")
q_model = joblib.load("outputs/models/quality_pre_best.joblib")
d_model = joblib.load("outputs/models/duration_pre_best.joblib")
r_model = joblib.load("outputs/models/rested_pre_best.joblib")

def predict_bundle(frame):
    X = frame[PRE_FEATURES]
    rp = risk_model.predict_proba(X)
    return pd.DataFrame({
        "p_healthy": rp[:, 0],
        "p_mild": rp[:, 1],
        "p_moderate": rp[:, 2],
        "p_severe": rp[:, 3],
        "p_mod_severe": rp[:, 2] + rp[:, 3],
        "pred_quality": np.clip(q_model.predict(X), 1.0, 10.0),
        "pred_duration": np.clip(d_model.predict(X), 3.0, 10.5),
        "p_felt_rested": r_model.predict_proba(X)[:, 1],
    }, index=frame.index)

# ---------------------------------------------------------
# 1. Unbiased Holdout Test-Set Actual vs Predicted by Occupation
# ---------------------------------------------------------
preds_test = predict_bundle(df_test)
df_te_eval = pd.concat([df_test, preds_test], axis=1)

occ_eval = (
    df_te_eval.groupby("occupation")
    .agg(
        test_n=("person_id", "count"),
        actual_sleep_hrs=("sleep_duration_hrs", "mean"),
        pred_sleep_hrs=("pred_duration", "mean"),
        actual_quality=("sleep_quality_score", "mean"),
        pred_quality=("pred_quality", "mean"),
        actual_felt_rested_pct=("felt_rested", lambda s: s.mean() * 100),
        pred_felt_rested_pct=("p_felt_rested", lambda s: s.mean() * 100),
        actual_mod_sev_pct=("mod_severe_actual", lambda s: s.mean() * 100),
        pred_mod_sev_pct=("p_mod_severe", lambda s: s.mean() * 100),
        pred_healthy_pct=("p_healthy", lambda s: s.mean() * 100),
        pred_mild_pct=("p_mild", lambda s: s.mean() * 100),
        pred_moderate_pct=("p_moderate", lambda s: s.mean() * 100),
        pred_severe_pct=("p_severe", lambda s: s.mean() * 100),
    )
    .round(2)
    .sort_values("pred_mod_sev_pct", ascending=False)
)
occ_eval.to_csv("outputs/tables/occupation_predictions_testset.csv")

# Also compute full-dataset predictions for rich subgroup/persona summaries
preds_full = predict_bundle(df)
df_full_pred = pd.concat([df, preds_full], axis=1)

# ---------------------------------------------------------
# 2. Figure 11: Actual vs Predicted Occupation Forecast + Multi-metric Outlook
# ---------------------------------------------------------
occ_ord = occ_eval.sort_values("pred_mod_sev_pct", ascending=True)

fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.8))
fig.suptitle("Predicted Sleep Health Outlook by Occupation (Unseen Test Set, n = 20,000)", fontsize=14.5, fontweight="bold", y=1.02)

y = np.arange(len(occ_ord))
h = 0.36
axes[0].barh(y - h/2, occ_ord["actual_mod_sev_pct"], h, label="Actual", color="#4A5568", alpha=0.85)
axes[0].barh(y + h/2, occ_ord["pred_mod_sev_pct"], h, label="ML Predicted", color="#C83E4D", alpha=0.90)
for i, v in enumerate(occ_ord["pred_mod_sev_pct"]):
    axes[0].text(v + 0.4, i + h/2, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold", color="#8B1E2B")
axes[0].set_yticks(y)
axes[0].set_yticklabels(occ_ord.index)
axes[0].set_xlabel("Moderate + Severe Disorder Risk (%)")
axes[0].set_title("Disorder Risk: Actual vs Predicted", fontweight="bold")
axes[0].set_xlim(0, occ_ord["pred_mod_sev_pct"].max() * 1.25)
axes[0].legend(fontsize=8.5)

axes[1].barh(y - h/2, occ_ord["actual_quality"], h, label="Actual", color="#A0AEC0", alpha=0.9)
axes[1].barh(y + h/2, occ_ord["pred_quality"], h, label="ML Predicted", color="#2B6CB0", alpha=0.9)
for i, v in enumerate(occ_ord["pred_quality"]):
    axes[1].text(v + 0.08, i + h/2, f"{v:.2f}", va="center", fontsize=8, fontweight="bold", color="#1E4E8C")
axes[1].set_yticks(y)
axes[1].set_yticklabels([""] * len(occ_ord))
axes[1].set_xlabel("Sleep Quality Score (1-10)")
axes[1].set_title("Predicted Sleep Quality Score", fontweight="bold")
axes[1].set_xlim(0, 8.2)
axes[1].legend(fontsize=8.5)

bars = axes[2].barh(occ_ord.index, occ_ord["pred_felt_rested_pct"], color=sns.color_palette("RdYlGn", len(occ_ord)), edgecolor="white")
for b, v, d in zip(bars, occ_ord["pred_felt_rested_pct"], occ_ord["pred_sleep_hrs"]):
    axes[2].text(v + 0.8, b.get_y() + b.get_height()/2, f"{v:.1f}% ({d:.1f}h)", va="center", fontsize=8, fontweight="bold")
axes[2].set_yticks(y)
axes[2].set_yticklabels([""] * len(occ_ord))
axes[2].set_xlabel("Predicted Probability of Feeling Rested (%)")
axes[2].set_title("Predicted Felt-Rested % (& Sleep Hrs)", fontweight="bold")
axes[2].set_xlim(0, 96)

plt.tight_layout()
plt.savefig("outputs/figures/11_occupation_ml_predictions.png")
plt.close()

# ---------------------------------------------------------
# 3. Figure 12: Subgroup Risk Heatmaps by Occupation
#    (Day Type, Shift Work, Mental Health Condition)
# ---------------------------------------------------------
occ_order_desc = occ_eval.index.tolist()  # highest risk first

p_day = df_full_pred.pivot_table(index="occupation", columns="day_type", values="p_mod_severe", aggfunc="mean").reindex(occ_order_desc) * 100
p_shift = df_full_pred.pivot_table(index="occupation", columns="shift_work", values="p_mod_severe", aggfunc="mean").reindex(occ_order_desc) * 100
p_shift.columns = ["Regular Hours", "Shift Work"]
p_mh = df_full_pred.pivot_table(index="occupation", columns="mental_health_condition", values="p_mod_severe", aggfunc="mean").reindex(occ_order_desc)[["Healthy", "Anxiety", "Depression", "Both"]] * 100

fig, axes = plt.subplots(1, 3, figsize=(19.5, 7.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.8]})
fig.suptitle("Predicted Moderate + Severe Sleep Disorder Risk (%) — Subgroup Trends by Occupation", fontsize=14.5, fontweight="bold", y=1.02)

sns.heatmap(p_day, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=35, ax=axes[0], cbar=False, linewidths=0.5)
axes[0].set_title("Weekday vs Weekend", fontweight="bold")
axes[0].set_xlabel("")
axes[0].set_ylabel("Occupation")

sns.heatmap(p_shift, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=55, ax=axes[1], cbar=False, linewidths=0.5)
axes[1].set_title("Regular vs Shift Work", fontweight="bold")
axes[1].set_xlabel("")
axes[1].set_ylabel("")
axes[1].set_yticks([])

sns.heatmap(p_mh, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=75, ax=axes[2], cbar_kws={"label": "Predicted Mod+Sev %"}, linewidths=0.5)
axes[2].set_title("By Mental Health Condition", fontweight="bold")
axes[2].set_xlabel("")
axes[2].set_ylabel("")
axes[2].set_yticks([])

plt.tight_layout()
plt.savefig("outputs/figures/12_occupation_subgroup_heatmaps.png")
plt.close()

# Save subgroup tables
subgroup_out = pd.concat([
    p_day.add_prefix("Day_"),
    p_shift.add_prefix("Schedule_"),
    p_mh.add_prefix("MH_"),
], axis=1).round(2)
subgroup_out.to_csv("outputs/tables/occupation_subgroup_risk_predictions.csv")

# ---------------------------------------------------------
# 4. Counterfactual "What-If" Intervention Simulation per Occupation
# ---------------------------------------------------------
print(">>> Running counterfactual What-If simulations across 12 occupations...")
# Use test set (20k rows) so interventions are evaluated out-of-sample!
scenarios = {}

s_base = df_test.copy()
scenarios["Baseline"] = s_base

s_stress = df_test.copy()
s_stress["stress_score"] = (s_stress["stress_score"] - 1.5).clip(lower=1.0)
scenarios["Stress -1.5"] = recompute_lifestyle_risk(s_stress)

s_work = df_test.copy()
s_work["work_hours_that_day"] = s_work["work_hours_that_day"].clip(upper=8.0)
scenarios["Work ≤8h"] = recompute_lifestyle_risk(s_work)

s_hyg = df_test.copy()
s_hyg["caffeine_mg_before_bed"] = 0
s_hyg["alcohol_units_before_bed"] = 0
s_hyg["screen_time_before_bed_mins"] = s_hyg["screen_time_before_bed_mins"].clip(upper=30)
scenarios["Bedtime Hygiene"] = recompute_lifestyle_risk(s_hyg)

s_ex = df_test.copy()
s_ex["exercise_day"] = 1
s_ex["steps_that_day"] = (s_ex["steps_that_day"] + 2000).clip(upper=20000)
scenarios["Exercise +2k Steps"] = recompute_lifestyle_risk(s_ex)

s_all = df_test.copy()
s_all["stress_score"] = (s_all["stress_score"] - 1.5).clip(lower=1.0)
s_all["work_hours_that_day"] = s_all["work_hours_that_day"].clip(upper=8.0)
s_all["caffeine_mg_before_bed"] = 0
s_all["alcohol_units_before_bed"] = 0
s_all["screen_time_before_bed_mins"] = s_all["screen_time_before_bed_mins"].clip(upper=30)
s_all["exercise_day"] = 1
s_all["steps_that_day"] = (s_all["steps_that_day"] + 2000).clip(upper=20000)
scenarios["Combined Healthy"] = recompute_lifestyle_risk(s_all)

sim_records = []
for sc_name, sc_df in scenarios.items():
    pr = predict_bundle(sc_df)
    tmp = pd.concat([sc_df[["occupation"]], pr], axis=1)
    g = tmp.groupby("occupation").agg(
        mod_sev_pct=("p_mod_severe", lambda s: s.mean() * 100),
        quality=("pred_quality", "mean"),
        duration=("pred_duration", "mean"),
        felt_rested_pct=("p_felt_rested", lambda s: s.mean() * 100),
    ).reset_index()
    g["scenario"] = sc_name
    sim_records.append(g)

sim_df = pd.concat(sim_records, ignore_index=True)
sim_pivot_risk = sim_df.pivot(index="occupation", columns="scenario", values="mod_sev_pct").reindex(occ_order_desc)
sim_pivot_risk = sim_pivot_risk[["Baseline", "Stress -1.5", "Work ≤8h", "Bedtime Hygiene", "Exercise +2k Steps", "Combined Healthy"]]
sim_pivot_risk["Risk_Drop_pp"] = sim_pivot_risk["Baseline"] - sim_pivot_risk["Combined Healthy"]
sim_pivot_risk["Rel_Reduction_pct"] = (sim_pivot_risk["Risk_Drop_pp"] / sim_pivot_risk["Baseline"] * 100)
sim_pivot_risk.round(2).to_csv("outputs/tables/whatif_risk_simulation.csv")

sim_pivot_q = sim_df.pivot(index="occupation", columns="scenario", values="quality").reindex(occ_order_desc)
sim_pivot_q = sim_pivot_q[["Baseline", "Stress -1.5", "Work ≤8h", "Bedtime Hygiene", "Exercise +2k Steps", "Combined Healthy"]]
sim_pivot_q["Quality_Gain"] = sim_pivot_q["Combined Healthy"] - sim_pivot_q["Baseline"]
sim_pivot_q.round(2).to_csv("outputs/tables/whatif_quality_simulation.csv")

# Figure 13: What-If Intervention Simulation
fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.8))
fig.suptitle("What-If ML Simulation: Impact of Lifestyle & Workload Interventions per Occupation", fontsize=14, fontweight="bold", y=1.02)

# Panel A: Baseline vs Combined Healthy risk reduction
plot_r = sim_pivot_risk.sort_values("Baseline", ascending=True)
y = np.arange(len(plot_r))
axes[0].hlines(y, plot_r["Combined Healthy"], plot_r["Baseline"], color="#A0AEC0", linewidth=2.5, zorder=1)
axes[0].scatter(plot_r["Baseline"], y, color="#C83E4D", s=110, zorder=2, label="Baseline Predicted Risk")
axes[0].scatter(plot_r["Combined Healthy"], y, color="#2E9E6B", s=110, zorder=2, label="Combined Healthy Intervention")
for i, (b, c, rel) in enumerate(zip(plot_r["Baseline"], plot_r["Combined Healthy"], plot_r["Rel_Reduction_pct"])):
    axes[0].text(b + 0.5, i, f"{b:.1f}% → {c:.1f}% (-{rel:.0f}%)", va="center", fontsize=8, fontweight="bold", color="#2D3748")
axes[0].set_yticks(y)
axes[0].set_yticklabels(plot_r.index)
axes[0].set_xlabel("Predicted Moderate + Severe Disorder Risk (%)")
axes[0].set_title("Risk Reduction: Baseline vs Combined Intervention", fontweight="bold")
axes[0].set_xlim(0, plot_r["Baseline"].max() * 1.48)
axes[0].legend(loc="lower right", fontsize=8.5)

# Panel B: Breakdown of risk reduction (pp) by individual intervention for top 6 highest-risk occupations
top6 = occ_order_desc[:6]
delta_cols = ["Stress -1.5", "Bedtime Hygiene", "Work ≤8h", "Exercise +2k Steps"]
delta_df = pd.DataFrame({c: sim_pivot_risk.loc[top6, "Baseline"] - sim_pivot_risk.loc[top6, c] for c in delta_cols})
delta_df.plot(kind="bar", ax=axes[1], color=["#DD6B20", "#805AD5", "#3182CE", "#2E9E6B"], edgecolor="white", width=0.78)
axes[1].axhline(0, color="#1A202C", linewidth=0.8)
axes[1].set_title("Risk Reduction (percentage points) by Single Lever\n(Top 6 Highest-Risk Occupations)", fontweight="bold")
axes[1].set_ylabel("Reduction in Mod+Severe Risk (pp)")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=18)
axes[1].legend(title="Intervention", fontsize=8.5)

plt.tight_layout()
plt.savefig("outputs/figures/13_whatif_interventions.png")
plt.close()

# ---------------------------------------------------------
# 5. Bonus Deep Insight: K-Means Sleep Persona Clustering (k=4)
# ---------------------------------------------------------
print(">>> Running K-Means Sleep Persona Clustering (k=4)...")
cluster_features = [
    "sleep_duration_hrs", "sleep_quality_score", "stress_score", "work_hours_that_day",
    "caffeine_mg_before_bed", "alcohol_units_before_bed", "screen_time_before_bed_mins",
    "exercise_day", "wake_episodes_per_night", "sleep_latency_mins",
]
scaler = StandardScaler()
X_cl = scaler.fit_transform(df[cluster_features])
km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
df["cluster"] = km.fit_predict(X_cl)

cl_prof = df.groupby("cluster").agg(
    count=("person_id", "count"),
    avg_sleep_hrs=("sleep_duration_hrs", "mean"),
    avg_quality=("sleep_quality_score", "mean"),
    avg_stress=("stress_score", "mean"),
    avg_work_hrs=("work_hours_that_day", "mean"),
    avg_caffeine=("caffeine_mg_before_bed", "mean"),
    avg_alcohol=("alcohol_units_before_bed", "mean"),
    avg_screen=("screen_time_before_bed_mins", "mean"),
    pct_exercise=("exercise_day", lambda s: s.mean() * 100),
    pct_shift=("shift_work", lambda s: s.mean() * 100),
    pct_mod_severe=("mod_severe_actual", lambda s: s.mean() * 100),
    pct_felt_rested=("felt_rested", lambda s: s.mean() * 100),
).round(2)

# Assign intuitive data-driven names based on centroids
used = set()
persona_map = {}
# Highest stress/lowest quality = "Stressed Overworked"
c_worst = cl_prof["avg_quality"].idxmin()
persona_map[c_worst] = "High-Stress Short Sleepers"
used.add(c_worst)
# Highest quality = "Well-Rested Balanced"
c_best = cl_prof.drop(index=list(used))["avg_quality"].idxmax()
persona_map[c_best] = "Well-Rested & Balanced"
used.add(c_best)
# Remaining 2: compare caffeine/alcohol/screen (Stimulant/Screen Night Owls vs Moderate Active)
rem = cl_prof.drop(index=list(used))
c_stim = (rem["avg_caffeine"] / 100 + rem["avg_alcohol"] + rem["avg_screen"] / 60).idxmax()
persona_map[c_stim] = "High-Caffeine Stimulant Users"
used.add(c_stim)
c_last = [c for c in cl_prof.index if c not in used][0]
persona_map[c_last] = "Heavy-Screen Night Owls"

df["persona"] = df["cluster"].map(persona_map)
cl_prof["persona"] = cl_prof.index.map(persona_map)
cl_prof = cl_prof.sort_values("pct_mod_severe", ascending=False)
cl_prof.to_csv("outputs/tables/sleep_personas_summary.csv", index=False)

ct_persona = (pd.crosstab(df["occupation"], df["persona"], normalize="index") * 100)
persona_order = cl_prof["persona"].tolist()
ct_persona = ct_persona[persona_order].reindex(occ_order_desc)
ct_persona.round(2).to_csv("outputs/tables/occupation_by_persona_pct.csv")

# Figure 14: Sleep Personas by Occupation
fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.6), gridspec_kw={"width_ratios": [1.5, 1.0]})
fig.suptitle("Unsupervised Sleep Personas (K-Means, k = 4) Across Occupations", fontsize=14.5, fontweight="bold", y=1.02)

p_colors = ["#C83E4D", "#F0803C", "#4299E1", "#2E9E6B"]
left = np.zeros(len(ct_persona))
for persona, clr in zip(persona_order, p_colors):
    vals = ct_persona[persona].values
    axes[0].barh(ct_persona.index, vals, left=left, color=clr, edgecolor="white", label=persona)
    for i, (v, l) in enumerate(zip(vals, left)):
        if v >= 7.0:
            axes[0].text(l + v/2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    left += vals
axes[0].invert_yaxis()
axes[0].set_xlim(0, 100)
axes[0].set_xlabel("Share of Occupation (%)")
axes[0].set_title("Persona Mix by Occupation", fontweight="bold")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=True, fontsize=8.5)

# Panel B: Persona normalized profile heatmap
hm_cols = ["avg_sleep_hrs", "avg_quality", "avg_stress", "avg_work_hrs", "avg_caffeine", "avg_alcohol", "avg_screen", "pct_mod_severe"]
hm_data = cl_prof.set_index("persona")[hm_cols]
hm_z = (hm_data - hm_data.mean()) / hm_data.std()
hm_labels = ["Sleep Hrs", "Quality", "Stress", "Work Hrs", "Caffeine", "Alcohol", "Screen", "Mod+Sev%"]
sns.heatmap(hm_z, annot=hm_data.round(1).values, fmt=".1f", cmap="RdBu_r", center=0,
            xticklabels=hm_labels, linewidths=0.5, ax=axes[1], cbar_kws={"label": "Relative z-score"})
axes[1].set_title("Persona Centroids (Raw Values Shown)", fontweight="bold")
axes[1].set_ylabel("")
plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right", fontsize=8.5)

plt.tight_layout()
plt.savefig("outputs/figures/14_sleep_personas_clustering.png")
plt.close()

# ---------------------------------------------------------
# 6. Print Full Results Summary
# ---------------------------------------------------------
print("\n=== UNBIASED TEST-SET OCCUPATION PREDICTIONS ===")
print(occ_eval[["test_n", "actual_sleep_hrs", "pred_sleep_hrs", "actual_quality", "pred_quality", "actual_mod_sev_pct", "pred_mod_sev_pct", "pred_severe_pct", "pred_felt_rested_pct"]].to_string())

print("\n=== WHAT-IF RISK SIMULATION (Predicted Mod+Severe %) ===")
print(sim_pivot_risk.round(2).to_string())

print("\n=== WHAT-IF QUALITY SIMULATION (Predicted Sleep Quality 1-10) ===")
print(sim_pivot_q.round(2).to_string())

print("\n=== K-MEANS SLEEP PERSONAS ===")
print(cl_prof[["persona", "count", "avg_sleep_hrs", "avg_quality", "avg_stress", "avg_work_hrs", "avg_caffeine", "avg_alcohol", "avg_screen", "pct_mod_severe", "pct_felt_rested"]].to_string(index=False))

print("\n=== OCCUPATION × PERSONA MIX (%) ===")
print(ct_persona.round(1).to_string())

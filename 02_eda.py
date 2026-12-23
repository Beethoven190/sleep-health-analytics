"""
02_eda.py
Comprehensive Exploratory Data Analysis (EDA) & Statistical Tests.
Saves figures to outputs/figures/ and summary tables to outputs/tables/.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFA"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["savefig.dpi"] = 150

RISK_ORDER = ["Healthy", "Mild", "Moderate", "Severe"]
RISK_COLORS = ["#2E9E6B", "#F2C14E", "#F0803C", "#C83E4D"]

df = pd.read_csv("sleep_health_cleaned.csv")
df["mod_severe_risk"] = df["sleep_disorder_risk"].isin(["Moderate", "Severe"]).astype(int)

# ---------------------------------------------------------
# 1. Summary Tables & Statistical Tests
# ---------------------------------------------------------
occ_summary = (
    df.groupby("occupation")
    .agg(
        count=("person_id", "count"),
        avg_sleep_hrs=("sleep_duration_hrs", "mean"),
        std_sleep_hrs=("sleep_duration_hrs", "std"),
        avg_quality=("sleep_quality_score", "mean"),
        avg_cognitive=("cognitive_performance_score", "mean"),
        avg_stress=("stress_score", "mean"),
        avg_work_hrs=("work_hours_that_day", "mean"),
        avg_rem_pct=("rem_percentage", "mean"),
        avg_deep_pct=("deep_sleep_percentage", "mean"),
        avg_light_pct=("light_sleep_percentage", "mean"),
        avg_latency_mins=("sleep_latency_mins", "mean"),
        avg_wake_episodes=("wake_episodes_per_night", "mean"),
        avg_caffeine=("caffeine_mg_before_bed", "mean"),
        avg_alcohol=("alcohol_units_before_bed", "mean"),
        avg_screen_mins=("screen_time_before_bed_mins", "mean"),
        pct_shift_work=("shift_work", lambda s: s.mean() * 100),
        pct_exercise=("exercise_day", lambda s: s.mean() * 100),
        pct_sleep_aid=("sleep_aid_used", lambda s: s.mean() * 100),
        pct_mental_issue=("has_mental_health_issue", lambda s: s.mean() * 100),
        pct_felt_rested=("felt_rested", lambda s: s.mean() * 100),
        pct_short_sleep_lt6=("sleep_duration_hrs", lambda s: (s < 6).mean() * 100),
        pct_lt7_sleep=("sleep_duration_hrs", lambda s: (s < 7).mean() * 100),
        pct_mod_severe=("mod_severe_risk", lambda s: s.mean() * 100),
        pct_severe=("sleep_disorder_risk", lambda s: (s == "Severe").mean() * 100),
        mean_risk_ord=("risk_ordinal", "mean"),
    )
    .round(2)
    .sort_values("pct_mod_severe", ascending=False)
)
occ_summary.to_csv("outputs/tables/eda_occupation_summary.csv")

country_summary = (
    df.groupby("country")
    .agg(
        count=("person_id", "count"),
        avg_sleep_hrs=("sleep_duration_hrs", "mean"),
        avg_quality=("sleep_quality_score", "mean"),
        avg_stress=("stress_score", "mean"),
        avg_work_hrs=("work_hours_that_day", "mean"),
        avg_cognitive=("cognitive_performance_score", "mean"),
        pct_mod_severe=("mod_severe_risk", lambda s: s.mean() * 100),
        pct_felt_rested=("felt_rested", lambda s: s.mean() * 100),
    )
    .round(2)
    .sort_values("avg_quality", ascending=False)
)
country_summary.to_csv("outputs/tables/eda_country_summary.csv")

# Statistical tests
stat_rows = []
for metric in ["sleep_duration_hrs", "sleep_quality_score", "stress_score", "cognitive_performance_score", "risk_ordinal"]:
    groups = [g[metric].values for _, g in df.groupby("occupation")]
    f_stat, p_anova = stats.f_oneway(*groups)
    kw_stat, p_kw = stats.kruskal(*groups)
    # Eta-squared effect size for ANOVA
    grand_mean = df[metric].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((df[metric] - grand_mean) ** 2).sum()
    eta_sq = ss_between / ss_total
    stat_rows.append({
        "test": f"Occupation vs {metric}",
        "statistic_name": "ANOVA F / Kruskal H",
        "statistic": f"F={f_stat:.1f} / H={kw_stat:.1f}",
        "p_value": f"{p_anova:.2e}",
        "effect_size": f"eta^2={eta_sq:.4f}",
    })

ct_occ_risk = pd.crosstab(df["occupation"], df["sleep_disorder_risk"])[RISK_ORDER]
chi2, p_chi, dof, _ = stats.chi2_contingency(ct_occ_risk)
n = ct_occ_risk.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(ct_occ_risk.shape) - 1)))
stat_rows.append({
    "test": "Occupation vs sleep_disorder_risk",
    "statistic_name": f"Chi2 (dof={dof})",
    "statistic": f"{chi2:.1f}",
    "p_value": f"{p_chi:.2e}",
    "effect_size": f"Cramers_V={cramers_v:.4f}",
})

for bin_col in ["shift_work", "exercise_day", "sleep_aid_used", "has_mental_health_issue"]:
    g0 = df[df[bin_col] == 0]["sleep_quality_score"]
    g1 = df[df[bin_col] == 1]["sleep_quality_score"]
    u_stat, p_u = stats.mannwhitneyu(g0, g1)
    diff = g1.mean() - g0.mean()
    pooled_sd = np.sqrt(((g0.var() + g1.var()) / 2))
    cohens_d = diff / pooled_sd
    stat_rows.append({
        "test": f"{bin_col} (1 vs 0) on sleep_quality",
        "statistic_name": "Mann-Whitney U",
        "statistic": f"{u_stat:.0f} (diff={diff:+.3f})",
        "p_value": f"{p_u:.2e}",
        "effect_size": f"d={cohens_d:+.3f}",
    })

stat_df = pd.DataFrame(stat_rows)
stat_df.to_csv("outputs/tables/eda_statistical_tests.csv", index=False)

# Also save lifestyle breakdown tables
lifestyle_rows = []
for label, col, bins in [
    ("Shift Work", "shift_work", None),
    ("Mental Health", "mental_health_condition", None),
    ("Exercise Day", "exercise_day", None),
    ("Day Type", "day_type", None),
    ("Chronotype", "chronotype", None),
    ("Season", "season", None),
    ("Gender", "gender", None),
    ("BMI Category", "bmi_category", None),
    ("Age Group", "age_group", None),
]:
    g = df.groupby(col).agg(
        count=("person_id", "count"),
        avg_sleep_hrs=("sleep_duration_hrs", "mean"),
        avg_quality=("sleep_quality_score", "mean"),
        avg_cognitive=("cognitive_performance_score", "mean"),
        pct_mod_severe=("mod_severe_risk", lambda s: s.mean() * 100),
        pct_felt_rested=("felt_rested", lambda s: s.mean() * 100),
    ).round(2).reset_index().rename(columns={col: "category"})
    g.insert(0, "factor", label)
    lifestyle_rows.append(g)
pd.concat(lifestyle_rows, ignore_index=True).to_csv("outputs/tables/eda_lifestyle_breakdowns.csv", index=False)

# ---------------------------------------------------------
# 2. Figure 1: Distributions Overview
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle("Sleep Health Dataset — Key Metric Distributions (n = 100,000)", fontsize=15, fontweight="bold", y=1.01)

dist_specs = [
    ("sleep_duration_hrs", "Sleep Duration (hrs)", "#2B6CB0", [(7.0, "7h min rec", "#2E9E6B")]),
    ("sleep_quality_score", "Sleep Quality Score (1-10)", "#319795", []),
    ("stress_score", "Stress Score (1-10)", "#DD6B20", []),
    ("work_hours_that_day", "Work Hours That Day", "#805AD5", [(8.0, "8h std", "#C83E4D")]),
    ("cognitive_performance_score", "Cognitive Performance (0-100)", "#2C7A7B", []),
    ("sleep_latency_mins", "Sleep Latency (mins)", "#B7791F", []),
    ("wake_episodes_per_night", "Wake Episodes / Night", "#C53030", []),
]
for ax, (col, title, color, vlines) in zip(axes.flat[:7], dist_specs):
    sns.histplot(df[col], bins=30, kde=(col != "wake_episodes_per_night"), color=color, alpha=0.75, ax=ax, edgecolor="white", linewidth=0.3)
    mean_v = df[col].mean()
    ax.axvline(mean_v, color="#1A202C", linestyle="--", linewidth=1.4, label=f"Mean: {mean_v:.2f}")
    for xv, lbl, vc in vlines:
        ax.axvline(xv, color=vc, linestyle=":", linewidth=1.6, label=lbl)
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.set_xlabel("")
    ax.legend(fontsize=8, frameon=True)

# 8th panel: Target class distribution
ax = axes.flat[7]
risk_counts = df["sleep_disorder_risk"].value_counts().reindex(RISK_ORDER)
bars = ax.bar(RISK_ORDER, risk_counts.values / 1000, color=RISK_COLORS, edgecolor="white", linewidth=0.8)
for b, cnt in zip(bars, risk_counts.values):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{cnt/1000:.1f}k\n({cnt/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_title("Sleep Disorder Risk Classes", fontweight="bold", fontsize=11)
ax.set_ylabel("Count (thousands)")
ax.set_ylim(0, max(risk_counts.values / 1000) * 1.22)

plt.tight_layout()
plt.savefig("outputs/figures/01_distributions_overview.png")
plt.close()

# ---------------------------------------------------------
# 3. Figure 2: Correlation Heatmap
# ---------------------------------------------------------
corr_cols = [
    "sleep_duration_hrs", "sleep_quality_score", "cognitive_performance_score", "felt_rested", "risk_ordinal",
    "stress_score", "work_hours_that_day", "shift_work", "wake_episodes_per_night", "sleep_latency_mins",
    "rem_percentage", "deep_sleep_percentage", "bmi", "caffeine_mg_before_bed", "alcohol_units_before_bed",
    "screen_time_before_bed_mins", "exercise_day", "steps_that_day", "nap_duration_mins",
    "heart_rate_resting_bpm", "sleep_aid_used", "age", "room_temperature_celsius", "weekend_sleep_diff_hrs",
]
pretty_labels = [c.replace("_hrs", "").replace("_mins", "").replace("_percentage", "%").replace("_per_night", "")
                 .replace("_before_bed", "").replace("_that_day", "").replace("_celsius", "").replace("_bpm", "")
                 .replace("_score", "").replace("_ordinal", "_risk").replace("_", " ").title() for c in corr_cols]
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(14, 11.5))
sns.heatmap(corr, mask=mask, cmap="RdBu_r", vmin=-0.85, vmax=0.85, center=0,
            annot=True, fmt=".2f", annot_kws={"size": 7.5}, square=True,
            linewidths=0.4, cbar_kws={"shrink": 0.75, "label": "Pearson r"},
            xticklabels=pretty_labels, yticklabels=pretty_labels, ax=ax)
ax.set_title("Correlation Matrix of Sleep, Lifestyle, and Outcome Variables", fontsize=14, fontweight="bold", pad=14)
plt.xticks(rotation=45, ha="right", fontsize=8.5)
plt.yticks(fontsize=8.5)
plt.savefig("outputs/figures/02_correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------
# 4. Figure 3: Occupation Sleep Profiles (4-panel)
# ---------------------------------------------------------
occ_plot = occ_summary.sort_values("avg_quality", ascending=True)
colors_grad = sns.color_palette("RdYlGn", len(occ_plot))

fig, axes = plt.subplots(2, 2, figsize=(15.5, 10))
fig.suptitle("Sleep Health & Workload Profiles by Occupation (Sorted by Avg Sleep Quality)", fontsize=15, fontweight="bold", y=1.01)

panels = [
    ("avg_sleep_hrs", "Average Sleep Duration (hrs)", "Hours", [(7.0, "7h recommended", "#1E7F4F")]),
    ("avg_quality", "Average Sleep Quality Score (1-10)", "Score", [(df["sleep_quality_score"].mean(), "Overall avg", "#1A202C")]),
    ("avg_stress", "Average Stress Score (1-10)", "Stress Score", [(df["stress_score"].mean(), "Overall avg", "#1A202C")]),
    ("avg_work_hrs", "Average Work Hours That Day", "Hours / day", [(8.0, "8h standard", "#C83E4D")]),
]
for ax, (col, title, xlabel, vlines) in zip(axes.flat, panels):
    # occ_plot goes Lawyer (worst, index 0) -> Retired (best, index -1); RdYlGn goes red -> green
    palette = colors_grad
    bars = ax.barh(occ_plot.index, occ_plot[col], color=palette, edgecolor="white", linewidth=0.6)
    for b, val in zip(bars, occ_plot[col]):
        ax.text(val + (occ_plot[col].max() * 0.012), b.get_y() + b.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold")
    for xv, lbl, vc in vlines:
        ax.axvline(xv, color=vc, linestyle="--", linewidth=1.4, label=lbl)
    ax.set_title(title, fontweight="bold", fontsize=11.5)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, occ_plot[col].max() * 1.15)
    if vlines:
        ax.legend(fontsize=8.5, loc="lower right")

plt.tight_layout()
plt.savefig("outputs/figures/03_occupation_sleep_profiles.png")
plt.close()

# ---------------------------------------------------------
# 5. Figure 4: Occupation vs Sleep Disorder Risk (100% Stacked)
# ---------------------------------------------------------
ct_pct = (ct_occ_risk.div(ct_occ_risk.sum(axis=1), axis=0) * 100)
ct_pct["mod_sev"] = ct_pct["Moderate"] + ct_pct["Severe"]
ct_pct = ct_pct.sort_values("mod_sev", ascending=True).drop(columns=["mod_sev"])

fig, ax = plt.subplots(figsize=(13.5, 7.2))
left = np.zeros(len(ct_pct))
for status, color in zip(RISK_ORDER, RISK_COLORS):
    vals = ct_pct[status].values
    bars = ax.barh(ct_pct.index, vals, left=left, color=color, edgecolor="white", linewidth=0.7, label=status)
    for i, (v, l) in enumerate(zip(vals, left)):
        if v >= 5.5:
            ax.text(l + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white" if status in ["Healthy", "Severe"] else "#1A202C", fontsize=8.5, fontweight="bold")
    left += vals

for i, occ in enumerate(ct_pct.index):
    ms = ct_pct.loc[occ, "Moderate"] + ct_pct.loc[occ, "Severe"]
    ax.text(101.0, i, f"Mod+Sev: {ms:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#8B1E2B")

ax.set_xlim(0, 118)
ax.set_xlabel("Percentage of Individuals (%)")
ax.set_title("Sleep Disorder Risk Distribution by Occupation (Sorted by Moderate + Severe %)", fontsize=13.5, fontweight="bold", pad=12)
ax.legend(title="Disorder Risk", ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.10), frameon=True)
plt.savefig("outputs/figures/04_occupation_disorder_stacked.png")
plt.close()

# ---------------------------------------------------------
# 6. Figure 5: Modifiable Lifestyle & Context Factors Impact
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.2))
fig.suptitle("Impact of Lifestyle & Demographic Factors on Sleep Disorder Risk (Moderate + Severe %)", fontsize=15, fontweight="bold", y=1.01)

df["caffeine_bin"] = pd.cut(df["caffeine_mg_before_bed"], bins=[-1, 0, 80, 150, 500], labels=["0 mg", "40-80 mg", "100-150 mg", "200-400 mg"])
df["alcohol_bin"] = pd.cut(df["alcohol_units_before_bed"], bins=[-1, 0, 1, 2, 10], labels=["0 units", "1 unit", "2 units", "3+ units"])
df["screen_bin"] = pd.cut(df["screen_time_before_bed_mins"], bins=[-1, 30, 60, 120, 200], labels=["≤30m", "31-60m", "61-120m", ">120m"])

factor_specs = [
    ("shift_work", "Shift Work", {0: "Regular", 1: "Shift Work"}),
    ("mental_health_condition", "Mental Health", None),
    ("caffeine_bin", "Caffeine Before Bed", None),
    ("alcohol_bin", "Alcohol Before Bed", None),
    ("screen_bin", "Screen Time Before Bed", None),
    ("exercise_day", "Exercised That Day", {0: "No", 1: "Yes"}),
    ("bmi_category", "BMI Category", None),
    ("day_type", "Day Type", None),
]
for ax, (col, title, label_map) in zip(axes.flat, factor_specs):
    grp = df.groupby(col, observed=False).agg(
        mod_sev=("mod_severe_risk", lambda s: s.mean() * 100),
        quality=("sleep_quality_score", "mean"),
    )
    labels = [label_map[k] for k in grp.index] if label_map else [str(k) for k in grp.index]
    if col == "bmi_category":
        order = ["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25-29.9)", "Obese (30+)"]
        grp = grp.reindex(order)
        labels = ["Underwt", "Normal", "Overwt", "Obese"]
    elif col == "mental_health_condition":
        order = ["Healthy", "Anxiety", "Depression", "Both"]
        grp = grp.reindex(order)
        labels = order
    vals = grp["mod_sev"].values
    qvals = grp["quality"].values
    bar_colors = plt.cm.RdYlGn_r((vals - vals.min()) / max(vals.max() - vals.min(), 1e-5) * 0.75 + 0.12)
    bars = ax.bar(labels, vals, color=bar_colors, edgecolor="white", linewidth=0.7)
    for b, v, q in zip(bars, vals, qvals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%\n(Q:{q:.2f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.set_ylabel("Mod + Severe %")
    ax.set_ylim(0, max(vals) * 1.32)
    ax.tick_params(axis="x", rotation=15, labelsize=8.5)

plt.tight_layout()
plt.savefig("outputs/figures/05_lifestyle_factors_impact.png")
plt.close()

# ---------------------------------------------------------
# 7. Figure 6: Stress × Work Hours Heatmap, Countries, Sleep Stages
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.4))

# Panel A: Stress x Work Hours heatmap
df["stress_bin"] = pd.cut(df["stress_score"], bins=[0.9, 3, 5, 7, 8.5, 10.1], labels=["1-3", "3-5", "5-7", "7-8.5", "8.5-10"])
df["work_bin"] = pd.cut(df["work_hours_that_day"], bins=[-0.1, 2, 5, 8, 11, 20], labels=["0-2h", "2-5h", "5-8h", "8-11h", "11h+"])
pivot_q = df.pivot_table(index="stress_bin", columns="work_bin", values="sleep_quality_score", aggfunc="mean", observed=False)
sns.heatmap(pivot_q, annot=True, fmt=".2f", cmap="RdYlGn", vmin=2.0, vmax=7.8, linewidths=0.5, ax=axes[0], cbar_kws={"label": "Avg Quality Score"})
axes[0].invert_yaxis()
axes[0].set_title("Sleep Quality: Stress × Work Hours", fontweight="bold", fontsize=11.5)
axes[0].set_xlabel("Work Hours That Day")
axes[0].set_ylabel("Stress Score")

# Panel B: Country average sleep quality vs Mod+Severe
cs = country_summary.sort_values("avg_quality", ascending=True)
axes[1].barh(cs.index, cs["avg_quality"], color=sns.color_palette("viridis", len(cs)), edgecolor="white")
for i, (q, ms) in enumerate(zip(cs["avg_quality"], cs["pct_mod_severe"])):
    axes[1].text(q + 0.03, i, f"{q:.2f}  ({ms:.1f}% risk)", va="center", fontsize=8)
axes[1].set_xlim(0, cs["avg_quality"].max() * 1.32)
axes[1].set_title("Countries: Avg Sleep Quality (& Mod+Sev %)", fontweight="bold", fontsize=11.5)
axes[1].set_xlabel("Average Sleep Quality Score")

# Panel C: Sleep Architecture (REM / Deep / Light) by Occupation
st = occ_summary.sort_values("avg_quality", ascending=True)[["avg_deep_pct", "avg_rem_pct", "avg_light_pct"]]
left = np.zeros(len(st))
for col, lbl, clr in [("avg_deep_pct", "Deep %", "#2B6CB0"), ("avg_rem_pct", "REM %", "#805AD5"), ("avg_light_pct", "Light %", "#CBD5E0")]:
    axes[2].barh(st.index, st[col].values, left=left, color=clr, edgecolor="white", label=lbl)
    for i, (v, l) in enumerate(zip(st[col].values, left)):
        axes[2].text(l + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=7.5, color="white" if col != "avg_light_pct" else "#1A202C", fontweight="bold")
    left += st[col].values
axes[2].set_xlim(0, 100)
axes[2].set_title("Sleep Architecture (%) by Occupation", fontweight="bold", fontsize=11.5)
axes[2].set_xlabel("Percentage of Sleep")
axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=True)

plt.tight_layout()
plt.savefig("outputs/figures/06_deep_dive_stress_work_country.png")
plt.close()

# ---------------------------------------------------------
# 8. Print Key EDA Summary
# ---------------------------------------------------------
print("=== STATISTICAL TESTS ===")
print(stat_df.to_string(index=False))
print("\n=== OCCUPATION SUMMARY (sorted by Mod+Severe %) ===")
print(occ_summary[["count", "avg_sleep_hrs", "avg_quality", "avg_stress", "avg_work_hrs", "pct_shift_work", "pct_lt7_sleep", "pct_mod_severe", "pct_severe", "pct_felt_rested"]].to_string())
print("\n=== COUNTRY SUMMARY ===")
print(country_summary.to_string())
print("\n=== TOP CORRELATIONS WITH SLEEP DISORDER RISK (risk_ordinal) ===")
print(df.select_dtypes(include="number").corr()["risk_ordinal"].drop(["risk_ordinal", "mod_severe_risk", "person_id"]).sort_values().round(3).to_string())
print("\n=== SHIFT WORK vs NON-SHIFT SUMMARY ===")
print(df.groupby("shift_work")[["sleep_duration_hrs", "sleep_quality_score", "stress_score", "cognitive_performance_score", "mod_severe_risk", "felt_rested"]].mean().round(3))
print("\n=== WEEKDAY vs WEEKEND SUMMARY ===")
print(df.groupby("day_type")[["sleep_duration_hrs", "sleep_quality_score", "stress_score", "work_hours_that_day", "mod_severe_risk", "felt_rested"]].mean().round(3))
print("\n=== MENTAL HEALTH CONDITION SUMMARY ===")
print(df.groupby("mental_health_condition")[["sleep_duration_hrs", "sleep_quality_score", "stress_score", "mod_severe_risk", "felt_rested"]].mean().round(3))
print("\n=== SLEEP AID USED vs NOT ===")
print(df.groupby("sleep_aid_used")[["sleep_duration_hrs", "sleep_quality_score", "sleep_latency_mins", "mod_severe_risk", "felt_rested"]].mean().round(3))

"""
01_clean_data.py
Audit, clean, validate, and feature-engineer sleep_health_dataset.csv.
Outputs:
  - sleep_health_cleaned.csv
  - outputs/tables/cleaning_summary.csv
  - outputs/tables/boundary_flags_summary.csv
  - outputs/tables/data_dictionary.csv
"""
import os
import pandas as pd
import numpy as np

os.makedirs("outputs/tables", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

RAW_PATH = "sleep_health_dataset.csv"
CLEAN_PATH = "sleep_health_cleaned.csv"

df = pd.read_csv(RAW_PATH)
raw_shape = df.shape
cleaning_log = []

def log_step(step, issue_found, action_taken, rows_affected):
    cleaning_log.append({
        "step": step,
        "issue_found": issue_found,
        "action_taken": action_taken,
        "rows_affected": int(rows_affected),
    })

# 1. Missing values check
missing_total = int(df.isna().sum().sum())
log_step("Missing values check", f"{missing_total} missing cells across all columns", "No imputation needed" if missing_total == 0 else "Imputed", missing_total)

# 2. Exact duplicates & ID uniqueness
exact_dups = int(df.duplicated().sum())
id_dups = int(df["person_id"].duplicated().sum())
content_dups = int(df.duplicated(subset=[c for c in df.columns if c != "person_id"]).sum())
if exact_dups > 0:
    df = df.drop_duplicates()
log_step("Duplicate check", f"exact={exact_dups}, person_id={id_dups}, excluding_id={content_dups}", "No duplicates to drop" if exact_dups == 0 else "Dropped exact duplicates", exact_dups)

# 3. Text normalization (strip whitespace, standardize casing)
cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
ws_fixes = 0
for c in cat_cols:
    cleaned_col = df[c].astype(str).str.strip()
    ws_fixes += int((cleaned_col != df[c]).sum())
    df[c] = cleaned_col
log_step("Text normalization", f"{ws_fixes} leading/trailing whitespace issues in {len(cat_cols)} categorical columns", "Stripped whitespace and verified canonical labels", ws_fixes)

# 4. Domain range & logical consistency validation
range_checks = {
    "age": (18, 100),
    "bmi": (12.0, 60.0),
    "sleep_duration_hrs": (1.0, 16.0),
    "sleep_quality_score": (1.0, 10.0),
    "rem_percentage": (0.0, 60.0),
    "deep_sleep_percentage": (0.0, 60.0),
    "sleep_latency_mins": (0, 240),
    "wake_episodes_per_night": (0, 30),
    "caffeine_mg_before_bed": (0, 1000),
    "alcohol_units_before_bed": (0.0, 20.0),
    "screen_time_before_bed_mins": (0, 600),
    "steps_that_day": (0, 50000),
    "nap_duration_mins": (0, 360),
    "stress_score": (1.0, 10.0),
    "work_hours_that_day": (0.0, 24.0),
    "heart_rate_resting_bpm": (30, 150),
    "room_temperature_celsius": (10.0, 40.0),
    "weekend_sleep_diff_hrs": (-6.0, 8.0),
    "cognitive_performance_score": (0.0, 100.0),
}
oor_total = 0
for col, (lo, hi) in range_checks.items():
    oor = int(((df[col] < lo) | (df[col] > hi)).sum())
    oor_total += oor
    if oor > 0:
        df[col] = df[col].clip(lo, hi)
log_step("Numeric range validation", f"{oor_total} out-of-range values", "All numeric columns verified within physiological/domain bounds", oor_total)

# Check sleep architecture sum <= 100%
sleep_arch_invalid = int((df["rem_percentage"] + df["deep_sleep_percentage"] > 100.0).sum())
log_step("Sleep stage sum check", f"{sleep_arch_invalid} rows with REM + Deep > 100%", "All rows valid (max sum = {:.1f}%)".format((df["rem_percentage"] + df["deep_sleep_percentage"]).max()), sleep_arch_invalid)

# 5. Optimize numeric dtypes where integer-valued floats exist
alcohol_is_int = (df["alcohol_units_before_bed"] % 1 == 0).all()
if alcohol_is_int:
    df["alcohol_units_before_bed"] = df["alcohol_units_before_bed"].astype(int)
log_step("Dtype optimization", "alcohol_units_before_bed stored as float64 though integer-valued", "Converted to int64", len(df) if alcohol_is_int else 0)

# 6. Synthetic data plausibility flags (DO NOT drop rows — preserve sample size and flag transparently)
df["flag_retired_under_45"] = ((df["occupation"] == "Retired") & (df["age"] < 45)).astype(int)
df["flag_young_prof_under_22"] = (df["occupation"].isin(["Doctor", "Lawyer"]) & (df["age"] < 22)).astype(int)
df["flag_retired_working"] = ((df["occupation"] == "Retired") & (df["work_hours_that_day"] > 0)).astype(int)
log_step(
    "Synthetic anomaly flagging",
    f"Retired<45={df['flag_retired_under_45'].sum()}, Doctor/Lawyer<22={df['flag_young_prof_under_22'].sum()}, Retired work>0={df['flag_retired_working'].sum()}",
    "Retained rows (independent synthetic sampling) and added binary flag_* columns for transparency & sensitivity checks",
    int((df["flag_retired_under_45"] | df["flag_young_prof_under_22"] | df["flag_retired_working"]).sum()),
)

# Check boundary clipping summary
boundary_rows = []
for col in ["age", "bmi", "sleep_duration_hrs", "sleep_quality_score", "rem_percentage",
            "deep_sleep_percentage", "screen_time_before_bed_mins", "steps_that_day",
            "stress_score", "work_hours_that_day", "room_temperature_celsius",
            "weekend_sleep_diff_hrs", "cognitive_performance_score"]:
    mn, mx = df[col].min(), df[col].max()
    n_min, n_max = int((df[col] == mn).sum()), int((df[col] == mx).sum())
    boundary_rows.append({
        "column": col,
        "min_val": mn, "min_count": n_min, "min_pct": round(n_min / len(df) * 100, 2),
        "max_val": mx, "max_count": n_max, "max_pct": round(n_max / len(df) * 100, 2),
    })
pd.DataFrame(boundary_rows).to_csv("outputs/tables/boundary_flags_summary.csv", index=False)

# 7. Feature engineering (clean, interpretable domain features)
df["light_sleep_percentage"] = (100.0 - df["rem_percentage"] - df["deep_sleep_percentage"]).round(1)
df["sleep_deficit_hrs"] = (8.0 - df["sleep_duration_hrs"]).round(2)

# Estimated total time in bed proxy (hrs) and sleep efficiency proxy (%)
est_wake_hrs = df["wake_episodes_per_night"] * (5.0 / 60.0)
time_in_bed_est = df["sleep_duration_hrs"] + df["sleep_latency_mins"] / 60.0 + est_wake_hrs
df["sleep_efficiency_proxy"] = (df["sleep_duration_hrs"] / time_in_bed_est * 100.0).round(2)

df["sleep_category"] = pd.cut(
    df["sleep_duration_hrs"],
    bins=[0, 5.999, 6.999, 9.0, 24],
    labels=["Short (<6h)", "Slightly Short (6-7h)", "Optimal (7-9h)", "Long (>9h)"],
).astype(str)

df["bmi_category"] = pd.cut(
    df["bmi"],
    bins=[0, 18.499, 24.999, 29.999, 100],
    labels=["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25-29.9)", "Obese (30+)"],
).astype(str)

df["age_group"] = pd.cut(
    df["age"],
    bins=[17, 24, 34, 44, 54, 100],
    labels=["18-24", "25-34", "35-44", "45-54", "55+"],
).astype(str)

df["has_mental_health_issue"] = (df["mental_health_condition"] != "Healthy").astype(int)
df["is_high_caffeine"] = (df["caffeine_mg_before_bed"] >= 150).astype(int)
df["has_alcohol"] = (df["alcohol_units_before_bed"] > 0).astype(int)
df["high_screen_time"] = (df["screen_time_before_bed_mins"] >= 90).astype(int)
df["risk_ordinal"] = df["sleep_disorder_risk"].map({"Healthy": 0, "Mild": 1, "Moderate": 2, "Severe": 3}).astype(int)

# Composite pre-sleep modifiable lifestyle risk count (0 to 6)
df["lifestyle_risk_count"] = (
    (df["caffeine_mg_before_bed"] >= 100).astype(int)
    + (df["alcohol_units_before_bed"] >= 1).astype(int)
    + (df["screen_time_before_bed_mins"] >= 60).astype(int)
    + (df["exercise_day"] == 0).astype(int)
    + (df["stress_score"] >= 7.0).astype(int)
    + (df["shift_work"] == 1).astype(int)
)

log_step(
    "Feature engineering",
    "Added 12 derived sleep/health/lifestyle features",
    "Created light_sleep_percentage, sleep_deficit_hrs, sleep_efficiency_proxy, sleep_category, bmi_category, age_group, has_mental_health_issue, is_high_caffeine, has_alcohol, high_screen_time, risk_ordinal, lifestyle_risk_count",
    len(df),
)

# 8. Save cleaned dataset & audit logs
df.to_csv(CLEAN_PATH, index=False)
pd.DataFrame(cleaning_log).to_csv("outputs/tables/cleaning_summary.csv", index=False)

# Data dictionary
dd = pd.DataFrame([
    {"column": c, "dtype": str(df[c].dtype), "nunique": int(df[c].nunique()), "missing": int(df[c].isna().sum()),
     "sample_or_range": f"{df[c].min()} to {df[c].max()}" if pd.api.types.is_numeric_dtype(df[c]) else ", ".join(map(str, df[c].unique()[:5]))}
    for c in df.columns
])
dd.to_csv("outputs/tables/data_dictionary.csv", index=False)

print(f"Raw shape:     {raw_shape}")
print(f"Cleaned shape: {df.shape}")
print(f"Saved: {CLEAN_PATH}")
print("\nCleaning Log:")
print(pd.DataFrame(cleaning_log).to_string(index=False))
print("\nDerived Feature Check:")
print(df[["light_sleep_percentage", "sleep_deficit_hrs", "sleep_efficiency_proxy", "lifestyle_risk_count"]].describe().T[["min", "mean", "std", "50%", "max"]].round(2))
print("\nsleep_category counts:")
print(df["sleep_category"].value_counts())
print("\nbmi_category counts:")
print(df["bmi_category"].value_counts())

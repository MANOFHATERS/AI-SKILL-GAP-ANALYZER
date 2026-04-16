"""
Quick audit script: cross-verify datasets against feature engineering and SMOTE need.
"""
import pandas as pd
import numpy as np
import sys
import os

# ISSUE-3 FIX: derive absolute paths from the script's own location so the
# audit script works correctly when run from ANY directory, not just the
# project root.  The old pd.read_csv("data/...") used CWD-relative paths and
# crashed with FileNotFoundError when invoked from a different folder.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR   = os.path.join(_SCRIPT_DIR, "data")

print("=" * 70)
print("  DATASET CROSS-VERIFICATION AUDIT")
print("=" * 70)

# -----------------------------------------------------------------------
# 1. RESUME DATASET
# -----------------------------------------------------------------------
print("\n[1] RESUME DATASET")
r = pd.read_csv(os.path.join(_DATA_DIR, "resume_dataset.csv"))
print(f"  Shape         : {r.shape}")
print(f"  Columns       : {list(r.columns)}")
print(f"  Unique cats   : {r['Category'].nunique()}")
print(f"  Category dist (top 10):")
for cat, cnt in r['Category'].value_counts().head(10).items():
    print(f"    {cat:<30} {cnt}")

# Resume has NO binary label natively — it's created from Category in data_loader
# Check what text looks like
sample_text = str(r['Resume_str'].iloc[0])[:200]
print(f"\n  Resume_str sample (first 200 chars):")
print(f"    {sample_text}")

# -----------------------------------------------------------------------
# 2. SO SURVEY DATASET
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("\n[2] STACK OVERFLOW SURVEY")
s = pd.read_csv(os.path.join(_DATA_DIR, "stack_overflow_survey.csv"))
print(f"  Shape         : {s.shape}")

# ISSUE-2 FIX: updated to match SO 2024 survey column names.
# The SO 2024 survey uses 'YearsCode' (not 'YearsCodePro') and does not
# have a 'WorkExp' column.  data_loader.py correctly uses 'YearsCode' on
# line 356; the old audit was checking stale SO 2023 column names and
# incorrectly reported them as MISSING.
key_cols = ['YearsCode', 'EdLevel', 'ConvertedCompYearly',
            'LanguageHaveWorkedWith', 'DatabaseHaveWorkedWith',
            'WebframeHaveWorkedWith', 'MiscTechHaveWorkedWith',
            'DevType', 'Employment', 'CodingActivities']
print(f"\n  Key columns used by data_loader (SO 2024 survey):")
for col in key_cols:
    if col in s.columns:
        non_null = s[col].notna().sum()
        pct = non_null / len(s) * 100
        print(f"    {col:<35} -> {non_null:>6} non-null ({pct:.1f}%)")
    else:
        print(f"    {col:<35} -> MISSING from dataset!")

# ISSUE-2 FIX: replaced 'YearsCodePro' with 'YearsCode' (SO 2024 column name).
print(f"\n  YearsCode sample values (top 5):")
if 'YearsCode' in s.columns:
    for v, c in s['YearsCode'].value_counts().head(5).items():
        print(f"    '{v}' -> {c}")
else:
    print("    YearsCode column not found in dataset!")

print(f"\n  EdLevel sample values (top 5):")
for v, c in s['EdLevel'].value_counts().head(5).items():
    print(f"    '{v}' -> {c}")

print(f"\n  ConvertedCompYearly:")
print(f"    non-null: {s['ConvertedCompYearly'].notna().sum()}")
med = s['ConvertedCompYearly'].dropna().median()
print(f"    median  : ${med:,.0f}")
print(f"    min     : ${s['ConvertedCompYearly'].dropna().min():,.0f}")
print(f"    max     : ${s['ConvertedCompYearly'].dropna().max():,.0f}")

print(f"\n  LanguageHaveWorkedWith sample:")
for v in s['LanguageHaveWorkedWith'].dropna().head(3).tolist():
    print(f"    '{v[:80]}'")

# -----------------------------------------------------------------------
# 3. SIMULATE WHAT data_loader PRODUCES — check is_job_ready balance
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("\n[3] SIMULATED CLASS BALANCE AFTER data_loader preprocessing")

sys.path.insert(0, '.')
from data_loader import DataLoader
from config import RESUME_DATASET_PATH, STACKOVERFLOW_DATASET_PATH
import os

# ISSUE #3/#4 FIX: DataLoader has no __init__ (all methods are @staticmethod).
# Correct calls use the class directly with proper arguments.

print("\n  Loading resume dataset...")
if os.path.isfile(RESUME_DATASET_PATH):
    raw_resume = DataLoader.load_resume_dataset(RESUME_DATASET_PATH)
    df_resume = DataLoader.preprocess_resume_dataset(raw_resume)
    print(f"  Resume loaded : {df_resume.shape}")
    if 'is_job_ready' in df_resume.columns:
        vc = df_resume['is_job_ready'].value_counts()
        print(f"  is_job_ready  : 0={vc.get(0,0)}, 1={vc.get(1,0)}")
        ratio = vc.get(0,0) / max(vc.get(1,0), 1)
        print(f"  Imbalance ratio (majority/minority): {ratio:.2f}x")
else:
    print(f"  SKIP: resume_dataset.csv not found at {RESUME_DATASET_PATH}")
    df_resume = pd.DataFrame()

print("\n  Loading SO survey...")
if os.path.isfile(STACKOVERFLOW_DATASET_PATH):
    # preprocess_stackoverflow_dataset takes a raw DataFrame, not sample_size
    raw_so = DataLoader.load_stackoverflow_dataset(STACKOVERFLOW_DATASET_PATH)
    df_so = DataLoader.preprocess_stackoverflow_dataset(raw_so)
    print(f"  SO loaded     : {df_so.shape}")
    if 'is_job_ready' in df_so.columns:
        vc = df_so['is_job_ready'].value_counts()
        print(f"  is_job_ready  : 0={vc.get(0,0)}, 1={vc.get(1,0)}")
        ratio = vc.get(0,0) / max(vc.get(1,0), 1)
        print(f"  Imbalance ratio (majority/minority): {ratio:.2f}x")
else:
    print(f"  SKIP: stack_overflow_survey.csv not found at {STACKOVERFLOW_DATASET_PATH}")
    df_so = pd.DataFrame()

# Merge
print("\n  Merging datasets...")
df_all = pd.concat([df_resume, df_so], ignore_index=True)
vc = df_all['is_job_ready'].value_counts()
print(f"  MERGED shape  : {df_all.shape}")
print(f"  is_job_ready  : 0={vc.get(0,0)}, 1={vc.get(1,0)}")
ratio = vc.get(0,0) / max(vc.get(1,0), 1)
print(f"  Imbalance ratio: {ratio:.2f}x")
if ratio < 1.5:
    print("  VERDICT: NEARLY BALANCED -> SMOTE is UNNECESSARY (may hurt)")
elif ratio < 3:
    print("  VERDICT: MILD IMBALANCE -> SMOTE is OPTIONAL")
else:
    print("  VERDICT: SIGNIFICANT IMBALANCE -> SMOTE RECOMMENDED")

# -----------------------------------------------------------------------
# 4. FEATURE ENGINEERING COLUMN CROSS-CHECK
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("\n[4] FEATURE ENGINEERING CROSS-CHECK")

# Columns actually produced by data_loader for resume
print("\n  RESUME unified schema columns:")
print(f"  {sorted(df_resume.columns.tolist())}")

print("\n  SO unified schema columns:")
print(f"  {sorted(df_so.columns.tolist())}")

# Check which ALL_SKILLS are actually present as columns
from config import ALL_SKILLS
skills_in_resume = [s for s in ALL_SKILLS if s in df_resume.columns]
skills_missing_resume = [s for s in ALL_SKILLS if s not in df_resume.columns]
skills_in_so = [s for s in ALL_SKILLS if s in df_so.columns]
skills_missing_so = [s for s in ALL_SKILLS if s not in df_so.columns]

print(f"\n  ALL_SKILLS has {len(ALL_SKILLS)} skills")
print(f"  Skills found as columns in Resume data   : {len(skills_in_resume)}")
print(f"  Skills MISSING from Resume as columns    : {len(skills_missing_resume)}")
if skills_missing_resume:
    print(f"    -> {skills_missing_resume}")
print(f"  Skills found as columns in SO data       : {len(skills_in_so)}")
print(f"  Skills MISSING from SO as columns        : {len(skills_missing_so)}")
if skills_missing_so:
    print(f"    -> {skills_missing_so[:10]}...")

# Check non-skill columns needed by feature_engineering
needed_non_skill = ['experience_years', 'project_count', 'education',
                    'resume_text', 'readiness_score', 'is_job_ready', 'salary', 'source']
print(f"\n  Non-skill columns needed by FeatureEngineer:")
for col in needed_non_skill:
    in_r = col in df_resume.columns
    in_s = col in df_so.columns
    print(f"    {col:<20} Resume={'YES' if in_r else 'NO '} | SO={'YES' if in_s else 'NO '}")

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)

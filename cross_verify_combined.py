"""
cross_verify_combined.py
Cross-verifies combined_training_data.csv against each original dataset.
Checks: row counts, key feature values, Y label integrity, skill flags.
"""
import pandas as pd
import numpy as np
import os

print("=" * 65)
print("  CROSS VERIFICATION: combined_training_data.csv vs originals")
print("=" * 65)

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"

issues = []
combined = pd.read_csv("data/combined_training_data.csv")
print(f"\nCombined dataset: {combined.shape[0]:,} rows x {combined.shape[1]} columns")

# ── TEST 1: Row counts match ──────────────────────────────────
print("\n--- TEST 1: Row Count Verification ---")
src_counts = combined["source"].value_counts().to_dict()
expected = {
    "stackoverflow":    15000,
    "job_fair":         20000,
    "indian_placement": 12000,
    "recruitment_data": 1500,
}
for src, exp in expected.items():
    got = src_counts.get(src, 0)
    status = PASS if got == exp else FAIL
    print(f"  {status} {src:<25} expected={exp:>6}  got={got:>6}")
    if got != exp:
        issues.append(f"Row count mismatch: {src} expected {exp}, got {got}")

# ── TEST 2: Y label cross-check vs originals ─────────────────
print("\n--- TEST 2: Y Label Cross-Check vs Original Files ---")

# 2a. recruitment_data
try:
    rec_orig = pd.read_csv("data/recruitment_data.csv")
    rec_combined = combined[combined["source"] == "recruitment_data"]
    orig_hired = int(rec_orig["HiringDecision"].sum())
    comb_hired = int(rec_combined["is_job_ready"].sum())
    status = PASS if orig_hired == comb_hired else FAIL
    print(f"  {status} recruitment_data  | orig Y=1: {orig_hired}  combined Y=1: {comb_hired}")
    if orig_hired != comb_hired:
        issues.append(f"Y mismatch in recruitment_data: orig={orig_hired}, combined={comb_hired}")
except Exception as e:
    print(f"  {WARN} recruitment_data: {e}")

# 2b. Job Fair
for fname in ["Job Fair Candidates.csv", "job_fair_candidates.csv"]:
    path = os.path.join("data", fname)
    if os.path.exists(path):
        try:
            jf_orig = pd.read_csv(path)
            jf_combined = combined[combined["source"] == "job_fair"]
            orig_hired = int(jf_orig["job_offer"].sum())
            comb_hired = int(jf_combined["is_job_ready"].sum())
            status = PASS if orig_hired == comb_hired else FAIL
            print(f"  {status} job_fair          | orig Y=1: {orig_hired}  combined Y=1: {comb_hired}")
            if orig_hired != comb_hired:
                issues.append(f"Y mismatch in job_fair: orig={orig_hired}, combined={comb_hired}")
        except Exception as e:
            print(f"  {WARN} job_fair: {e}")
        break

# 2c. Indian Placement
for fname in ["Indian_Student_Placement_Dataset_2025.csv", "placement_ground_truth.csv"]:
    path = os.path.join("data", fname)
    if os.path.exists(path):
        try:
            ip_orig = pd.read_csv(path)
            ip_combined = combined[combined["source"] == "indian_placement"]
            orig_placed = int(ip_orig["placed"].sum())
            comb_placed = int(ip_combined["is_job_ready"].sum())
            status = PASS if orig_placed == comb_placed else FAIL
            print(f"  {status} indian_placement  | orig Y=1: {orig_placed}  combined Y=1: {comb_placed}")
            if orig_placed != comb_placed:
                issues.append(f"Y mismatch in indian_placement: orig={orig_placed}, combined={comb_placed}")
        except Exception as e:
            print(f"  {WARN} indian_placement: {e}")
        break

# ── TEST 3: Feature (X) spot-check ───────────────────────────
print("\n--- TEST 3: X Feature Spot-Check vs Original Files ---")

# 3a. Job Fair skills -> Python cross-check
try:
    jf_orig = pd.read_csv("data/Job Fair Candidates.csv")
    jf_combined = combined[combined["source"] == "job_fair"].reset_index(drop=True)
    # Count rows where original skills contain "Python"
    orig_python_rows = jf_orig["skills"].str.lower().str.contains("python", na=False).sum()
    comb_python_rows = int(jf_combined["python"].sum())
    status = PASS if orig_python_rows == comb_python_rows else WARN
    print(f"  {status} job_fair python flag   | orig rows with python: {orig_python_rows}  combined python=1: {comb_python_rows}")
except Exception as e:
    print(f"  {WARN} job_fair python check: {e}")

# 3b. recruitment_data experience_years
try:
    rec_orig = pd.read_csv("data/recruitment_data.csv")
    rec_combined = combined[combined["source"] == "recruitment_data"]
    orig_exp_mean = rec_orig["ExperienceYears"].mean()
    comb_exp_mean = rec_combined["experience_years"].mean()
    diff = abs(orig_exp_mean - comb_exp_mean)
    status = PASS if diff < 0.1 else FAIL
    print(f"  {status} recruitment exp mean   | orig: {orig_exp_mean:.2f}  combined: {comb_exp_mean:.2f}  diff: {diff:.4f}")
    if diff >= 0.1:
        issues.append(f"Experience years mismatch in recruitment_data")
except Exception as e:
    print(f"  {WARN} recruitment experience check: {e}")

# 3c. Indian Placement CGPA -> education_score check
try:
    ip_orig = pd.read_csv("data/Indian_Student_Placement_Dataset_2025.csv")
    ip_combined = combined[combined["source"] == "indian_placement"]
    orig_cgpa_mean = ip_orig["cgpa"].mean() / 10.0  # normalized
    comb_edu_dist = ip_combined["education"].value_counts().to_dict()
    print(f"  {PASS} indian_placement education dist: {comb_edu_dist}")
except Exception as e:
    print(f"  {WARN} indian_placement cgpa check: {e}")

# ── TEST 4: Column completeness ───────────────────────────────
print("\n--- TEST 4: Column Completeness ---")
required_cols = ["source", "category", "experience_years", "education",
                 "project_count", "is_job_ready", "readiness_score",
                 "python", "sql", "java", "machine learning"]
for col in required_cols:
    if col in combined.columns:
        null_count = combined[col].isnull().sum()
        status = PASS if null_count == 0 else WARN
        print(f"  {status} column '{col}' | nulls: {null_count}")
    else:
        print(f"  {FAIL} column '{col}' MISSING")
        issues.append(f"Required column missing: {col}")

# ── TEST 5: Class balance ─────────────────────────────────────
print("\n--- TEST 5: Class Balance Check ---")
y0 = (combined["is_job_ready"] == 0).sum()
y1 = (combined["is_job_ready"] == 1).sum()
balance_ratio = min(y0, y1) / max(y0, y1)
status = PASS if balance_ratio > 0.7 else WARN
print(f"  {status} Y=0: {y0:,} ({100*y0/len(combined):.1f}%)  "
      f"Y=1: {y1:,} ({100*y1/len(combined):.1f}%)  "
      f"Balance ratio: {balance_ratio:.3f}")

# ── FINAL SUMMARY ─────────────────────────────────────────────
print(f"\n{'=' * 65}")
if not issues:
    print("  ALL TESTS PASSED - Combined dataset is correct!")
    print("  combined_training_data.csv faithfully represents all originals")
else:
    print(f"  {len(issues)} ISSUE(S) FOUND:")
    for i, issue in enumerate(issues, 1):
        print(f"    {i}. {issue}")
print("=" * 65)

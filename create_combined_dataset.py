"""
create_combined_dataset.py
Merges all 4 training datasets into one single CSV file.
Output: data/combined_training_data.csv  (48,500 rows)
"""
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader
from hiring_data_loader import load_hiring_ground_truth
from config import STACKOVERFLOW_DATASET_PATH, ALL_SKILLS

print("=" * 60)
print("  Creating combined_training_data.csv")
print("=" * 60)

frames = []

# ── 1. Stack Overflow Survey ──────────────────────────────────
print("\n[1/4] Loading Stack Overflow Survey...")
try:
    raw_so = DataLoader.load_stackoverflow_dataset(STACKOVERFLOW_DATASET_PATH)
    so_df  = DataLoader.preprocess_stackoverflow_dataset(raw_so)
    frames.append(so_df)
    print(f"      OK  {len(so_df)} rows | Y = O*NET formula")
except Exception as e:
    print(f"      [X] Skipped: {e}")

# ── 2. Hiring Ground Truth (all 3 datasets) ───────────────────
print("\n[2-4/4] Loading Hiring Ground Truth datasets...")
try:
    hiring_raw = load_hiring_ground_truth()
    if hiring_raw is not None:
        hiring_df = DataLoader._preprocess_hiring_ground_truth(hiring_raw)
        frames.append(hiring_df)
        src = hiring_raw["source"].value_counts().to_dict()
        print(f"      OK  {len(hiring_df)} rows | Y = Real HR decisions")
        print(f"         Sources: {src}")
except Exception as e:
    print(f"      [X] Skipped: {e}")

# ── Combine ───────────────────────────────────────────────────
combined = pd.concat(frames, ignore_index=True, sort=False)

# Ensure all skill columns exist
for skill in ALL_SKILLS:
    if skill not in combined.columns:
        combined[skill] = 0

# Fill NaN
combined["resume_text"]     = combined["resume_text"].fillna("")
combined["experience_years"]= combined["experience_years"].fillna(0.0)
combined["project_count"]   = combined["project_count"].fillna(0).astype(int)
combined["education"]       = combined["education"].fillna("Unknown")
combined["is_job_ready"]    = combined["is_job_ready"].fillna(0).astype(int)
combined["readiness_score"] = combined["readiness_score"].fillna(0.0)
for skill in ALL_SKILLS:
    combined[skill] = combined[skill].fillna(0).astype(int)

# Shuffle
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

# ── Save ──────────────────────────────────────────────────────
out_path = os.path.join("data", "combined_training_data.csv")
combined.to_csv(out_path, index=False)

# ── Summary ───────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"  COMBINED DATASET SAVED")
print(f"{'=' * 60}")
print(f"  File    : {out_path}")
print(f"  Rows    : {len(combined):,}")
print(f"  Columns : {len(combined.columns)}")
print(f"\n  Source breakdown:")
for src, cnt in combined["source"].value_counts().items():
    y_pct = combined[combined["source"]==src]["is_job_ready"].mean() * 100
    print(f"    {src:<25} {cnt:>6} rows  |  Y=1: {y_pct:.1f}%")

print(f"\n  Overall Y=1 (job ready): {combined['is_job_ready'].sum():,} "
      f"({100*combined['is_job_ready'].mean():.1f}%)")
print(f"  Overall Y=0 (not ready): {(combined['is_job_ready']==0).sum():,} "
      f"({100*(1-combined['is_job_ready'].mean()):.1f}%)")
print(f"\n  Columns sample: {list(combined.columns[:10])}")
print(f"\n  >> Single combined dataset ready for training!")

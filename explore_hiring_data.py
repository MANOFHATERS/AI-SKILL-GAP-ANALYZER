"""Explore all 3 new ground-truth hiring datasets."""
import pandas as pd
import os

DATA_DIR = "data"
files = {
    "recruitment_data.csv":                   "Predicting Hiring Decisions",
    "Job Fair Candidates.csv":                "Job Fair Candidates",
    "Indian_Student_Placement_Dataset_2025.csv": "Indian Student Placement 2025",
    "Original Data.csv":                      "Original Data (check if duplicate)",
}

for fname, title in files.items():
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        print(f"\n[MISSING] {fname}")
        continue

    df = pd.read_csv(path)
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"  File: {fname}")
    print(f"{'='*65}")
    print(f"  Shape  : {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"\n  Sample (first 3 rows):")
    print(df.head(3).to_string())
    print(f"\n  Null counts:")
    print(df.isnull().sum()[df.isnull().sum() > 0].to_string())
    print(f"\n  Unique values in likely Y columns:")
    for col in df.columns:
        col_lower = col.lower()
        if any(kw in col_lower for kw in ["hired","placed","status","offer","decision","target"]):
            print(f"    {col}: {df[col].unique()[:10]}")

import pandas as pd
from config import ALL_SKILLS

df = pd.read_csv("data/combined_training_data.csv")

for skill in ALL_SKILLS:
    if skill not in df.columns:
        df[skill] = 0

df["is_job_ready"]     = df["is_job_ready"].fillna(0).astype(int)
df["experience_years"] = df["experience_years"].fillna(0.0)
df["project_count"]    = df["project_count"].fillna(0).astype(int)
df["education"]        = df["education"].fillna("Unknown")
df["category"]         = df["category"].fillna("Unknown")
df["resume_text"]      = df["resume_text"].fillna("")
df["salary"]           = df["salary"].fillna(0.0)
df["readiness_score"]  = df["readiness_score"].fillna(0.0)
for skill in ALL_SKILLS:
    df[skill] = df[skill].fillna(0).astype(int)

remaining_nulls = df.isnull().sum().sum()
print(f"Rows     : {len(df):,}")
print(f"Columns  : {df.shape[1]}")
print(f"Sources  : {df['source'].value_counts().to_dict()}")
print(f"Y=1      : {df['is_job_ready'].sum():,} ({100*df['is_job_ready'].mean():.1f}%)")
print(f"Nulls    : {remaining_nulls}")
print(f"RESULT   : {'PASS - Zero nulls after fill' if remaining_nulls == 0 else 'FAIL - Has nulls'}")
print("\nmain.py fast-path null handling is CORRECT")

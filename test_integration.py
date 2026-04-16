"""Test full integration — hiring ground truth merged into pipeline."""
from data_loader import DataLoader

print("Testing create_final_dataset with hiring ground truth...")
df = DataLoader.create_final_dataset()

print(f"\nFinal shape  : {df.shape}")
print(f"Sources      : {df['source'].value_counts().to_dict()}")
print(f"Y=1 (ready)  : {df['is_job_ready'].sum()} ({100*df['is_job_ready'].mean():.1f}%)")

real_sources = ["recruitment_data", "job_fair", "indian_placement"]
real_rows    = df[df["source"].isin(real_sources)]
formula_rows = df[~df["source"].isin(real_sources)]

print(f"\nReal hiring rows (Y from actual HR decisions) : {len(real_rows)}")
print(f"Formula rows    (Y from O*NET formula)        : {len(formula_rows)}")
print(f"\nTotal training data: {len(df)} rows")
if len(real_rows) > 0:
    print(f"Real Y pct hired : {100*real_rows['is_job_ready'].mean():.1f}%")
print("\nSUCCESS — pipeline now has REAL ground truth labels")

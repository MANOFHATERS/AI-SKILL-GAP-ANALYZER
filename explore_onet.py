"""Explore O*NET files structure to understand columns and data."""
import pandas as pd

print("=" * 70)
print("EXPLORING O*NET FILES")
print("=" * 70)

# 1. Occupation Data
print("\n[1] onet_occupations.xlsx")
occ = pd.read_excel("data/onet_occupations.xlsx")
print(f"  Shape: {occ.shape}")
print(f"  Columns: {list(occ.columns)}")
print(occ.head(5).to_string())

print("\n[2] onet_skills.xlsx (first 10 rows)")
skills = pd.read_excel("data/onet_skills.xlsx")
print(f"  Shape: {skills.shape}")
print(f"  Columns: {list(skills.columns)}")
print(skills.head(10).to_string())

print("\n[3] onet_job_zones.xlsx")
zones = pd.read_excel("data/onet_job_zones.xlsx")
print(f"  Shape: {zones.shape}")
print(f"  Columns: {list(zones.columns)}")
print(zones.head(10).to_string())

print("\n[4] onet_education.xlsx (first 10 rows)")
edu = pd.read_excel("data/onet_education.xlsx")
print(f"  Shape: {edu.shape}")
print(f"  Columns: {list(edu.columns)}")
print(edu.head(10).to_string())

# Check what Data Scientist, Software Developer etc look like in occupations
print("\n\n[SEARCH] Our target roles in O*NET occupations:")
target_keywords = ["data scientist", "software developer", "web developer",
                   "machine learning", "data analyst", "software engineer"]
for kw in target_keywords:
    mask = occ["Title"].str.lower().str.contains(kw, na=False)
    matches = occ[mask][["O*NET-SOC Code", "Title"]].head(5)
    if len(matches):
        print(f"\n  '{kw}':")
        print(matches.to_string(index=False))

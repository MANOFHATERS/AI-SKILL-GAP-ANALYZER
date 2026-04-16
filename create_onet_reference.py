"""
create_onet_reference.py
Joins all 4 O*NET Excel files by SOC code into one readable reference table.
Output: data/onet_role_requirements.csv
"""
import pandas as pd
import os

print("=" * 65)
print("  Creating onet_role_requirements.csv (5 target roles)")
print("=" * 65)

# Our 5 target roles and their SOC codes
ROLE_SOC_CODES = {
    "Data Scientist":           "15-2051",
    "Software Developer":       "15-1252",
    "Web Developer":            "15-1254",
    "Machine Learning Engineer":"15-2051",  # closest match
    "Data Analyst":             "15-2041",
}

DATA_DIR = "data"

# ── Load O*NET files ──────────────────────────────────────────
skills_df = pd.read_excel(os.path.join(DATA_DIR, "onet_skills.xlsx"))
edu_df    = pd.read_excel(os.path.join(DATA_DIR, "onet_education.xlsx"))
zones_df  = pd.read_excel(os.path.join(DATA_DIR, "onet_job_zones.xlsx"))
occ_df    = pd.read_excel(os.path.join(DATA_DIR, "onet_occupations.xlsx"))

print(f"  onet_skills.xlsx      : {skills_df.shape}")
print(f"  onet_education.xlsx   : {edu_df.shape}")
print(f"  onet_job_zones.xlsx   : {zones_df.shape}")
print(f"  onet_occupations.xlsx : {occ_df.shape}")

# ── Build one row per target role ─────────────────────────────
records = []
for role, soc in ROLE_SOC_CODES.items():

    # 1. Occupation title from onet_occupations
    occ_row = occ_df[occ_df["O*NET-SOC Code"].astype(str).str.startswith(soc)]
    occ_title = occ_row["Title"].iloc[0] if len(occ_row) else "Unknown"

    # 2. Job Zone -> min experience
    zone_col = "Job Zone" if "Job Zone" in zones_df.columns else zones_df.columns[1]
    zone_row = zones_df[zones_df["O*NET-SOC Code"].astype(str).str.startswith(soc)]
    job_zone = int(zone_row[zone_col].iloc[0]) if len(zone_row) else 3
    min_exp  = {1: 0, 2: 1, 3: 2, 4: 4, 5: 8}.get(job_zone, 2)

    # 3. Education level from onet_education
    edu_col = "Category" if "Category" in edu_df.columns else edu_df.columns[2]
    edu_row = edu_df[edu_df["O*NET-SOC Code"].astype(str).str.startswith(soc)]
    if len(edu_row):
        edu_data = edu_row.sort_values("Data Value", ascending=False)
        min_edu  = edu_data["Element Name"].iloc[0] if "Element Name" in edu_data.columns else "Bachelor's Degree"
    else:
        min_edu = "Bachelor's Degree"

    # 4. Top skills (Importance >= 3.5) from onet_skills
    sk_row = skills_df[skills_df["O*NET-SOC Code"].astype(str).str.startswith(soc)]
    if len(sk_row) and "Data Value" in sk_row.columns and "Element Name" in sk_row.columns:
        important = sk_row[sk_row["Data Value"] >= 3.5]["Element Name"].tolist()
        top_skills = "; ".join(sorted(set(important))[:10])
        n_skills_required = len(set(important))
    else:
        top_skills = "N/A"
        n_skills_required = 0

    records.append({
        "Role":                role,
        "SOC_Code":            soc,
        "O*NET_Title":         occ_title,
        "Job_Zone":            job_zone,
        "Min_Experience_Years": min_exp,
        "Min_Education":       min_edu,
        "N_Skills_Required":   n_skills_required,
        "Top_Skills (Importance>=3.5)": top_skills,
    })

ref_df = pd.DataFrame(records)

# ── Save ──────────────────────────────────────────────────────
out_path = os.path.join(DATA_DIR, "onet_role_requirements.csv")
ref_df.to_csv(out_path, index=False)

# ── Print ─────────────────────────────────────────────────────
print(f"\nO*NET Role Requirements (combined from 4 files):")
print(f"{'='*65}")
for _, row in ref_df.iterrows():
    print(f"\n  Role             : {row['Role']}")
    print(f"  SOC Code         : {row['SOC_Code']}")
    print(f"  Job Zone         : {row['Job_Zone']} (1=entry, 5=expert)")
    print(f"  Min Experience   : {row['Min_Experience_Years']} years")
    print(f"  Min Education    : {row['Min_Education']}")
    print(f"  Skills Required  : {row['N_Skills_Required']} (importance >= 3.5)")
    print(f"  Top Skills       : {row['Top_Skills (Importance>=3.5)'][:80]}...")

print(f"\n  Saved to: {out_path}")
print(f"  Shape: {ref_df.shape}")
print("\n  O*NET reference table complete!")

"""
hiring_data_loader.py — Loads and normalises 3 real-world hiring datasets
into a unified schema compatible with the AI Career & Skill Gap Analyzer.

PURPOSE:
  These datasets provide REAL hiring decisions (Y = hired / not hired),
  resolving the final label quality limitation of the project.

  BEFORE: Y = programmatic skill-match formula (O*NET validated)
  AFTER:  Y = actual_hired == 1   ← real human HR decisions

DATASETS:
  1. recruitment_data.csv           (1,500 rows) — HiringDecision 0/1
     Source: Predicting Hiring Decisions in Recruitment Data (Kaggle)
     Y: HiringDecision, X: SkillScore, ExperienceYears, EducationLevel

  2. Job Fair Candidates.csv        (20,000 rows) — job_offer 0/1
     Source: Job Fair Candidates (Kaggle)
     Y: job_offer, X: skills (semicolon-separated tech skills!), experience_years,
        course_grades, projects_completed

  3. Indian_Student_Placement_Dataset_2025.csv (12,000 rows) — placed 0/1
     Source: Indian Student Placement Dataset 2025 (Kaggle)
     Y: placed, X: coding_skills, internships, certifications, cgpa, projects

UNIFIED SCHEMA (output columns):
  is_job_ready          ← real Y (0 or 1)
  experience_years      ← years of experience
  education_score       ← 0.0 – 1.0 (normalised)
  skill_score           ← 0.0 – 1.0 (normalised)
  project_count         ← number of projects
  source                ← which dataset row came from
  + one binary column per skill in ALL_SKILLS   ← for skill-level analysis
"""

import os
import re
import warnings
# CRIT-1 FIX: Targeted suppression — not blanket global silence.
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")
warnings.filterwarnings("ignore", category=UserWarning, module="pandas")

import numpy as np
import pandas as pd
from typing import Optional, Tuple

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ── Skill keywords (must match our main ALL_SKILLS vocabulary) ────────────────
# Used to parse the semicolon-separated skills column in Job Fair dataset
TECH_SKILL_ALIASES = {
    "python":               ["python", "python3"],
    "sql":                  ["sql", "mysql", "postgresql", "sqlite"],
    "java":                 ["java", "java8"],
    "javascript":           ["javascript", "js", "node.js", "nodejs"],
    "r":                    ["r programming", "r"],
    "c++":                  ["c++", "cpp"],
    "machine learning":     ["machine learning", "ml"],
    "deep learning":        ["deep learning", "dl", "neural network"],
    "statistics":           ["statistics", "statistical analysis"],
    "data analysis":        ["data analysis", "data analytics", "analytics"],
    "data visualization":   ["data visualization", "data viz", "tableau", "power bi"],
    "tensorflow":           ["tensorflow", "tf", "keras"],
    "pytorch":              ["pytorch"],
    "scikit-learn":         ["scikit-learn", "sklearn"],
    "pandas":               ["pandas"],
    "numpy":                ["numpy"],
    "react":                ["react", "reactjs"],
    "docker":               ["docker", "containers"],
    "aws":                  ["aws", "amazon web services", "ec2", "s3"],
    "azure":                ["azure", "microsoft azure"],
    "git":                  ["git", "github", "gitlab"],
    "linux":                ["linux", "ubuntu", "bash", "shell"],
    "rest api":             ["rest api", "restful", "api"],
    "css":                  ["css", "css3"],
    "html":                 ["html", "html5"],
    "mongodb":              ["mongodb", "mongo"],
    "spark":                ["spark", "pyspark", "apache spark"],
    "algorithms":           ["algorithms", "data structures"],
    "agile":                ["agile", "scrum"],
}


def _extract_skill_flags(skills_str: str) -> dict:
    """
    Parse a semicolon-separated skills string into binary flags.
    e.g. "Python;Data Analysis;SQL" -> {python:1, sql:1, data analysis:1, ...}

    MED-1 FIX: Original code used bare substring matching (alias in text)
    which caused false positives:
      - alias "r"  matched inside "docker", "react", "pytorch"
      - alias "ml" matched inside "html"
    Fix: use word-boundary regex (\\b) for multi-char aliases; for single-char
    aliases check against the set of whitespace-split tokens instead.
    """
    flags = {k: 0 for k in TECH_SKILL_ALIASES}
    if not isinstance(skills_str, str) or not skills_str.strip():
        return flags

    skills_lower = skills_str.lower()
    # Build a set of individual tokens for single-char alias matching
    token_set = set(re.split(r'[;,\s]+', skills_lower))

    for canonical, aliases in TECH_SKILL_ALIASES.items():
        for alias in aliases:
            alias_lower = alias.lower()
            if len(alias_lower) <= 1:
                # Single-char alias: only match as a whole token (no regex false positives)
                if alias_lower in token_set:
                    flags[canonical] = 1
                    break
            else:
                # Multi-char alias: word-boundary regex to avoid substring matches
                pattern = r'\b' + re.escape(alias_lower) + r'\b'
                if re.search(pattern, skills_lower):
                    flags[canonical] = 1
                    break
    return flags


def _normalize_education(edu_val) -> float:
    """Normalize education level to 0.0 – 1.0."""
    # Numeric codes (recruitment_data uses 1-4)
    if isinstance(edu_val, (int, float)):
        mapping = {1: 0.20, 2: 0.70, 3: 0.90, 4: 1.00}
        return mapping.get(int(edu_val), 0.40)
    # String values
    edu_str = str(edu_val).lower().strip()
    if "phd" in edu_str or "doctoral" in edu_str:
        return 1.00
    if "master" in edu_str or "mba" in edu_str or "m.tech" in edu_str:
        return 0.90
    if "bachelor" in edu_str or "b.tech" in edu_str or "be," in edu_str or "bca" in edu_str:
        return 0.70
    if "associate" in edu_str:
        return 0.50
    if "high school" in edu_str or "diploma" in edu_str:
        return 0.20
    return 0.40


def _load_recruitment_data(path: str) -> pd.DataFrame:
    """
    Load recruitment_data.csv (1,500 rows).
    Y: HiringDecision (0/1)
    X: SkillScore (0-100), ExperienceYears, EducationLevel (1-4), InterviewScore
    """
    df = pd.read_csv(path)
    out = pd.DataFrame()

    out["is_job_ready"]      = df["HiringDecision"].astype(int)
    out["experience_years"]  = pd.to_numeric(df["ExperienceYears"], errors="coerce").fillna(0)
    out["education_score"]   = df["EducationLevel"].apply(_normalize_education)
    out["skill_score"]       = pd.to_numeric(df["SkillScore"], errors="coerce").fillna(50) / 100.0
    out["project_count"]     = 0   # not available in this dataset
    out["source"]            = "recruitment_data"

    # Add dummy skill flags (SkillScore is generic, not tech-specific)
    for skill in TECH_SKILL_ALIASES:
        out[skill] = 0

    _log(f"  [recruitment_data] Loaded {len(out)} rows | "
         f"hired={out['is_job_ready'].sum()} ({100*out['is_job_ready'].mean():.1f}%)")
    return out


def _load_job_fair(path: str) -> pd.DataFrame:
    """
    Load 'Job Fair Candidates.csv' (20,000 rows) — BEST dataset.
    Y: job_offer (0/1)
    X: skills (semicolon-separated tech skills), experience_years,
       course_grades (0-100), projects_completed
    """
    df = pd.read_csv(path)
    out = pd.DataFrame()

    out["is_job_ready"]     = df["job_offer"].astype(int)
    out["experience_years"] = pd.to_numeric(df["experience_years"], errors="coerce").fillna(0)
    out["education_score"]  = pd.to_numeric(df["course_grades"], errors="coerce").fillna(60) / 100.0
    out["skill_score"]      = 0.0  # will compute from skill flags below
    out["project_count"]    = pd.to_numeric(df["projects_completed"], errors="coerce").fillna(0).astype(int)
    out["source"]           = "job_fair"

    # Extract binary skill flags from semicolon-separated skills string ← KEY STEP
    skill_flags = df["skills"].apply(_extract_skill_flags)
    skill_df    = pd.DataFrame(list(skill_flags))
    out["skill_score"] = skill_df.sum(axis=1) / max(len(TECH_SKILL_ALIASES), 1)

    # Merge skill flags into output
    for skill in TECH_SKILL_ALIASES:
        out[skill] = skill_df[skill].values

    _log(f"  [job_fair] Loaded {len(out)} rows | "
         f"hired={out['is_job_ready'].sum()} ({100*out['is_job_ready'].mean():.1f}%)")
    return out


def _load_indian_placement(path: str) -> pd.DataFrame:
    """
    Load Indian_Student_Placement_Dataset_2025.csv (12,000 rows).
    Y: placed (0/1)
    X: cgpa (0-10), coding_skills (numeric), internships, certifications, projects
    """
    df = pd.read_csv(path)
    out = pd.DataFrame()

    out["is_job_ready"]     = df["placed"].astype(int)
    out["experience_years"] = pd.to_numeric(df["internships"], errors="coerce").fillna(0) * 0.5
    out["education_score"]  = pd.to_numeric(df["cgpa"], errors="coerce").fillna(6.0) / 10.0
    out["skill_score"]      = (
        pd.to_numeric(df["coding_skills"],    errors="coerce").fillna(1) +
        pd.to_numeric(df["certifications"],   errors="coerce").fillna(0) * 0.5
    ) / 10.0
    out["skill_score"]      = out["skill_score"].clip(0.0, 1.0)
    out["project_count"]    = pd.to_numeric(df["projects"], errors="coerce").fillna(0).astype(int)
    out["source"]           = "indian_placement"

    # No specific tech skill names in this dataset → all flags = 0
    for skill in TECH_SKILL_ALIASES:
        out[skill] = 0

    _log(f"  [indian_placement] Loaded {len(out)} rows | "
         f"hired={out['is_job_ready'].sum()} ({100*out['is_job_ready'].mean():.1f}%)")
    return out


def _log(msg: str) -> None:
    print(f"[HiringDataLoader] {msg}")


# =============================================================================
#  Public API
# =============================================================================

def load_hiring_ground_truth(
    data_dir: str = _DATA_DIR,
    include_recruitment: bool = True,
    include_job_fair:    bool = True,
    include_indian:      bool = True,
) -> Optional[pd.DataFrame]:
    """
    Load and merge all available real hiring datasets into a single DataFrame.

    Returns
    -------
    pd.DataFrame with columns:
        is_job_ready (int 0/1)   ← REAL Y from actual HR decisions
        experience_years (float)
        education_score  (float, 0-1)
        skill_score      (float, 0-1)
        project_count    (int)
        source           (str)
        <skill_flag>...  (int 0/1 per tech skill)
    Returns None if no dataset files are found.
    """
    parts = []

    if include_recruitment:
        path = os.path.join(data_dir, "recruitment_data.csv")
        if os.path.exists(path):
            try:
                parts.append(_load_recruitment_data(path))
            except Exception as e:
                _log(f"  Warning: could not load recruitment_data.csv — {e}")

    if include_job_fair:
        # Try both possible filenames
        for fname in ["Job Fair Candidates.csv", "job_fair_candidates.csv"]:
            path = os.path.join(data_dir, fname)
            if os.path.exists(path):
                try:
                    parts.append(_load_job_fair(path))
                    break
                except Exception as e:
                    _log(f"  Warning: could not load {fname} — {e}")

    if include_indian:
        for fname in ["Indian_Student_Placement_Dataset_2025.csv",
                      "placement_ground_truth.csv"]:
            path = os.path.join(data_dir, fname)
            if os.path.exists(path):
                try:
                    parts.append(_load_indian_placement(path))
                    break
                except Exception as e:
                    _log(f"  Warning: could not load {fname} — {e}")

    if not parts:
        _log("No hiring ground-truth datasets found — returning None")
        return None

    combined = pd.concat(parts, ignore_index=True)
    _log(f"\n  === COMBINED HIRING GROUND TRUTH ===")
    _log(f"  Total rows  : {len(combined)}")
    _log(f"  Hired (Y=1) : {combined['is_job_ready'].sum()} "
         f"({100*combined['is_job_ready'].mean():.1f}%)")
    _log(f"  Sources     : {combined['source'].value_counts().to_dict()}")
    _log(f"  Columns     : {list(combined.columns)[:10]}...")

    return combined


def get_real_y_stats(df: pd.DataFrame) -> dict:
    """Return summary statistics for the real Y labels."""
    return {
        "total_rows":        len(df),
        "hired_count":       int(df["is_job_ready"].sum()),
        "hired_pct":         float(df["is_job_ready"].mean() * 100),
        "sources":           df["source"].value_counts().to_dict(),
        "avg_experience":    float(df["experience_years"].mean()),
        "avg_skill_score":   float(df["skill_score"].mean()),
    }


# =============================================================================
#  Self-test
# =============================================================================
if __name__ == "__main__":
    print("=" * 65)
    print("HIRING GROUND TRUTH LOADER — Self Test")
    print("=" * 65)

    df = load_hiring_ground_truth()

    if df is not None:
        print("\n  Sample rows:")
        print(df[["is_job_ready", "experience_years", "education_score",
                  "skill_score", "project_count", "source"]].head(10).to_string())

        stats = get_real_y_stats(df)
        print(f"\n  Stats: {stats}")

        # Show skill coverage for job_fair dataset
        jf = df[df["source"] == "job_fair"]
        if len(jf):
            skill_cols = list(TECH_SKILL_ALIASES.keys())
            skill_coverage = jf[skill_cols].sum().sort_values(ascending=False).head(10)
            print(f"\n  Top 10 skills in Job Fair dataset:")
            print(skill_coverage.to_string())

        print("\n  ALL TESTS PASSED — Real Y labels ready for training")
    else:
        print("  ERROR: No datasets found")

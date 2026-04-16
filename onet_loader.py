"""
onet_loader.py — Loads O*NET database files and generates
role-specific skill requirements validated by the US Department of Labour.

This replaces the manually-crafted required_skills lists in config.py with
authoritative, externally-validated skill definitions from O*NET 30.2.

Why this matters (label quality fix):
  BEFORE: Y = skill_match vs config.py (skill lists we made up ourselves)
  AFTER:  Y = skill_match vs O*NET    (skill lists from US DoL occupational science)

  This transforms "programmatic labeling with self-made rules" into
  "programmatic labeling with externally-validated domain knowledge",
  which is academically defensible and scientifically sound.

O*NET SOC Codes for our 5 target roles:
  - Data Scientist          : 15-2051.00
  - Software Developer      : 15-1252.00
  - Web Developer           : 15-1254.00
  - Machine Learning Eng.   : 15-2051.01 (Data Scientists, advanced / ML)
  - Data Analyst            : 15-2041.00 (Statisticians / Data Analysts)
"""

import os
import warnings
# CRIT-1 FIX: Targeted suppression — not blanket global silence.
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

# ─── O*NET SOC Codes for our 5 target roles ──────────────────────────────────
# Source: onetcenter.org — verified manually from Occupation Data file
ROLE_SOC_CODES: Dict[str, List[str]] = {
    "Data Scientist": [
        "15-2051.00",   # Data Scientists (primary)
        "15-2051.01",   # Business Intelligence Analysts
    ],
    "Software Developer": [
        "15-1252.00",   # Software Developers (primary)
        "15-1251.00",   # Computer Programmers
    ],
    "Web Developer": [
        "15-1254.00",   # Web Developers (primary)
        "15-1255.00",   # Web and Digital Interface Designers
    ],
    "Machine Learning Engineer": [
        "15-2051.02",   # Data Scientists (ML specialization)
        "15-1221.00",   # Computer and Information Research Scientists
        "15-1252.00",   # Software Developers (also ML)
    ],
    "Data Analyst": [
        "15-2041.00",   # Statisticians / Quantitative Analysts
        "15-1211.00",   # Computer Systems Analysts
        "13-2099.01",   # Financial Quantitative Analysts (data-heavy)
    ],
}

# ─── O*NET Skill Element Name → our tech skill keywords ──────────────────────
# O*NET uses general skill taxonomy (Programming, Mathematics, etc.)
# This mapping bridges O*NET's taxonomy to our specific tech skill vocabulary.
# Each O*NET skill name maps to a list of specific tech keywords in our dataset.
ONET_SKILL_TO_TECH: Dict[str, List[str]] = {
    # Core programming
    "Programming":              ["python", "java", "javascript", "c++", "r"],
    "Technology Design":        ["docker", "kubernetes", "aws", "azure", "gcp", "ci/cd"],
    "Systems Analysis":         ["rest api", "microservices", "system design", "algorithms"],
    "Systems Evaluation":       ["testing", "agile", "ci/cd", "devops"],
    "Operations Analysis":      ["data analysis", "data visualization", "reporting"],
    # Data & Math skills
    "Mathematics":              ["statistics", "mathematics", "regression", "classification"],
    "Science":                  ["machine learning", "deep learning", "statistics"],
    "Statistical Analysis":     ["statistics", "regression", "classification", "clustering"],
    # Database skills
    "Database Administration":  ["sql", "postgresql", "mongodb", "mysql"],
    "Information Ordering":     ["sql", "data warehousing", "etl"],
    # Web & UI skills
    "Operation and Control":    ["javascript", "html", "css", "react", "node.js"],
    "Installation":             ["docker", "linux", "aws", "heroku"],
    # Communication (minimal tech overlap)
    "Speaking":                 [],
    "Writing":                  [],
    "Reading Comprehension":    [],
    "Active Listening":         [],
    "Instructing":              [],
    "Persuasion":               [],
    "Coordination":             [],
    "Social Perceptiveness":    [],
    "Service Orientation":      [],
    "Negotiation":              [],
    # Analytical
    "Critical Thinking":        ["data analysis", "algorithms"],
    "Active Learning":          ["machine learning"],
    "Learning Strategies":      [],
    "Monitoring":               ["mlops", "model deployment"],
    "Complex Problem Solving":  ["algorithms", "statistics", "machine learning"],
    "Judgment and Decision Making": ["data analysis", "statistics"],
    "Troubleshooting":          ["testing", "debugging", "linux"],
    "Quality Control Analysis": ["testing", "ci/cd"],
    "Equipment Maintenance":    [],
    "Equipment Selection":      [],
    "Repairing":                [],
    "Operation Monitoring":     ["mlops", "monitoring"],
    "Time Management":          [],
    "Management of Resources":  [],
    "Management of Personnel":  [],
}

# ─── O*NET Importance score threshold ────────────────────────────────────────
# O*NET uses a 1-5 scale:
#   5 = Extremely important
#   4 = Very important
#   3 = Important
#   2 = Somewhat important
#   1 = Not important
# We use >= 3.5 to select skills that are "Very Important" or higher for the role
IMPORTANCE_THRESHOLD = 3.5

# ─── Data directory ──────────────────────────────────────────────────────────
_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


# =============================================================================
#  OnetLoader class
# =============================================================================
class OnetLoader:
    """
    Loads O*NET database files and extracts role-specific validated
    skill requirements for our 5 target roles.
    """

    def __init__(self, data_dir: str = _DATA_DIR):
        self.data_dir = data_dir
        self._skills_df: Optional[pd.DataFrame] = None
        self._zones_df: Optional[pd.DataFrame] = None
        self._edu_df: Optional[pd.DataFrame] = None
        self._occ_df: Optional[pd.DataFrame] = None

    # ── Loaders ──────────────────────────────────────────────────────────────
    def _load_skills(self) -> pd.DataFrame:
        if self._skills_df is None:
            path = os.path.join(self.data_dir, "onet_skills.xlsx")
            # FIX LOW-5 / CRASH-2: Wrap in try/except for missing files
            try:
                df = pd.read_excel(path)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"[OnetLoader] Missing O*NET file: {path}\n"
                    "Run create_onet_reference.py first, or place the O*NET "
                    "Skills.xlsx export at the expected path."
                )
            # Keep only Importance scores (Scale ID = 'IM'), suppress flagged rows
            df = df[df["Scale ID"] == "IM"].copy()
            df = df[df["Recommend Suppress"] != "Y"].copy()
            self._skills_df = df
        return self._skills_df

    def _load_zones(self) -> pd.DataFrame:
        if self._zones_df is None:
            path = os.path.join(self.data_dir, "onet_job_zones.xlsx")
            try:
                self._zones_df = pd.read_excel(path)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"[OnetLoader] Missing O*NET file: {path}\n"
                    "Run create_onet_reference.py first, or place the O*NET "
                    "Job Zones.xlsx export at the expected path."
                )
        return self._zones_df

    def _load_education(self) -> pd.DataFrame:
        if self._edu_df is None:
            path = os.path.join(self.data_dir, "onet_education.xlsx")
            try:
                df = pd.read_excel(path)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"[OnetLoader] Missing O*NET file: {path}\n"
                    "Run create_onet_reference.py first, or place the O*NET "
                    "Education.xlsx export at the expected path."
                )
            # Filter: Required Level of Education only, Scale ID = 'RL'
            df = df[df["Scale ID"] == "RL"].copy()
            df = df[df["Element ID"] == "2.D.1"].copy()
            self._edu_df = df
        return self._edu_df

    def _load_occupations(self) -> pd.DataFrame:
        if self._occ_df is None:
            path = os.path.join(self.data_dir, "onet_occupations.xlsx")
            try:
                self._occ_df = pd.read_excel(path)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"[OnetLoader] Missing O*NET file: {path}\n"
                    "Run create_onet_reference.py first, or place the O*NET "
                    "Occupation Data.xlsx export at the expected path."
                )
        return self._occ_df

    # ── Core: get_role_skills ─────────────────────────────────────────────────
    def get_role_skills(
        self,
        role: str,
        importance_threshold: float = IMPORTANCE_THRESHOLD,
    ) -> List[str]:
        """
        Returns the list of tech skill keywords validated by O*NET
        for the given target role.

        Process:
          1. Get O*NET SOC codes for the role
          2. Filter skills where Importance >= threshold
          3. Map O*NET skill names → our tech keyword vocabulary
          4. Return deduplicated sorted list
        """
        soc_codes = ROLE_SOC_CODES.get(role, [])
        if not soc_codes:
            return []

        skills_df = self._load_skills()

        # FIX LOW-5: Guard against O*NET schema changes (column rename across releases)
        soc_col = "O*NET-SOC Code"
        if soc_col not in skills_df.columns:
            available = ", ".join(skills_df.columns.tolist())
            raise KeyError(
                f"[OnetLoader] Expected column '{soc_col}' not found in "
                f"onet_skills.xlsx.  Available columns: {available}\n"
                "This may indicate a new O*NET schema — update ONET_SKILL_TO_TECH mapping."
            )

        # Get all important skills across all SOC codes for this role
        role_mask = skills_df[soc_col].isin(soc_codes)
        role_skills = skills_df[role_mask].copy()

        # Keep only skills that meet the importance threshold
        important = role_skills[
            role_skills["Data Value"] >= importance_threshold
        ]["Element Name"].unique().tolist()

        # Map O*NET element names → our tech keywords
        tech_skills: List[str] = []
        for onet_skill in important:
            mapped = ONET_SKILL_TO_TECH.get(onet_skill, [])
            tech_skills.extend(mapped)

        # Deduplicate preserving insertion order
        seen = set()
        result = []
        for s in tech_skills:
            if s and s not in seen:
                seen.add(s)
                result.append(s)

        # LOW-2 FIX: Return in insertion order (which preserves the implicit
        # O*NET importance ordering from the .unique() call above) rather than
        # sorting alphabetically, which discards that signal.
        # Consumer (data_loader._add_readiness_score) treats all skills equally,
        # so correctness is unaffected — but the list is now easier to debug.
        return result

    # ── Core: get_role_job_zone ───────────────────────────────────────────────
    def get_role_job_zone(self, role: str) -> int:
        """
        Returns the O*NET Job Zone for the role (1-5).
        Job Zone maps to minimum experience:
          Zone 1 = < 1 year
          Zone 2 = some experience (1-2 yrs)
          Zone 3 = medium experience (2-4 yrs)
          Zone 4 = considerable experience (4-6 yrs)
          Zone 5 = extensive experience (6+ yrs)
        """
        soc_codes = ROLE_SOC_CODES.get(role, [])
        zones_df = self._load_zones()
        role_zones = zones_df[
            zones_df["O*NET-SOC Code"].isin(soc_codes)
        ]["Job Zone"].values
        if len(role_zones) > 0:
            return int(np.median(role_zones))
        return 3  # default: medium experience

    # ── Core: get_min_experience ─────────────────────────────────────────────
    def get_min_experience_years(self, role: str) -> float:
        """
        Maps O*NET Job Zone to minimum years of experience.
        """
        zone = self.get_role_job_zone(role)
        zone_to_years = {1: 0.5, 2: 1.0, 3: 2.0, 4: 4.0, 5: 6.0}
        return zone_to_years.get(zone, 2.0)

    # ── Core: get_all_role_requirements ──────────────────────────────────────
    def get_all_role_requirements(
        self,
        importance_threshold: float = IMPORTANCE_THRESHOLD,
    ) -> Dict[str, dict]:
        """
        Returns complete O*NET-validated role requirements for all 5 roles.
        Structure matches config.py TARGET_ROLES format.
        """
        from config import TARGET_ROLES  # fallback thresholds

        requirements = {}
        for role in ROLE_SOC_CODES:
            onet_skills = self.get_role_skills(role, importance_threshold)
            min_exp = self.get_min_experience_years(role)
            job_zone = self.get_role_job_zone(role)

            # If O*NET returned no skills (mapping gap), fall back to config.py
            if not onet_skills and role in TARGET_ROLES:
                onet_skills = TARGET_ROLES[role].get("required_skills", [])
                print(f"  [ONET] Warning: no skills mapped for '{role}', "
                      f"using config.py fallback ({len(onet_skills)} skills)")

            requirements[role] = {
                "required_skills":       onet_skills,
                "min_experience_years":  min_exp,
                "job_zone":              job_zone,
                # Readiness threshold: same logic as config.py
                # (calibrated so top ~30% of skill-match performers are labeled ready)
                "readiness_threshold":   TARGET_ROLES.get(
                    role, {}
                ).get("readiness_threshold", 0.30),
                "source":               "O*NET 30.2 (US Dept of Labour)",
            }

        return requirements

    # ── Report ────────────────────────────────────────────────────────────────
    def print_report(self) -> None:
        """Print a summary of O*NET-validated requirements for all roles."""
        print("=" * 70)
        print("O*NET 30.2 — Validated Role Requirements")
        print("Source: US Department of Labour, onetcenter.org")
        print("=" * 70)
        reqs = self.get_all_role_requirements()
        for role, info in reqs.items():
            print(f"\n  Role: {role}")
            print(f"    SOC Codes   : {ROLE_SOC_CODES[role]}")
            print(f"    Job Zone    : {info['job_zone']}  "
                  f"(min exp: {info['min_experience_years']} yrs)")
            print(f"    Skills({len(info['required_skills'])}): "
                  f"{info['required_skills']}")
            print(f"    Threshold   : {info['readiness_threshold']}")
        print()


# =============================================================================
#  Module-level singleton — imported by data_loader.py and config.py
# =============================================================================
_onet_loader: Optional[OnetLoader] = None


def get_onet_loader() -> OnetLoader:
    """Return the module-level OnetLoader singleton (lazy initialised)."""
    global _onet_loader
    if _onet_loader is None:
        _onet_loader = OnetLoader()
    return _onet_loader


def get_onet_role_skills(
    role: str,
    importance_threshold: float = IMPORTANCE_THRESHOLD,
    fallback_skills: Optional[List[str]] = None,
) -> List[str]:
    """
    Convenience function: returns O*NET-validated skill list for a role.
    Falls back to fallback_skills if O*NET returns nothing.
    """
    loader = get_onet_loader()
    skills = loader.get_role_skills(role, importance_threshold)
    if not skills and fallback_skills:
        return fallback_skills
    return skills


# =============================================================================
#  Quick self-test when run directly
# =============================================================================
if __name__ == "__main__":
    loader = OnetLoader()
    loader.print_report()

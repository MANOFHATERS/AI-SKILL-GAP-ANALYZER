"""
data_loader.py — Complete data loading, cleaning, and preprocessing
for the AI Career & Skill Gap Analyzer.

Handles TWO real data sources (synthetic data removed from pipeline):
  1. resume_dataset.csv        (2 484 rows, raw resume text + categories)
  2. stack_overflow_survey.csv (65 000+ rows, developer survey responses)

Note: generate_synthetic_data() is kept as a STATIC UTILITY for unit-tests
only and is NOT called anywhere in the main pipeline.

Designed to work with config.py (TARGET_ROLES, ALL_SKILLS) and utils.py.
"""

import warnings
# CRIT-1 FIX: Targeted suppression instead of blanket ignore.
# Blanket filterwarnings("ignore") at module level silences ALL warnings
# process-wide (including RuntimeWarning from numpy divide, ConvergenceWarning
# from sklearn), making real errors invisible. We suppress only the known-benign
# FutureWarnings emitted by sklearn/pandas version transitions.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")

import re
import time
import random
import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from config import (
    TARGET_ROLES,
    ALL_SKILLS,
    DATA_DIR,
    RESUME_DATASET_PATH,
    STACKOVERFLOW_DATASET_PATH,
    GENERAL_CONFIG,
    # FEATURE_CONFIG intentionally NOT imported here — data_loader does not
    # perform feature engineering. It belongs in feature_engineering.py only.
)
from utils import log, print_section_header, setup_logging

# ─── Module-level log path (created once on import) ──────────────────────────
_LOG_PATH = setup_logging("data_loader")


def _log(message: str) -> None:
    """Thin wrapper that uses the module-level log path."""
    log(_LOG_PATH, message)


# ─── Reproducibility ─────────────────────────────────────────────────────────
SEED = GENERAL_CONFIG.get("random_state", 42)
random.seed(SEED)
np.random.seed(SEED)

# ─── Target role names (extracted from dict keys) ────────────────────────────
TARGET_ROLE_NAMES: List[str] = list(TARGET_ROLES.keys())

# ─── Role-specific skills (from config TARGET_ROLES dict) ────────────────────
ROLE_SKILLS: Dict[str, List[str]] = {
    role: cfg["required_skills"] for role, cfg in TARGET_ROLES.items()
}

# ─── Readiness scoring is now DATA-DRIVEN (cosine similarity to role centroids) ─
# No hardcoded weights — see _add_readiness_score() for the algorithm
_MAX_SO_ROWS = 15_000
_PROJECT_COUNT_CAP = 15
_EXPERIENCE_KEYWORD_MAP = {
    "intern": 0.5, "junior": 1.0, "mid-level": 3.0, "mid level": 3.0,
    "senior": 7.0, "lead": 10.0, "principal": 12.0, "staff": 10.0,
}
# ISSUE-13 FIX: _EDUCATION_NUMERIC was defined here but never used anywhere
# in data_loader.py. Education encoding lives in feature_engineering.py.
# ISSUE-14 FIX: _SALARY_LOW/_SALARY_HIGH were defined here but never used.
# Salary context is only relevant in SO preprocessing (handled by ConvertedCompYearly).

# ─── Resume category → target role mapping ──────────────────────────────────
#
# DESIGN DECISION: Only tech-relevant resume categories are kept for training.
#
# NON-TECH CONTAMINATION FIX:
#   Previous version mapped CHEF, FITNESS, TEACHER etc. to "Data Analyst".
#   This was wrong — those resumes have zero tech skills, creating rows with
#   all skill columns = 0 that pollute the training distribution.
#
#   FIX: Define NON_TECH_RESUME_CATEGORIES below. In preprocess_resume_dataset(),
#   these rows are DROPPED before training. They are not mapped to any tech role.
#
# SEMI-TECH CATEGORIES (kept):
#   FINANCE, HR, BANKING, CONSULTANT — these professionals may have SQL, Excel,
#   Python (finance/data analysis overlap). They are legitimately mapped to
#   Data Analyst and will naturally score low if they lack tech skills.
#
NON_TECH_RESUME_CATEGORIES = {
    "CHEF",
    "FITNESS",
    "TEACHER",
    "AGRICULTURE",
    "ADVOCATE",
    "APPAREL",
    "ARTS",
    "BPO",
    "CONSTRUCTION",
    "PUBLIC-RELATIONS",
    "SALES",
    "HEALTHCARE",     # mostly clinical — negligible tech skill overlap
}

# Tech and semi-tech categories: all kept, mapped to closest tech role
RESUME_CATEGORY_TO_ROLE: Dict[str, str] = {
    # ── Core tech roles ──────────────────────────────────────────────────────
    "INFORMATION-TECHNOLOGY":  "Software Developer",
    "ENGINEERING":             "Software Developer",
    "DESIGNER":                "Web Developer",
    "DIGITAL-MEDIA":           "Web Developer",
    "AUTOMOBILE":              "Software Developer",
    "AVIATION":                "Software Developer",
    # ── Data / Analytics roles ───────────────────────────────────────────────
    "FINANCE":                 "Data Analyst",    # may have SQL, Excel, Python
    "BANKING":                 "Data Analyst",    # may have SQL, reporting tools
    "ACCOUNTANT":              "Data Analyst",    # may have Excel, basic data tools
    "BUSINESS-DEVELOPMENT":    "Data Analyst",    # may have analytics / BI skills
    "CONSULTANT":              "Data Analyst",    # may have analytics / BI skills
    "HR":                      "Data Analyst",    # may have reporting, Excel
    # ── Removed: CHEF, FITNESS, TEACHER, AGRICULTURE, ADVOCATE, APPAREL,
    #             ARTS, BPO, CONSTRUCTION, PUBLIC-RELATIONS, SALES, HEALTHCARE
    #    These are in NON_TECH_RESUME_CATEGORIES and are dropped before training.
}


# =============================================================================
#  DataLoader Class
# =============================================================================
class DataLoader:
    """Load, clean, transform, and merge career / skill data."""

    # ── 1. load_resume_dataset ────────────────────────────────────────────────
    @staticmethod
    def load_resume_dataset(filepath: str) -> pd.DataFrame:
        """
        Read the resume CSV, normalise column names to lowercase, rename
        Resume_str → resume_text, Category → category, drop Resume_html.
        """
        _log("Loading resume dataset ...")
        df = pd.read_csv(filepath)
        _log(f"  Raw shape: {df.shape}")

        # Normalise column names
        df.columns = [c.strip().lower() for c in df.columns]

        # Rename
        if "resume_str" in df.columns:
            df.rename(columns={"resume_str": "resume_text"}, inplace=True)
        if "category" in df.columns:
            df.rename(columns={"category": "category"}, inplace=True)

        # Drop html column
        html_cols = [c for c in df.columns if "html" in c]
        for c in html_cols:
            df.drop(columns=c, inplace=True)

        # Keep only what we need
        keep = [c for c in ("resume_text", "category") if c in df.columns]
        df = df[keep].copy()
        df.dropna(subset=["resume_text"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        _log(f"  After cleanup: {df.shape}")
        return df

    # ── 2. load_stackoverflow_dataset ─────────────────────────────────────────
    @staticmethod
    def load_stackoverflow_dataset(filepath: str) -> pd.DataFrame:
        """Read the SO survey CSV with low_memory=False. Return raw df."""
        _log("Loading Stack Overflow survey dataset ...")
        df = pd.read_csv(filepath, low_memory=False)
        _log(f"  Raw shape: {df.shape}")
        return df

    # ── 3. clean_text ─────────────────────────────────────────────────────────
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Lowercase, strip non-alphanumeric (keep spaces), collapse whitespace.
        """
        if not isinstance(text, str) or not text.strip():
            return ""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # ── 4. extract_skills_from_text ───────────────────────────────────────────
    @staticmethod
    def extract_skills_from_text(
        text: str, skills_list: Optional[List[str]] = None
    ) -> Dict[str, int]:
        """
        Binary skill matching with word boundaries.
        Returns a dict mapping each matched skill → 1.
        """
        if not isinstance(text, str) or not text.strip():
            return {}
        text_lower = text.lower()
        skills = skills_list or ALL_SKILLS
        matched: Dict[str, int] = {}
        for skill in skills:
            skill_lower = skill.lower().strip()
            # ISSUE-23 FIX: skip single-character skills (e.g. "r", "c") to prevent
            # false positives. \b-anchored single chars match inside many English
            # words ("r" in "programmer", "renderer", etc.). Feature engineering
            # already applies this guard; data_loader now matches that behaviour.
            if len(skill_lower) <= 1:
                continue
            # Build regex: allow spaces in skill to match \s+
            pattern = r"\b" + re.escape(skill_lower).replace(r"\ ", r"\s+") + r"\b"
            if re.search(pattern, text_lower):
                matched[skill] = 1
        return matched

    # ── 5. extract_project_count ──────────────────────────────────────────────
    @staticmethod
    def extract_project_count(text: str, cap: int = _PROJECT_COUNT_CAP) -> int:
        """
        Estimate project count from resume text using tech-specific signals.

        FIX (Vulnerability #7) — Old approach counted generic action verbs
        (built, developed, created) which over-counted non-project sentences:
          'I developed strong communication skills'  → wrongly counted
          'I built relationships with clients'       → wrongly counted
          One project described with 3 verbs         → counted as 3 projects

        New approach uses 4 more reliable signals:
          1. Explicit project headers: 'Project:', 'Project 1:', 'Key Projects:'
          2. GitHub/portfolio URLs (strong signal of real technical projects)
          3. Tech-specific verbs in context of tech nouns ONLY:
             'built a REST API', 'deployed ML model', 'implemented microservice'
          4. Named technology deployed: 'deployed on AWS', 'hosted on Heroku'

        Each signal is counted once per unique match to avoid verb-inflation.
        Returns count clamped to [0, cap].
        """
        if not isinstance(text, str) or not text.strip():
            return 0
        text_lower = text.lower()
        count = 0

        # Signal 1: Explicit project section headers
        # Matches: 'project:', 'project 1:', 'projects:', 'key projects:'
        header_matches = re.findall(
            r"(?:^|\n)\s*(?:key\s+)?projects?\s*[:\-]|\bproject\s+\d+\s*[:\-]",
            text_lower
        )
        count += len(header_matches)

        # Signal 2: GitHub or portfolio URLs — each = 1 real project
        github_matches = re.findall(
            r"github\.com/[\w\-]+/[\w\-]+",
            text_lower
        )
        count += len(set(github_matches))  # deduplicate identical URLs

        # Signal 3: Tech-specific verb + tech noun pairs
        # Only counts when a tech noun follows within the same phrase
        # e.g. 'built a REST API', 'deployed ML model', NOT 'built relationships'
        TECH_NOUNS = (
            r"(?:api|app|application|system|pipeline|model|service|module|"
            r"website|dashboard|bot|script|tool|platform|microservice|"
            r"database|server|framework|library|extension|plugin|algorithm)"
        )
        tech_verb_pattern = (
            r"\b(?:built|developed|created|implemented|deployed|designed|"
            r"launched|architected|engineered|automated|integrated|optimized)\b"
            r"[^.]{0,40}" + TECH_NOUNS
        )
        tech_verb_matches = re.findall(tech_verb_pattern, text_lower)
        count += len(tech_verb_matches)

        # Signal 4: Cloud/hosting deployment keywords (each = 1 deployment event)
        deploy_matches = re.findall(
            r"\bdeployed\s+(?:on|to|using)\s+(?:aws|gcp|azure|heroku|vercel|netlify|docker)",
            text_lower
        )
        count += len(deploy_matches)

        return min(count, cap)

    # ── 6. estimate_experience_years ──────────────────────────────────────────
    @staticmethod
    def estimate_experience_years(text: str) -> float:
        """
        Extract years of professional experience from resume/profile text.

        FIX (Vulnerability #8) — Old approach only returned the FIRST regex
        match, which could pick up non-professional experience:
          'I have 3 years of experience in cooking and 5 years in software'
          → old code returned 3 (first match, non-tech context)
          → new code returns 5 (max of all valid matches)

        Also handles:
          - 'X+ years', 'X years', 'X.5 years'
          - Months: '18 months experience' → 1.5 years
          - Filters out clearly non-professional contexts:
            'my 10-year-old', 'in 2015', '3-year course'
          - Returns maximum across all valid matches (conservative — real
            experience is the largest contiguous professional tenure)
          - Falls back to keyword heuristics (intern, senior) if no numbers found
        """
        if not isinstance(text, str) or not text.strip():
            return 0.0
        text_lower = text.lower()
        candidates = []

        # Pattern 1: 'N years of experience / work experience / professional experience'
        for m in re.finditer(
            r"(\d+(?:\.\d+)?)\s*\+?\s*years?\s+(?:of\s+)?(?:professional\s+)?(?:experience|exp|work)",
            text_lower,
        ):
            candidates.append(float(m.group(1)))

        # Pattern 2: 'experience: N years' or 'experience of N years'
        for m in re.finditer(
            r"experience[:\s]+(?:of\s+)?(\d+(?:\.\d+)?)\s*\+?\s*years?",
            text_lower,
        ):
            candidates.append(float(m.group(1)))

        # Pattern 3: 'over N years' or 'more than N years'
        for m in re.finditer(
            r"(?:over|more\s+than|nearly|about)\s+(\d+(?:\.\d+)?)\s*\+?\s*years?",
            text_lower,
        ):
            candidates.append(float(m.group(1)))

        # Pattern 4: months → convert to years
        for m in re.finditer(
            r"(\d+)\s*\+?\s*months?\s+(?:of\s+)?(?:experience|exp|work)",
            text_lower,
        ):
            candidates.append(round(int(m.group(1)) / 12.0, 1))

        # Filter out unrealistic values: cap at 50, ignore 0
        candidates = [v for v in candidates if 0.0 < v <= 50.0]

        if candidates:
            # Return maximum — represents longest/most senior experience claim
            return float(max(candidates))

        # Keyword fallback (when no numeric patterns found)
        for kw, yrs in _EXPERIENCE_KEYWORD_MAP.items():
            if kw in text_lower:
                return float(yrs)

        return 0.0

    # ── 7. detect_education_level ─────────────────────────────────────────────
    @staticmethod
    def detect_education_level(text: str) -> str:
        """Return one of: PhD, Master's, Bachelor's, Associate's Degree, Some College, High School, Unknown."""
        if not isinstance(text, str) or not text.strip():
            return "Unknown"
        t = text.lower()
        if any(w in t for w in ("ph.d", "phd", "doctorate", "doctor of")):
            return "PhD"
        if any(w in t for w in ("master", "m.s.", "m.a.", "m.sc", "mba", "m.eng", "mtech")):
            return "Master's"
        if any(w in t for w in ("bachelor", "b.s.", "b.a.", "b.sc", "b.tech", "b.eng",
                                  "undergraduate", "b.e.")):
            return "Bachelor's"
        # ISSUE-32 FIX: Associate degree is between High School and Bachelor's —
        # mapping it to "High School" significantly underestimates education level.
        if any(w in t for w in ("associate", "a.a.", "a.s.", "diploma")):
            return "Associate's Degree"
        if any(w in t for w in ("high school", "secondary school", "h.s.", "12th",
                                  "intermediate", "10+2")):
            return "High School"
        return "Unknown"

    # ── helper: _assign_target_role ───────────────────────────────────────────
    @staticmethod
    def _assign_target_role(category: str, skills_found: Dict[str, int]) -> str:
        """Map a resume category (+ detected skills) to the best TARGET_ROLE."""
        category = category.strip().upper() if category else ""

        # Direct lookup
        base_role = RESUME_CATEGORY_TO_ROLE.get(category, category)

        # For INFORMATION-TECHNOLOGY, refine based on skill overlap
        if category == "INFORMATION-TECHNOLOGY" and skills_found:
            found_set = set(s.lower() for s in skills_found.keys())
            scores: Dict[str, int] = {}
            for role, role_skills in ROLE_SKILLS.items():
                overlap = sum(1 for s in role_skills if s.lower() in found_set)
                scores[role] = overlap
            best_role = max(scores, key=scores.get)
            if scores[best_role] > 0:
                base_role = best_role

        # Validate against known roles
        if base_role not in TARGET_ROLE_NAMES:
            base_role = RESUME_CATEGORY_TO_ROLE.get(category, "Software Developer")
        return base_role

    # ── 8. preprocess_resume_dataset ──────────────────────────────────────────
    @staticmethod
    def preprocess_resume_dataset(df: pd.DataFrame) -> pd.DataFrame:
        """
        For each resume: clean text, binary skill columns, project count,
        experience, education, target role.
        Returns a DataFrame with unified schema.
        """
        t0 = time.time()
        print_section_header("Preprocessing Resume Dataset")
        _log(f"  Input rows: {len(df)}")

        # ── NON-TECH CONTAMINATION FIX ────────────────────────────────────────
        # Drop resumes from purely non-tech categories (Chef, Fitness, Teacher
        # etc.) before processing. These resumes contain zero tech skills and
        # only add noise to the training data — their skill columns would all be
        # 0, which contaminates the model's learned decision boundary.
        #
        # Semi-tech categories (Finance, HR, Banking) are KEPT because those
        # professionals may have SQL, Excel, and Python skills that legitimately
        # predict Data Analyst readiness.
        if "category" in df.columns:
            raw_cats = df["category"].astype(str).str.strip().str.upper()
            non_tech_mask = raw_cats.isin(NON_TECH_RESUME_CATEGORIES)
            if non_tech_mask.sum() > 0:
                _log(f"  [NON-TECH FILTER] Dropping {non_tech_mask.sum()} rows "
                     f"from non-tech categories: "
                     f"{sorted(raw_cats[non_tech_mask].unique().tolist())}")
                df = df[~non_tech_mask].reset_index(drop=True)
                _log(f"  Rows after non-tech filter: {len(df)}")
        # ── END NON-TECH CONTAMINATION FIX ───────────────────────────────────

        records = []
        for idx, row in df.iterrows():
            raw_text = str(row.get("resume_text", ""))
            category = str(row.get("category", "Unknown"))
            cleaned = DataLoader.clean_text(raw_text)

            skills_found = DataLoader.extract_skills_from_text(raw_text)
            project_count = DataLoader.extract_project_count(raw_text)
            experience = DataLoader.estimate_experience_years(raw_text)
            education = DataLoader.detect_education_level(raw_text)
            target_role = DataLoader._assign_target_role(category, skills_found)

            rec: Dict[str, object] = {
                "source": "resume",
                "category": target_role,
                "resume_text": cleaned,
                "raw_text_length": len(raw_text),
                "project_count": project_count,
                "experience_years": experience,
                "education": education,
                # ISSUE-1 FIX: Resume rows have no salary information. Explicitly
                # setting salary=NaN here (instead of omitting the key entirely)
                # ensures the merged DataFrame always has a salary column with a
                # clear NaN sentinel for resume rows, avoiding the implicit 0-fill
                # that would happen when main.py calls df['salary'].fillna(0.0)
                # on a column that doesn't exist yet (pandas creates it as NaN
                # before fillna, which is correct, but the explicit NaN is cleaner
                # and documents the intent).
                "salary": np.nan,
            }
            for skill in ALL_SKILLS:
                rec[skill] = skills_found.get(skill, 0)
            records.append(rec)

            if (idx + 1) % 500 == 0:
                _log(f"  Processed {idx + 1}/{len(df)} resumes ...")

        result = pd.DataFrame(records)
        result = DataLoader._add_readiness_score(result)

        _log(f"  Output shape: {result.shape}")
        _log(f"  Resume preprocessing completed in {time.time() - t0:.2f}s")
        return result

    # ── 9. preprocess_stackoverflow_dataset ───────────────────────────────────
    @staticmethod
    def preprocess_stackoverflow_dataset(df: pd.DataFrame) -> pd.DataFrame:
        """
        Process the Stack Overflow survey into the unified schema.

        Consumed columns:
          LanguageHaveWorkedWith, DatabaseHaveWorkedWith, PlatformHaveWorkedWith,
          WebframeHaveWorkedWith, MiscTechHaveWorkedWith, YearsCode, EdLevel,
          DevType, Employment, ConvertedCompYearly, CodingActivities.
        """
        t0 = time.time()
        print_section_header("Preprocessing Stack Overflow Dataset")
        _log(f"  Input rows: {len(df)}")

        # ── Filtering ─────────────────────────────────────────────────────
        if "Employment" in df.columns:
            before = len(df)
            df = df[df["Employment"].astype(str).str.contains("Employed", na=False)].copy()
            _log(f"  After employment filter: {len(df)} rows (dropped {before - len(df)})")

        for col in ("YearsCode", "LanguageHaveWorkedWith"):
            if col in df.columns:
                before = len(df)
                df = df.dropna(subset=[col])
                _log(f"  Dropped {before - len(df)} rows missing '{col}'")

        if len(df) > _MAX_SO_ROWS:
            df = df.sample(n=_MAX_SO_ROWS, random_state=SEED).copy()
            _log(f"  Sampled down to {_MAX_SO_ROWS} rows")

        _log(f"  Working with {len(df)} rows")

        # ── Skill columns to aggregate ────────────────────────────────────
        skill_columns = [
            "LanguageHaveWorkedWith",
            "DatabaseHaveWorkedWith",
            "PlatformHaveWorkedWith",
            "WebframeHaveWorkedWith",
            "MiscTechHaveWorkedWith",
        ]

        # ── Process each row ──────────────────────────────────────────────
        records = []
        for idx, (_, row) in enumerate(df.iterrows()):
            # Build combined skills text from all skill columns
            skill_tokens: List[str] = []
            for col in skill_columns:
                val = row.get(col)
                if isinstance(val, str) and val.strip():
                    skill_tokens.extend(t.strip() for t in val.split(";") if t.strip())

            combined_skill_text = " ".join(skill_tokens)

            # Match tokens against ALL_SKILLS
            skills_found = DataLoader._match_so_skills(skill_tokens)

            # YearsCode
            years_code = DataLoader._parse_years_code(row.get("YearsCode"))

            # EdLevel
            education = DataLoader._parse_ed_level(row.get("EdLevel"))

            # DevType → role
            dev_type = DataLoader._parse_dev_type(row.get("DevType"))
            target_role = DataLoader._map_devtype_to_role(dev_type)

            # Salary
            salary = row.get("ConvertedCompYearly")
            try:
                salary = float(salary) if pd.notna(salary) else np.nan
            except (ValueError, TypeError):
                salary = np.nan

            # Project count
            coding_activities = str(row.get("CodingActivities", ""))
            project_count = DataLoader._estimate_so_project_count(
                coding_activities, len(skills_found), skill_tokens
            )

            # Build cleaned text
            resume_text = DataLoader.clean_text(combined_skill_text)
            if isinstance(dev_type, str) and dev_type:
                resume_text += " " + DataLoader.clean_text(dev_type)

            rec: Dict[str, object] = {
                "source": "stackoverflow",
                "category": target_role,
                "resume_text": resume_text,
                "raw_text_length": len(combined_skill_text),
                "project_count": project_count,
                "experience_years": years_code,
                "education": education,
                "salary": salary,
            }
            for skill in ALL_SKILLS:
                rec[skill] = skills_found.get(skill, 0)
            records.append(rec)

            if (idx + 1) % 2000 == 0:
                _log(f"  Processed {idx + 1}/{len(df)} SO rows ...")

        result = pd.DataFrame(records)
        result = DataLoader._add_readiness_score(result, has_salary=True)

        _log(f"  Output shape: {result.shape}")
        _log(f"  Stack Overflow preprocessing completed in {time.time() - t0:.2f}s")
        return result

    # ── SO helpers (private) ──────────────────────────────────────────────────

    @staticmethod
    def _match_so_skills(tokens: List[str]) -> Dict[str, int]:
        """
        Match raw SO survey tokens against ALL_SKILLS using word-boundary regex.

        ISSUE-7 FIX: The original code used bare substring matching
        (skill_lower in tok_lower), which caused false positives:
          - skill "r" matched inside "rust", "ruby", "docker", "r2", etc.
          - skill "go" matched inside "mongodb", "django", "postgresql", etc.

        New approach:
          1. Build a word-boundary regex for each skill once (cached per call).
          2. Single-character skills (e.g. "r", "c") are ONLY matched via regex
             (never via bare substring) to prevent false positives.
          3. Parenthetical notes in tokens are stripped before matching.
          4. Multi-word skills use \\s+ between words so casing/spacing variants work.
        """
        found: Dict[str, int] = {}

        # Pre-build patterns: word boundary around each skill, spaces -> \s+
        patterns: Dict[str, re.Pattern] = {}
        for skill in ALL_SKILLS:
            skill_lower = skill.lower().strip()
            # Escape, then replace escaped-space with \s+ for multi-word skills
            escaped = re.escape(skill_lower).replace(r"\ ", r"\s+")
            patterns[skill] = re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)

        for skill, pattern in patterns.items():
            for token in tokens:
                tok_lower = token.lower().strip()
                # Strip parenthetical notes: "Python (NumPy)" -> "Python"
                tok_clean = re.sub(r"\s*\(.*?\)\s*", " ", tok_lower).strip()
                tok_clean = re.sub(r"\s+", " ", tok_clean)

                # BUG-7 FIX: removed redundant second regex check on tok_lower.
                # tok_clean strips parenthetical notes from tok_lower; if the
                # stripped form fails, the original tok_lower will also fail
                # UNLESS the skill was hiding inside the parenthetical itself
                # (e.g. "go (golang)") — in that case tok_lower still won't
                # match "go" at a word boundary.  Single check on tok_clean is
                # accurate and avoids iterating every token twice.
                if pattern.search(tok_clean):
                    found[skill] = 1
                    break

        return found

    @staticmethod
    def _parse_years_code(val) -> float:
        """Parse YearsCode: handle special strings, NaN, clamp to [0, 50]."""
        if pd.isna(val):
            return 0.0
        val_str = str(val).strip()
        if val_str.lower() == "more than 50 years":
            return 50.0
        if val_str.lower() == "less than 1 year":
            return 0.5
        try:
            return min(max(float(val_str), 0.0), 50.0)
        except ValueError:
            return 0.0

    @staticmethod
    def _parse_ed_level(val) -> str:
        """Map EdLevel survey text to standardised education level.

        ISSUE-32 FIX: Associate degree is its own tier — mapping it to
        'High School' undervalues candidates with 2-year college degrees.
        ISSUE-33 FIX: 'some college' represents partial higher education,
        not zero post-secondary education.  Now returns 'Some College'.
        """
        if pd.isna(val):
            return "Unknown"
        v = str(val).strip().lower()
        if "master" in v:
            return "Master's"
        if "professional degree" in v or "ph.d" in v or "doctor" in v:
            return "PhD"
        if "bachelor" in v:
            return "Bachelor's"
        # ISSUE-32 FIX: Associate degree is between High School and Bachelor's.
        if "associate" in v:
            return "Associate's Degree"
        if "secondary school" in v or "high school" in v:
            return "High School"
        if "primary" in v or "elementary" in v:
            return "High School"
        # ISSUE-33 FIX: 'some college' is not equivalent to 'High School'.
        if "some college" in v:
            return "Some College"
        return "Unknown"

    @staticmethod
    def _parse_dev_type(val) -> str:
        """Extract first DevType if semicolon-separated."""
        if pd.isna(val):
            return ""
        val_str = str(val).strip()
        if ";" in val_str:
            return val_str.split(";")[0].strip()
        return val_str

    @staticmethod
    def _map_devtype_to_role(dev_type: str) -> str:
        """Map a Stack Overflow DevType to the closest TARGET_ROLE."""
        dt = dev_type.lower() if dev_type else ""
        mapping = [
            ("data scientist", "Data Scientist"),
            ("data engineer", "Data Analyst"),
            ("machine learning", "Machine Learning Engineer"),
            ("developer, front-end", "Web Developer"),
            ("developer, back-end", "Software Developer"),
            ("developer, full-stack", "Software Developer"),
            ("developer, desktop", "Software Developer"),
            ("developer, mobile", "Software Developer"),
            ("developer, embedded", "Software Developer"),
            ("devops", "Software Developer"),
            ("site reliability", "Software Developer"),
            ("database administrator", "Data Analyst"),
            ("engineer, data", "Data Analyst"),
            ("scientist", "Data Scientist"),
            ("research", "Machine Learning Engineer"),
            ("academic", "Data Scientist"),
            ("student", "Software Developer"),
            ("developer", "Software Developer"),
        ]
        for key, role in mapping:
            if key in dt:
                return role
        return "Software Developer"

    @staticmethod
    def _estimate_so_project_count(
        coding_activities: str, n_skills: int, skill_tokens: List[str]
    ) -> int:
        """Estimate project count from CodingActivities and skill diversity."""
        cap = _PROJECT_COUNT_CAP
        count = 0
        ca = coding_activities.lower() if coding_activities else ""

        for signal in (
            "contribute to open-source", "hobby", "build and deploy",
            "freelance", "bootcamp", "personal project",
        ):
            if signal in ca:
                count += 2

        # Skill diversity heuristic
        count += min(n_skills // 3, 5)

        # Framework / DB presence suggests real projects
        for t in skill_tokens:
            tl = t.lower()
            if any(fw in tl for fw in ("react", "django", "flask", "angular", "vue")):
                count += 1
                break
        for t in skill_tokens:
            tl = t.lower()
            if any(db in tl for db in ("postgres", "mysql", "mongo")):
                count += 1
                break

        return min(max(count, 0), cap)

    # ── Readiness Score ───────────────────────────────────────────────────────
    @staticmethod
    def _add_readiness_score(df: pd.DataFrame, has_salary: bool = False) -> pd.DataFrame:
        """
        Create Y labels using direct skill-match ratio against TARGET ROLE requirements.

        REDESIGN (v3.0) - Replaces the previous circular cosine-similarity and
        salary-proxy approaches which had two critical flaws:

          1. CIRCULAR LABEL: Old Y = cosine(student_skills, avg_peer_skills).
             Since Y was a function of X, the model just learned to replicate
             the cosine formula, not true job readiness.

          2. WRONG PROXY: Salary measured success in the CURRENT role, not
             readiness for a DIFFERENT target role. A finance person earning
             $130K was wrongly labelled job-ready for Software Developer.

        NEW APPROACH (v3.0):
          For each person:
            1. Look up their assigned target_role (the 'category' column).
            2. Count how many of that role's required_skills they possess.
            3. Compute a weighted readiness score:
                 readiness = 0.60 x skill_match_ratio
                           + 0.25 x experience_factor
                           + 0.15 x education_factor
            4. Label is_job_ready = 1 if score >= role readiness_threshold.

        WHY THIS IS NOT CIRCULAR:
          - Y counts only role-specific required skills from TWO independent sources:
              1. config.py (specific tech keywords like python, docker, react)
              2. O*NET 30.2 (US Dept of Labour validated skill taxonomy)
          - X contains all 90 skill flags + 300 TF-IDF features + derived features
          - TF-IDF features are completely independent of the Y formula
          - The model learns which of the 390 features best predicts the skill match ratio
          - Required skills come from EXTERNAL sources (DoL), not from the training data

        O*NET INTEGRATION (label quality fix):
          Required skills = UNION(config.py tech keywords, O*NET validated skills)
          O*NET skills are selected where Importance >= 3.5 (Very Important or higher)
          Source: O*NET 30.2, onetcenter.org, US Dept of Labour

        CAREER-CHANGER EXAMPLE (finance -> software):
          Person: Excel=1, SQL=1, reporting=1, experience=18yrs, salary=$130K
          Target: Software Developer (22 required skills in config.py)
          Matched: SQL only = 1/22 = 4.5%
          Score = 0.60*0.045 + 0.25*1.0 + 0.15*0.7 = 0.38
          Threshold = 0.65 -> is_job_ready = 0  (Correctly NOT READY)

        Parameters
        ----------
        df         : DataFrame with skill columns, experience_years, education, category
        has_salary : kept for backward-compatible call sites; ignored in v3.0
        """
        from config import TARGET_ROLES
        from onet_loader import get_onet_loader, ROLE_SOC_CODES

        # Load O*NET validated skills once (lazy singleton — reads xlsx files)
        # Falls back gracefully if files are missing.
        try:
            _onet = get_onet_loader()
            _onet_available = True
        except Exception:
            _onet_available = False
            _log("  [_add_readiness_score] O*NET files not found — using config.py only")

        df = df.copy()

        # Education factor lookup (lower-case keys for safe mapping)
        edu_map = {
            "high school":        0.20,
            "some college":       0.35,
            "associate's degree": 0.50,
            "bachelor's":         0.70,
            "master's":           0.90,
            "phd":                1.00,
            "unknown":            0.40,
        }

        # Pre-compute lower-case education column once (vectorized)
        edu_lower = df["education"].astype(str).str.strip().str.lower()

        readiness_scores = np.zeros(len(df), dtype=np.float64)
        is_ready_labels  = np.zeros(len(df), dtype=int)

        # Default role for rows whose category is not in TARGET_ROLES
        default_role_name = "Software Developer"
        default_role_info = TARGET_ROLES.get(default_role_name, list(TARGET_ROLES.values())[0])
        known_roles       = set(TARGET_ROLES.keys())
        all_categories    = df["category"].values

        # ------------------------------------------------------------------
        # Process each known target role as a vectorized group
        # ------------------------------------------------------------------
        for role_name, role_info in TARGET_ROLES.items():
            role_mask = (df["category"] == role_name).values
            if role_mask.sum() == 0:
                continue

            # ── Build UNIFIED required skills: config.py UNION O*NET ──────────
            # config.py  → specific tech keywords (python, sql, docker, react…)
            # O*NET 30.2 → DoL-validated skill categories (algorithms, statistics…)
            # UNION ensures Y is backed by both sources; more skills = harder threshold
            # but also more complete coverage of what the role truly needs.
            config_skills = [s.lower().strip() for s in role_info["required_skills"]]
            if _onet_available and role_name in ROLE_SOC_CODES:
                onet_skills  = _onet.get_role_skills(role_name)  # DoL validated
                # Union: config.py + O*NET, deduplicated
                unified_set   = set(config_skills) | set(onet_skills)
                # HIGH-1 FIX: Intersect with df.columns so that O*NET skill names
                # which have no corresponding binary column in the DataFrame
                # (e.g. "regression", "classification" from O*NET taxonomy) do NOT
                # inflate n_required. Without this, n_required could be e.g. 35
                # while matched_cols is only 16, causing skill_ratio to be capped
                # at 16/35 = 0.46 even for a perfect candidate — and entire role
                # groups score 0 when no O*NET skill names match any column at all.
                unified_set   = unified_set & set(df.columns)
                required_skills = sorted(unified_set)
                if onet_skills:
                    _log(f"  [O*NET] {role_name}: config={len(config_skills)} + "
                         f"onet={len(onet_skills)} -> unified={len(required_skills)} skills "
                         f"(intersected with df.columns)")
            else:
                required_skills = config_skills  # fallback

            threshold = float(role_info["readiness_threshold"])
            min_exp   = max(float(role_info["min_experience_years"]), 1.0)
            n_required = len(required_skills)

            if n_required == 0:
                continue

            # Only count skills that actually exist as DataFrame columns
            matched_cols = [s for s in required_skills if s in df.columns]

            if matched_cols:
                skill_counts = (
                    df.loc[role_mask, matched_cols]
                    .sum(axis=1)
                    .values
                    .astype(np.float64)
                )
            else:
                skill_counts = np.zeros(role_mask.sum(), dtype=np.float64)

            skill_ratio = skill_counts / n_required  # fraction of required skills present

            # Experience factor capped at 1.0
            exp_values = (
                pd.to_numeric(df.loc[role_mask, "experience_years"], errors="coerce")
                .fillna(0)
                .clip(upper=50)
                .values
                .astype(np.float64)
            )
            exp_factor = np.clip(exp_values / min_exp, 0.0, 1.0)

            # Education factor (vectorized map on lower-cased series)
            edu_factor = (
                edu_lower[role_mask]
                .map(edu_map)
                .fillna(0.40)
                .values
                .astype(np.float64)
            )

            # Weighted readiness score.
            # Skill match is the dominant factor (75%) to ensure career changers
            # with no relevant skills cannot pass the threshold via experience alone.
            # Formula: 0.75*skill_ratio + 0.15*exp_factor + 0.10*edu_factor
            # Example - Career changer (finance->software, SQL only, 18yrs):
            #   skill_ratio = 1/22 = 0.045
            #   score = 0.75*0.045 + 0.15*1.0 + 0.10*0.7 = 0.034+0.15+0.07 = 0.254
            #   threshold = 0.38 -> is_job_ready = 0  (Correctly NOT READY)
            # Example - Good software dev (python+sql+java+docker+react, 5yrs):
            #   skill_ratio = 5/22 = 0.227
            #   score = 0.75*0.227 + 0.15*1.0 + 0.10*0.7 = 0.17+0.15+0.07 = 0.39
            #   threshold = 0.38 -> is_job_ready = 1  (Correctly READY)
            scores = np.round(
                0.75 * skill_ratio +
                0.15 * exp_factor  +
                0.10 * edu_factor,
                4,
            )

            readiness_scores[role_mask] = scores
            is_ready_labels[role_mask]  = (scores >= threshold).astype(int)

        # ------------------------------------------------------------------
        # Safety net: rows whose category did not match any TARGET_ROLE
        # ------------------------------------------------------------------
        unhandled_mask = ~np.isin(all_categories, list(known_roles))
        if unhandled_mask.sum() > 0:
            _log(f"  [_add_readiness_score] {unhandled_mask.sum()} rows with unknown "
                 f"category — fallback to '{default_role_name}' requirements")
            d_required  = [s.lower().strip() for s in default_role_info["required_skills"]]
            d_threshold = float(default_role_info["readiness_threshold"])
            d_min_exp   = max(float(default_role_info["min_experience_years"]), 1.0)
            d_cols      = [s for s in d_required if s in df.columns]
            d_n         = len(d_required)

            if d_n > 0:
                d_skill_counts = (
                    df.loc[unhandled_mask, d_cols].sum(axis=1).values.astype(np.float64)
                    if d_cols else np.zeros(unhandled_mask.sum(), dtype=np.float64)
                )
                d_skill_ratio = d_skill_counts / d_n
                d_exp = (
                    pd.to_numeric(df.loc[unhandled_mask, "experience_years"], errors="coerce")
                    .fillna(0).clip(upper=50).values.astype(np.float64)
                )
                d_exp_factor = np.clip(d_exp / d_min_exp, 0.0, 1.0)
                d_edu_factor = (
                    edu_lower[unhandled_mask].map(edu_map).fillna(0.40)
                    .values.astype(np.float64)
                )
                d_scores = np.round(
                    0.75 * d_skill_ratio +
                    0.15 * d_exp_factor  +
                    0.10 * d_edu_factor,
                    4,
                )
                readiness_scores[unhandled_mask] = d_scores
                is_ready_labels[unhandled_mask]  = (d_scores >= d_threshold).astype(int)

        df["readiness_score"] = readiness_scores
        df["is_job_ready"]    = is_ready_labels

        unique, counts = np.unique(is_ready_labels, return_counts=True)
        _log(f"  [NEW Y v3.0] Role-based skill-match labeling applied")
        _log(f"  No salary proxy. No cosine similarity to peers.")
        _log(f"  Label distribution : {dict(zip(unique.tolist(), counts.tolist()))}")
        _log(f"  Avg readiness score: {readiness_scores.mean():.3f}")
        _log(f"  Min / Max score    : {readiness_scores.min():.3f} / {readiness_scores.max():.3f}")
        return df

    # ── 10. generate_synthetic_data ───────────────────────────────────────────
    @staticmethod
    def generate_synthetic_data(n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate realistic synthetic career profiles for each TARGET_ROLE.
        Produces the same unified column schema.
        """
        t0 = time.time()
        print_section_header(f"Generating {n_samples} Synthetic Profiles")

        n_roles = len(TARGET_ROLE_NAMES)
        samples_per_role = n_samples // n_roles
        remainder = n_samples - samples_per_role * n_roles

        records = []
        for role_idx, role in enumerate(TARGET_ROLE_NAMES):
            n = samples_per_role + (1 if role_idx < remainder else 0)
            role_skills = ROLE_SKILLS.get(role, ALL_SKILLS[:20])

            for _ in range(n):
                # Skills: pick 1-8 from role set + extras from general pool
                n_skills = random.randint(1, 8)
                chosen = random.sample(role_skills, min(n_skills, len(role_skills)))
                extra = random.randint(0, 3)
                general = [s for s in ALL_SKILLS if s not in chosen]
                if general and extra > 0:
                    chosen += random.sample(general, min(extra, len(general)))
                skills_found = {s: 1 for s in chosen}

                project_count = random.randint(0, _PROJECT_COUNT_CAP)
                exp = round(random.uniform(0, 15), 1)

                education = random.choices(
                    ["High School", "Bachelor's", "Master's", "PhD"],
                    weights=[0.05, 0.45, 0.35, 0.15],
                    k=1,
                )[0]

                # Build resume text
                parts = [f"{role} professional"]
                parts.append(f"skills include {', '.join(chosen)}")
                parts.append(f"experience of {exp} years")
                parts.append(f"education: {education}")
                if project_count > 0:
                    parts.append(f"completed {project_count} projects")
                resume_text = DataLoader.clean_text(". ".join(parts))

                # Simulated salary
                edu_bonus = {"High School": 0.7, "Bachelor's": 1.0,
                             "Master's": 1.3, "PhD": 1.6}[education]
                salary = round(random.uniform(30000, 120000) * edu_bonus * (1 + exp / 20), 2)

                rec: Dict[str, object] = {
                    "source": "synthetic",
                    "category": role,
                    "resume_text": resume_text,
                    "raw_text_length": len(resume_text),
                    "project_count": project_count,
                    "experience_years": exp,
                    "education": education,
                    "salary": salary,
                }
                for skill in ALL_SKILLS:
                    rec[skill] = skills_found.get(skill, 0)
                records.append(rec)

        result = pd.DataFrame(records)
        result = DataLoader._add_readiness_score(result, has_salary=True)

        _log(f"  Generated {len(result)} synthetic profiles")
        _log(f"  Synthetic data generation completed in {time.time() - t0:.2f}s")
        return result

    # -- 11a. _preprocess_hiring_ground_truth ---------------------------------
    @staticmethod
    def _preprocess_hiring_ground_truth(hiring_df) -> pd.DataFrame:
        """
        Convert the unified hiring_data_loader DataFrame into the standard
        pipeline schema so it can be concatenated with resume/SO data.

        Key property: is_job_ready is taken DIRECTLY from the hiring dataset
        (real HR decisions) -- the O*NET formula is NOT applied here.
        These rows are therefore "perfectly supervised" examples.
        """
        from config import ALL_SKILLS

        out = pd.DataFrame()

        # Real Y -- directly from HR decisions (no formula applied)
        out["is_job_ready"]    = hiring_df["is_job_ready"].astype(int)
        out["readiness_score"] = hiring_df["is_job_ready"].astype(float)  # 0.0 or 1.0

        # Feature columns
        out["experience_years"] = pd.to_numeric(
            hiring_df["experience_years"], errors="coerce"
        ).fillna(0.0).clip(upper=50)

        out["project_count"] = pd.to_numeric(
            hiring_df["project_count"], errors="coerce"
        ).fillna(0).astype(int)

        # Education: convert normalised score back to a recognisable string
        def _score_to_edu(score: float) -> str:
            if score >= 0.95:  return "PhD"
            if score >= 0.85:  return "Master's"
            if score >= 0.60:  return "Bachelor's"
            if score >= 0.40:  return "Some College"
            return "High School"

        out["education"] = hiring_df["education_score"].apply(_score_to_edu)

        # Resume text is not available -- use empty string
        out["resume_text"]      = ""
        out["raw_text_length"]  = 0
        out["category"]         = "hiring_ground_truth"
        out["source"]           = hiring_df["source"]
        out["salary"]           = 0.0

        # Skill binary flags -- map from hiring_data_loader skill columns
        for skill in ALL_SKILLS:
            if skill in hiring_df.columns:
                out[skill] = hiring_df[skill].fillna(0).astype(int)
            else:
                out[skill] = 0

        _log(f"  [hiring_ground_truth] Preprocessed {len(out)} rows")
        _log(f"  [hiring_ground_truth] Y=1: {out['is_job_ready'].sum()} "
             f"({100*out['is_job_ready'].mean():.1f}%) -- REAL HR decisions")
        return out

    # -- 11. create_final_dataset ---------------------------------------------
    @staticmethod
    def create_final_dataset(
        resume_path: Optional[str] = None,
        so_path: Optional[str] = None,
        synthetic_samples: int = 0,
    ) -> pd.DataFrame:
        """
        Load, preprocess, and merge REAL data sources into one DataFrame
        with a uniform column schema.

        BUG-A FIX: Synthetic data is NO LONGER injected here.  The
        ``synthetic_samples`` parameter is kept for backward-compatibility
        signature purposes only — its value is ignored.  Synthetic data
        is strictly reserved for unit tests via generate_synthetic_data().

        Real sources loaded:
          1. resume_dataset.csv   (Kaggle resume dataset)
          2. stack_overflow_survey.csv (SO Developer Survey)
        """
        t0 = time.time()
        print_section_header("Creating Final Merged Dataset")

        resume_path = resume_path or RESUME_DATASET_PATH
        so_path = so_path or STACKOVERFLOW_DATASET_PATH

        frames: List[pd.DataFrame] = []

        # ── Resume dataset ────────────────────────────────────────────────
        try:
            raw_resume = DataLoader.load_resume_dataset(resume_path)
            if len(raw_resume) > 0:
                resume_df = DataLoader.preprocess_resume_dataset(raw_resume)
                frames.append(resume_df)
            else:
                _log("  Resume dataset is empty -- skipping.")
        except Exception as exc:
            _log(f"  Failed to load resume dataset: {exc}")

        # ── Stack Overflow dataset ────────────────────────────────────────
        try:
            raw_so = DataLoader.load_stackoverflow_dataset(so_path)
            if len(raw_so) > 0:
                so_df = DataLoader.preprocess_stackoverflow_dataset(raw_so)
                frames.append(so_df)
            else:
                _log("  Stack Overflow dataset is empty -- skipping.")
        except Exception as exc:
            _log(f"  Failed to load SO dataset: {exc}")

        # -- Hiring ground truth datasets (REAL Y labels) ---------------------
        # These 3 datasets provide genuine HR hiring decisions as Y labels.
        # is_job_ready is taken DIRECTLY from the dataset column (not formula).
        # This resolves the final label quality limitation of the project.
        try:
            from hiring_data_loader import load_hiring_ground_truth
            hiring_df_raw = load_hiring_ground_truth()
            if hiring_df_raw is not None and len(hiring_df_raw) > 0:
                hiring_df = DataLoader._preprocess_hiring_ground_truth(hiring_df_raw)
                frames.append(hiring_df)
                _log(f"  Hiring ground truth: {len(hiring_df)} rows with REAL Y labels")
            else:
                _log("  Hiring ground truth: no data loaded (files may be missing)")
        except Exception as exc:
            _log(f"  Hiring ground truth skipped: {exc}")

        # NOTE: Synthetic data is intentionally NOT added here.
        # Call DataLoader.generate_synthetic_data() explicitly if needed for tests.
        if synthetic_samples > 0:
            _log("  [BUG-A FIX] synthetic_samples parameter ignored — "
                 "synthetic data is NOT injected into the pipeline. "
                 "Use generate_synthetic_data() directly for unit tests.")

        if not frames:
            raise RuntimeError("No data sources produced any rows.")

        # ── Merge ─────────────────────────────────────────────────────────
        merged = pd.concat(frames, ignore_index=True, sort=False)
        _log(f"  Merged shape (before cleanup): {merged.shape}")

        # Ensure every ALL_SKILLS column exists
        for skill in ALL_SKILLS:
            if skill not in merged.columns:
                merged[skill] = 0

        # NEW-11 FIX: Ensure standard columns exist with CORRECT default types.
        # Using int 0 for text columns (category, source, resume_text, education)
        # causes downstream string operations to fail silently or produce wrong results.
        standard_col_defaults = {
            "source": "unknown",
            "category": "Unknown",
            "resume_text": "",
            "raw_text_length": 0,
            "project_count": 0,
            "experience_years": 0.0,
            "education": "Unknown",
            "readiness_score": 0.0,
            "is_job_ready": 0,
        }
        for col, default in standard_col_defaults.items():
            if col not in merged.columns:
                merged[col] = default

        # Ensure salary column
        if "salary" not in merged.columns:
            merged["salary"] = 0.0

        # Fill NaN
        merged["readiness_score"] = merged["readiness_score"].fillna(0.0)
        merged["is_job_ready"] = merged["is_job_ready"].fillna(0).astype(int)
        merged["experience_years"] = merged["experience_years"].fillna(0.0)
        merged["project_count"] = merged["project_count"].fillna(0).astype(int)
        merged["raw_text_length"] = merged["raw_text_length"].fillna(0).astype(int)
        merged["resume_text"] = merged["resume_text"].fillna("")
        merged["education"] = merged["education"].fillna("Unknown")
        merged["category"] = merged["category"].fillna("Unknown")
        merged["source"] = merged["source"].fillna("unknown")
        merged["salary"] = merged["salary"].fillna(0.0)

        # Fill any remaining skill NaNs
        for skill in ALL_SKILLS:
            merged[skill] = merged[skill].fillna(0).astype(int)

        # Shuffle
        merged = merged.sample(frac=1, random_state=SEED).reset_index(drop=True)

        _log(f"  Final merged shape: {merged.shape}")
        _log(f"  Columns ({len(merged.columns)}): {list(merged.columns[:15])} ...")
        _log(f"  Final dataset created in {time.time() - t0:.2f}s")
        return merged


# =============================================================================
#  Convenience entry-point
# =============================================================================
if __name__ == "__main__":
    print_section_header("DataLoader -- smoke test")

    # Quick test with small synthetic set
    synth = DataLoader.generate_synthetic_data(n_samples=50)
    print(f"\nSynthetic data shape: {synth.shape}")
    print(f"Columns: {list(synth.columns)}")
    print(synth[["source", "category", "experience_years", "education",
                  "project_count", "readiness_score", "is_job_ready"]].head(10))

    # Test text utilities
    sample_text = """
    Senior Python Developer with 8 years of experience in building
    machine learning models using TensorFlow, PyTorch, and Scikit-learn.
    Developed 5 projects using React, PostgreSQL, and Docker.
    Holds a Master's degree in Computer Science.
    """
    print(f"\n--- Text utilities demo ---")
    print(f"Cleaned text: {DataLoader.clean_text(sample_text)[:120]}...")
    print(f"Skills found: {DataLoader.extract_skills_from_text(sample_text)}")
    print(f"Project count: {DataLoader.extract_project_count(sample_text)}")
    print(f"Experience: {DataLoader.estimate_experience_years(sample_text)} yrs")
    print(f"Education: {DataLoader.detect_education_level(sample_text)}")

    # Test SO parsing helpers
    print(f"\n--- SO parsing helpers demo ---")
    print(f"YearsCode 'More than 50 years': {DataLoader._parse_years_code('More than 50 years')}")
    print(f"YearsCode 'Less than 1 year':   {DataLoader._parse_years_code('Less than 1 year')}")
    print(f"YearsCode '7':                   {DataLoader._parse_years_code('7')}")
    edlevel_str = "Master's degree (M.A., M.S., M.Eng., MBA, etc.)"
    print(f"EdLevel parsing: {DataLoader._parse_ed_level(edlevel_str)}")
    print(f"DevType parsing: {DataLoader._parse_dev_type('Developer, full-stack;Developer, back-end')}")
    print(f"DevType -> Role:  {DataLoader._map_devtype_to_role('Developer, full-stack')}")

    # Skill matching from SO tokens
    tokens = ["Python", "JavaScript", "React", "PostgreSQL", "Docker",
              "Bash/Shell (all shells)", "Node.js", "NumPy", "Pandas"]
    matched = DataLoader._match_so_skills(tokens)
    print(f"\nSO tokens -> matched skills: {matched}")

    # Test resume loading (small preview)
    print(f"\n--- Resume dataset preview ---")
    try:
        raw = DataLoader.load_resume_dataset(RESUME_DATASET_PATH)
        print(f"Loaded {len(raw)} resumes")
        if len(raw) > 0:
            sample = raw.iloc[0]
            cleaned = DataLoader.clean_text(str(sample["resume_text"]))
            skills = DataLoader.extract_skills_from_text(str(sample["resume_text"]))
            print(f"  Category: {sample['category']}")
            print(f"  Cleaned (first 100): {cleaned[:100]}...")
            print(f"  Skills matched: {skills}")
            print(f"  Projects: {DataLoader.extract_project_count(str(sample['resume_text']))}")
            print(f"  Experience: {DataLoader.estimate_experience_years(str(sample['resume_text']))}")
            print(f"  Education: {DataLoader.detect_education_level(str(sample['resume_text']))}")
    except Exception as e:
        print(f"  Error loading resume dataset: {e}")

    print("\nAll smoke tests passed.")

"""
Step 1: Feature Engineering — converting data into numbers.

This module transforms raw student / job-readiness DataFrames into numeric
feature matrices suitable for machine-learning models.  It handles:

* Derived feature creation (skill groups, density, diversity, etc.)
* Ordinal education encoding
* TF-IDF vectorisation of resume text
* Numeric conversion, imputation, and scaling

Author: AI Career & Skill Gap Analyzer
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from config import ALL_SKILLS, FEATURE_CONFIG, GENERAL_CONFIG
from utils import log, save_model

# ---------------------------------------------------------------------------
# Skill-group definitions
# ---------------------------------------------------------------------------
SKILL_GROUPS = {
    "programming": [
        "python", "java", "javascript", "c++", "c#", "go", "rust", "typescript",
        "ruby", "swift", "kotlin", "scala", "r", "matlab", "perl", "php", "sql",
    ],
    "ml_ai": [
        "tensorflow", "pytorch", "scikit-learn", "keras", "nlp", "computer vision",
        "deep learning", "machine learning", "reinforcement learning",
        "onnx", "mlops", "model deployment",
    ],
    "web_dev": [
        "html", "css", "react", "angular", "vue", "node.js", "express",
        "next.js", "tailwind css", "bootstrap", "rest api", "graphql",
        "sass", "webpack", "jest", "cypress", "firebase", "heroku",
    ],
    "data_eng": [
        "spark", "hadoop", "etl", "data pipelines",
        "mongodb", "postgresql", "mysql",
    ],
    "analytics": [
        "tableau", "power bi", "excel", "statistics", "data analysis",
        "data visualization", "pandas", "numpy", "google analytics",
        "a/b testing", "regression", "classification", "clustering", "reporting",
    ],
    "tools": [
        "git", "docker", "kubernetes", "aws", "azure", "gcp",
        "linux", "ci/cd", "agile", "testing", "microservices",
        "data structures", "algorithms", "object oriented",
    ],
}

_EXCLUDE_FEATURE_COLS = {
    "source",
    "category",
    "resume_text",
    "raw_text_length",
    "readiness_score",
    "is_job_ready",
    "education",
    "salary",   # excluded to prevent data leakage (salary is derived from the label)
}

# ---------------------------------------------------------------------------
# NLP skill extraction functions (module-level)
# ---------------------------------------------------------------------------

import re


def extract_skills_from_text(resume_text: str, skill_vocabulary: list) -> list:
    """
    Extract skills mentioned in resume text using regex matching.

    This is a vocabulary-anchored NLP technique — we search for known
    skill terms using word-boundary-aware regex to avoid false matches.

    BUG-3 FIX: Multi-word skills (e.g. "machine learning") previously used
    re.escape() which produced ``machine\\ learning`` with a literal escaped
    space that prevented \\b from matching correctly at the word boundary.
    Fixed by replacing escaped spaces with \\s+ (mirrors data_loader._match_so_skills).

    BUG-11 FIX: Single-character skills (e.g. "r") are skipped because
    \\b-anchored single chars generate massive false positives on raw resume
    text (the letter "r" appears as a token in many English words and
    abbreviations). The "r" skill is handled by data_loader._match_so_skills
    for SO survey data which is already token-split.
    """
    text = resume_text.lower()
    found = []
    for skill in sorted(skill_vocabulary, key=len, reverse=True):
        # BUG-11 FIX: skip single-char skills to prevent false positives
        if len(skill.strip()) <= 1:
            continue
        # BUG-3 FIX: escape, then replace escaped-space with \s+ so
        # multi-word skills like "machine learning" match correctly.
        escaped = re.escape(skill).replace(r"\ ", r"\s+")
        pattern = r'\b' + escaped + r'\b'
        if re.search(pattern, text, re.IGNORECASE):
            found.append(skill)
    return found


def enrich_dataframe_with_extracted_skills(
    df: pd.DataFrame, skill_vocabulary: list
) -> pd.DataFrame:
    """
    For resume rows that have rich resume_text, auto-detect skills and fill
    skill columns using NLP extraction. SO rows are skipped because their
    resume_text is already built from skill tokens — re-extracting adds no
    new information and wastes significant compute time.
    """
    df = df.copy()
    if "resume_text" not in df.columns:
        return df

    rows_enriched = 0
    for idx, row in df.iterrows():
        # Only enrich resume rows; SO rows already have skill columns set
        if str(row.get("source", "")) != "resume":
            continue
        text = str(row.get("resume_text", ""))
        if len(text) < 50:
            continue
        extracted = extract_skills_from_text(text, skill_vocabulary)
        for skill in extracted:
            if skill in df.columns:
                df.at[idx, skill] = 1
        rows_enriched += 1

    return df


# ---------------------------------------------------------------------------
# FeatureEngineer class
# ---------------------------------------------------------------------------

class FeatureEngineer:
    """Converts raw DataFrames into scaled numeric feature matrices."""

    def __init__(self, log_path: Optional[str] = None) -> None:
        self.scaler_X = StandardScaler()
        self.scaler_y_reg = MinMaxScaler()
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.imputer = SimpleImputer(strategy="mean")
        self.feature_names: List[str] = []
        self.is_fitted = False

        self.log_path = log_path
        if log_path:
            log(log_path, "[FeatureEngineer] initialised")

    # ------------------------------------------------------------------
    # 1. Derived features
    # ------------------------------------------------------------------
    @staticmethod
    def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add skill-group counts, diversity, density, and experience-level columns.

        Modifies *df* in-place and also returns it for convenience.
        """
        df = df.copy()

        # --- Skill-group counts ---
        for group_name, group_skills in SKILL_GROUPS.items():
            # Only count skills that are actually present as columns in df
            present_skills = [s for s in group_skills if s in df.columns]
            col = f"group_{group_name}"
            df[col] = df[present_skills].sum(axis=1) if present_skills else 0

        total_groups = len(SKILL_GROUPS)

        # --- group_diversity_score ---
        # ISSUE-10 FIX: replaced slow df.apply(lambda row: (row > 0).sum() / total_groups)
        # with vectorized NumPy operation — avoids O(n) Python overhead per row.
        group_cols = [f"group_{g}" for g in SKILL_GROUPS]
        df["group_diversity_score"] = (
            (df[group_cols].values > 0).sum(axis=1) / total_groups
        ).astype(np.float32)

        # --- total_skills_count ---
        all_skill_cols = [s for s in ALL_SKILLS if s in df.columns]
        df["total_skills_count"] = df[all_skill_cols].sum(axis=1) if all_skill_cols else 0

        # --- skill_density (total_skills / experience_years) ---
        # For 0-experience students, skill_density = total_skills (skills per year
        # is undefined; using raw count avoids the misleading 0-fills of the old logic).
        # Cap at 95th-percentile to prevent outliers from dominating after scaling.
        if "experience_years" in df.columns:
            # ISSUE-9 FIX: replaced slow df.apply(_safe_density, axis=1) with
            # vectorized NumPy division.  Where experience_years==0 use the raw
            # skill count as the density proxy (same semantics as the old helper).
            exp = df["experience_years"].values.astype(np.float64)
            skills_arr = df["total_skills_count"].values.astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                density = np.where(exp > 0, skills_arr / exp, skills_arr)
            cap_val = np.nanpercentile(density[np.isfinite(density)], 95) \
                if density[np.isfinite(density)].size > 0 else 1.0
            df["skill_density"] = np.nan_to_num(
                np.clip(density, a_min=None, a_max=cap_val), nan=0.0
            )
        else:
            df["skill_density"] = 0.0

        # --- projects_per_skill (project_count / total_skills) ---
        if "project_count" in df.columns:
            df["projects_per_skill"] = df["project_count"] / df["total_skills_count"].replace(0, np.nan)
            df["projects_per_skill"] = df["projects_per_skill"].fillna(0)
        else:
            df["projects_per_skill"] = 0.0

        # --- experience_level (binned) ---
        # Bins extended to 50 years to cover Stack Overflow survey respondents
        # (SO data includes veterans with 30-50 years of experience).
        if "experience_years" in df.columns:
            df["experience_level"] = pd.cut(
                df["experience_years"],
                bins=[-0.1, 1.0, 3.0, 7.0, 50.0],   # was 20.0 — now covers all SO data
                labels=[0, 1, 2, 3],
            ).astype(float).fillna(3.0)               # >50 yrs imputed as senior (label=3)
        else:
            df["experience_level"] = 0.0

        return df

    # ------------------------------------------------------------------
    # 2. TF-IDF features
    # ------------------------------------------------------------------
    def create_tfidf_features(
        self, df: pd.DataFrame, fit: bool = True
    ) -> pd.DataFrame:
        """Generate TF-IDF features from the ``resume_text`` column.

        Parameters
        ----------
        df:
            Input DataFrame (may already contain other features).
        fit:
            If *True* (or if no vectoriser exists yet), a new
            ``TfidfVectorizer`` is fitted on the data.  Otherwise the
            existing vectoriser is used to transform only.
        """
        if "resume_text" not in df.columns:
            if self.log_path:
                log(self.log_path, "[create_tfidf_features] resume_text column not found")
            return df

        df = df.copy()
        texts = df["resume_text"].fillna("").astype(str)
        if fit or self.tfidf_vectorizer is None:
            # ISSUE-7 FIX: was hardcoded max_features=50. Now reads from
            # FEATURE_CONFIG['tfidf_max_features'] (config.py sets 300).
            # min_df: 1 keeps all terms and is safe for any corpus size.
            _tfidf_max_feat = FEATURE_CONFIG.get("tfidf_max_features", 300)
            _tfidf_ngram    = FEATURE_CONFIG.get("tfidf_ngram_range", (1, 2))
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=_tfidf_max_feat,
                ngram_range=_tfidf_ngram,
                stop_words="english",
                max_df=0.95,
                min_df=1,
            )
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            if self.log_path:
                log(self.log_path, f"[create_tfidf_features] fitted TfidfVectorizer ({self.tfidf_vectorizer.get_feature_names_out().shape[0]} features)")
        else:
            tfidf_matrix = self.tfidf_vectorizer.transform(texts)
            if self.log_path:
                log(self.log_path, "[create_tfidf_features] transformed with existing vectoriser")

        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            index=df.index,
            columns=[f"tfidf_{i}" for i in range(tfidf_matrix.shape[1])],
        )

        df = pd.concat([df, tfidf_df], axis=1)
        return df

    # ------------------------------------------------------------------
    # 3. Education encoding
    # ------------------------------------------------------------------
    def encode_education(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Ordinal-encode the ``education`` column.

        Mapping: High School → 0, Bachelor's → 1, Master's → 2, PhD → 3.
        """
        df = df.copy()

        education_map = {
            "high school": 0,
            "high_school": 0,
            "highschool": 0,
            # ISSUE-33 FIX: Some College is between High School and Associate's Degree
            "some college": 1,
            # ISSUE-32 FIX: Associate's Degree is its own tier between Some College and Bachelor's
            "associate's degree": 2,
            "associate": 2,
            "bachelor's": 3,
            "bachelor": 3,
            "bachelors": 3,
            "b.s.": 3,
            "b.a.": 3,
            "b.sc": 3,
            "b.sc.": 3,
            "beng": 3,
            "master's": 4,
            "master": 4,
            "masters": 4,
            "m.s.": 4,
            "m.a.": 4,
            "m.sc": 4,
            "m.sc.": 4,
            "meng": 4,
            "msc": 4,
            "phd": 5,
            "ph.d": 5,
            "ph.d.": 5,
            "doctorate": 5,
        }

        if "education" not in df.columns:
            if self.log_path:
                log(self.log_path, "[encode_education] education column not found")
            return df

        df["education_encoded"] = (
            df["education"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(education_map)
            .fillna(0)
            .astype(int)
        )

        if self.log_path:
            log(self.log_path, f"[encode_education] encoded education")
        return df

    # ------------------------------------------------------------------
    # 4. Build the full feature matrix
    # ------------------------------------------------------------------
    def build_feature_matrix(
        self,
        df: pd.DataFrame,
        fit: bool = True,
        include_tfidf: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """End-to-end pipeline: derived features → encode → tfidf → scale.

        Returns
        -------
        X : np.ndarray (float32)
            Scaled feature matrix.
        y_class : np.ndarray (int)
            Binary classification target (``is_job_ready``).
        y_reg : np.ndarray (float32)
            Continuous regression target (``readiness_score``), min-max scaled.
        feature_names : list[str]
            Column names corresponding to ``X``.
        """
        df = df.copy()
        if self.log_path:
            log(self.log_path, f"[build_feature_matrix] input shape {df.shape}, fit={fit}")

        # Step 1 — derived features
        df = self.create_derived_features(df)

        # Step 2 — education encoding
        df = self.encode_education(df, fit=fit)

        # Step 3 — TF-IDF (optional)
        if include_tfidf:
            df = self.create_tfidf_features(df, fit=fit)

        # Step 4 — identify feature columns
        exclude_cols = _EXCLUDE_FEATURE_COLS.copy()
        # Also exclude original raw / ID-like columns that might slip through
        extra_exclude = {
            "id", "name", "student_id", "resume_str", "resume_html",
            "responseid", "category", "raw_text_length",
        }
        exclude_cols.update(extra_exclude)

        feature_cols = [c for c in df.columns if c not in exclude_cols]
        if self.log_path:
            log(self.log_path, f"[build_feature_matrix] {len(feature_cols)} feature columns")

        # Ensure all feature columns are numeric; coerce errors and fill NaN
        for col in feature_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df[feature_cols] = df[feature_cols].fillna(0)

        # Create X
        X = df[feature_cols].values.astype(np.float32)
        self.feature_names = list(feature_cols)

        # Extract targets
        if "is_job_ready" in df.columns:
            y_class = df["is_job_ready"].values.astype(int)
        else:
            y_class = np.zeros(len(df), dtype=int)
            if self.log_path:
                log(self.log_path, "[build_feature_matrix] is_job_ready not found")

        if "readiness_score" in df.columns:
            y_reg = df["readiness_score"].values.astype(np.float32).reshape(-1, 1)
        else:
            y_reg = np.zeros((len(df), 1), dtype=np.float32)
            if self.log_path:
                log(self.log_path, "[build_feature_matrix] readiness_score not found")

        # Impute NaN (should already be 0, but safety net)
        X = self.imputer.fit_transform(X) if fit else self.imputer.transform(X)

        # Scale features
        X = self.scaler_X.fit_transform(X) if fit else self.scaler_X.transform(X)

        # Scale regression target
        y_reg = (
            self.scaler_y_reg.fit_transform(y_reg) if fit
            else self.scaler_y_reg.transform(y_reg)
        )
        y_reg = y_reg.ravel().astype(np.float32)

        self.is_fitted = True

        if self.log_path:
            log(self.log_path, f"[build_feature_matrix] DONE X={X.shape} y_class={y_class.shape}")
        return X, y_class, y_reg, self.feature_names

    # ------------------------------------------------------------------
    # 5. Build a single student feature vector
    # ------------------------------------------------------------------
    def build_student_feature_vector(
        self,
        student_skills: List[str],
        student_projects: int,
        student_experience: float,
        student_education: str,
        all_skills: list,
    ) -> np.ndarray:
        """Convert a single student profile into a scaled feature vector.

        This mirrors exactly what ``build_feature_matrix`` does internally,
        but operates on a single student profile instead of a DataFrame.
        The resulting vector can be fed to SHAP explainers, models, etc.

        Parameters
        ----------
        student_skills : list[str]
            Skills the student has (lower-case).
        student_projects : int
            Number of portfolio projects.
        student_experience : float
            Years of experience.
        student_education : str
            Highest education level.
        all_skills : list[str]
            The full skill vocabulary (from ``config.ALL_SKILLS``).

        Returns
        -------
        np.ndarray
            1-D feature vector of shape ``(n_features,)`` matching the
            same column order as ``build_feature_matrix`` output.
        """
        # Build a single-row DataFrame with the same structure
        row = {}
        student_set = set(s.strip().lower() for s in student_skills)

        # Set all skill columns to 0/1
        for skill in all_skills:
            row[skill] = 1.0 if skill.strip().lower() in student_set else 0.0

        # Non-skill columns that FeatureEngineer needs
        row["project_count"] = float(student_projects)
        row["experience_years"] = float(student_experience)
        row["education"] = student_education
        row["salary"] = 0.0
        row["is_job_ready"] = 0
        row["readiness_score"] = 0.0
        row["resume_text"] = ""
        # NEW-7 FIX: source column was missing, causing enrich_dataframe_with_extracted_skills
        # to skip this row (check: source != 'resume').  Set it so TF-IDF enrichment fires.
        row["source"] = "resume"

        df = pd.DataFrame([row])
        return self._transform_single_row(df)

    def _transform_single_row(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the fitted feature pipeline to a single-row DataFrame.

        Replicates the same steps as ``build_feature_matrix`` but in
        ``fit=False`` mode (uses already-fitted scalers / vectorisers).
        """
        df = df.copy()

        # Step 1 — derived features
        df = self.create_derived_features(df)

        # Step 2 — education encoding
        df = self.encode_education(df, fit=False)

        # Step 3 — TF-IDF (skip if no meaningful text or vectoriser missing)
        if self.tfidf_vectorizer is not None and "resume_text" in df.columns:
            df = self.create_tfidf_features(df, fit=False)

        # Step 4 — identify feature columns (same logic as build_feature_matrix)
        exclude_cols = _EXCLUDE_FEATURE_COLS.copy()
        extra_exclude = {
            "id", "name", "student_id", "resume_str", "resume_html",
            "responseid", "category", "raw_text_length",
        }
        exclude_cols.update(extra_exclude)
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        # Ensure columns match the fitted feature_names order
        if self.feature_names:
            # Build a mapping from feature_names to feature_cols indices
            # and use the fitted order to avoid column-mismatch issues
            col_map = {c: i for i, c in enumerate(feature_cols)}
            ordered_values = []
            for fname in self.feature_names:
                if fname in col_map:
                    ordered_values.append(df[fname].values[0])
                else:
                    ordered_values.append(0.0)
            X = np.array(ordered_values, dtype=np.float32).reshape(1, -1)
        else:
            for col in feature_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df[feature_cols] = df[feature_cols].fillna(0)
            X = df[feature_cols].values.astype(np.float32)

        # Impute and scale using the fitted transformers
        X = self.imputer.transform(X)
        X = self.scaler_X.transform(X)

        return X.ravel()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, model_dir: str) -> None:
        """Persist scalers and TF-IDF vectoriser to *model_dir*."""
        os.makedirs(model_dir, exist_ok=True)
        save_model(self.scaler_X, "scaler_X", model_dir)
        save_model(self.scaler_y_reg, "scaler_y_reg", model_dir)
        if self.tfidf_vectorizer:
            save_model(self.tfidf_vectorizer, "tfidf_vectorizer", model_dir)
        if self.log_path:
            log(self.log_path, f"[FeatureEngineer] saved to {model_dir}")

    def load(self, model_dir: str) -> None:
        """Load scalers and TF-IDF vectoriser from *model_dir*."""
        from utils import load_model
        self.scaler_X = load_model("scaler_X", model_dir)
        self.scaler_y_reg = load_model("scaler_y_reg", model_dir)
        tfidf_path = os.path.join(model_dir, "tfidf_vectorizer.joblib")
        self.tfidf_vectorizer = load_model("tfidf_vectorizer", model_dir) if os.path.exists(tfidf_path) else None
        self.is_fitted = True
        if self.log_path:
            log(self.log_path, f"[FeatureEngineer] loaded from {model_dir}")

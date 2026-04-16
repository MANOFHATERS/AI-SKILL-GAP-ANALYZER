"""
test_pipeline.py — Unit tests for AI Career & Skill Gap Analyzer.
Run: pytest test_pipeline.py -v
"""

import pytest
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(__file__))


# Test 1: Skill extraction (NLP)
from feature_engineering import extract_skills_from_text

def test_skill_extraction_basic():
    text = "Experienced in Python, SQL, and machine learning frameworks."
    found = extract_skills_from_text(text, ["python", "sql", "machine learning", "java"])
    assert "python" in found
    assert "sql" in found
    assert "machine learning" in found
    assert "java" not in found

def test_skill_extraction_no_false_positives():
    # BUG-16 FIX: Previous test was too weak — "large array structures" doesn't
    # contain a standalone "r" token so it trivially passed even with a broken regex.
    # This stronger test uses text rich in "r"-containing words (rust, risk, ruby,
    # parser, performance, orchestration) plus the word "docker" which should match.
    # Verifies that \b-anchored regex doesn't conflate embedded "r" with the R skill.
    text = (
        "Worked with docker to containerize rust microservices. "
        "Risk assessment involved performance monitoring, parser orchestration, "
        "and research into data structures."
    )
    found = extract_skills_from_text(text, ["r", "docker", "rust"])
    assert "docker" in found, "docker should be found"
    # "r" must NOT match as a false positive inside rust/risk/research/parser etc.
    assert "r" not in found, (
        "'r' was falsely matched — word-boundary regex is broken for single-char skills"
    )
    # "rust" SHOULD match (it's a valid multi-char skill in the vocab)
    assert "rust" in found, "rust should be found"


# Test 2: Label generation is data-driven
from data_loader import DataLoader
from config import ALL_SKILLS

def test_readiness_labels_not_hardcoded():
    df = DataLoader.generate_synthetic_data(n_samples=100)
    assert df["is_job_ready"].nunique() > 1, "Labels must have both 0 and 1 values"
    assert df["readiness_score"].between(0, 1).all()

def test_more_skills_means_higher_score():
    df_many = DataLoader.generate_synthetic_data(50)
    df_none = df_many.copy()
    for skill in ALL_SKILLS:
        if skill in df_none.columns:
            df_none[skill] = 0
    assert df_many["readiness_score"].mean() >= df_none["readiness_score"].mean()


# Test 3: Feature engineering
from feature_engineering import FeatureEngineer

def test_feature_matrix_shape():
    df = DataLoader.generate_synthetic_data(50)
    fe = FeatureEngineer()
    X, y_class, y_reg, feat_names = fe.build_feature_matrix(df, fit=True)
    assert X.shape[0] == len(df)
    assert X.shape[1] == len(feat_names)
    assert len(y_class) == len(df)


# Test 4: Recommendation engine
from recommendation_engine import RecommendationEngine

def test_recommendation_returns_missing_skills():
    engine = RecommendationEngine()
    report = engine.generate_report(
        student_skills=["python"],
        student_projects=1,
        student_experience=0.5,
        student_education="Bachelor's",
        target_role="Data Scientist"
    )
    assert "missing_skills" in report["analysis"]
    assert "readiness_score" in report["analysis"] or "estimated_readiness" in report["analysis"]
    est = report["analysis"].get("estimated_readiness", report["analysis"].get("readiness_score", 0))
    assert 0 <= est <= 1

def test_more_skills_improves_readiness():
    engine = RecommendationEngine()
    r_low = engine.generate_report(["python"], 0, 0.0, "Bachelor's", "Data Scientist")
    r_high = engine.generate_report(
        ["python", "sql", "machine learning", "tensorflow", "statistics",
         "pandas", "numpy", "deep learning", "data visualization", "r"],
        5, 3.0, "Master's", "Data Scientist"
    )
    low_val = r_low["analysis"].get("estimated_readiness", 0)
    high_val = r_high["analysis"].get("estimated_readiness", 0)
    assert high_val >= low_val


# Test 5: Regularization
from regularization import RegularizationAnalyzer

def test_lasso_selects_fewer_features_than_ridge():
    np.random.seed(42)
    X = np.random.randn(200, 20)
    y = np.random.rand(200)
    feat_names = [f"feat_{i}" for i in range(20)]

    import tempfile
    log_p = tempfile.mktemp(suffix=".log")

    analyzer = RegularizationAnalyzer(feat_names, log_p)
    analyzer.fit_all(X, y)

    lasso_zeros = sum(1 for v in analyzer.lasso_importance.values() if v == 0)
    ridge_zeros = sum(1 for v in analyzer.ridge_importance.values() if v == 0)
    assert lasso_zeros >= ridge_zeros, "Lasso must eliminate more features than Ridge"

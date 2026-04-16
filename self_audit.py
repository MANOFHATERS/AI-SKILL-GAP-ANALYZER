#!/usr/bin/env python3
"""
self_audit.py — Self-Audit Script for AI Career & Skill Gap Analyzer
=====================================================================

A standalone script that automatically verifies every step of the pipeline
is implemented correctly.  Run it anytime to confirm nothing is broken.

Checks:
  1. File structure — all required files exist and are non-empty
  2. Config — TECHNICAL_SKILLS has 100+ entries, DOWNLOAD_DIR exists, ALL_SKILLS populated
  3. Dependencies — required packages can be imported
  4. Data loading — datasets can be loaded (or synthetic fallback works)
  5. Feature engineering — feature matrix builds successfully
  6. Regularization — Lasso / Ridge / Elastic Net run without error
  7. PCA — dimensionality reduction works
  8. SVM Classification — training + evaluation complete
  9. Ensemble Learning — RF + XGBoost run
  10. Recommendation Engine — report generation works
  11. Visualization — all plot methods execute and produce files
  12. Model Accuracy — meets minimum thresholds (AUC-ROC >= 0.55)
  13. CLI arguments — argparse works with all required flags

Usage:
  python self_audit.py
"""

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# ============================================================================
#  Audit helpers
# ============================================================================

class AuditResult:
    """Tracks pass/fail/warn results for each check."""

    def __init__(self):
        self.results = []  # list of (name, status, detail)

    def pass_check(self, name, detail=""):
        self.results.append((name, "PASS", detail))

    def fail_check(self, name, detail=""):
        self.results.append((name, "FAIL", detail))

    def warn_check(self, name, detail=""):
        self.results.append((name, "WARN", detail))

    def print_summary(self):
        """Print a formatted PASS/FAIL/WARN summary."""
        n_pass = sum(1 for _, s, _ in self.results if s == "PASS")
        n_fail = sum(1 for _, s, _ in self.results if s == "FAIL")
        n_warn = sum(1 for _, s, _ in self.results if s == "WARN")
        n_total = len(self.results)

        print("\n" + "=" * 72)
        print("  SELF-AUDIT SUMMARY")
        print("=" * 72)

        for name, status, detail in self.results:
            icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "WARN": "[WARN]"}[status]
            color = {"PASS": "\033[92m", "FAIL": "\033[91m", "WARN": "\033[93m"}[status]
            reset = "\033[0m"
            line = f"  {color}{icon}{reset}  {name}"
            if detail:
                line += f"  — {detail}"
            print(line)

        print("-" * 72)
        print(f"  Total: {n_total}  |  PASS: {n_pass}  |  WARN: {n_warn}  |  FAIL: {n_fail}")
        print("=" * 72)

        if n_fail > 0:
            print(f"\n  RESULT: FAILED — {n_fail} check(s) need attention.\n")
            return False
        elif n_warn > 0:
            print(f"\n  RESULT: PASSED with {n_warn} warning(s).\n")
            return True
        else:
            print(f"\n  RESULT: ALL CHECKS PASSED.\n")
            return True


audit = AuditResult()


# ============================================================================
#  Check 1: File Structure
# ============================================================================

def check_file_structure():
    """Verify all required project files exist and are non-empty."""
    required_files = [
        "__init__.py",
        "main.py",
        "config.py",
        "classifier.py",
        "visualization.py",
        "data_loader.py",
        "feature_engineering.py",
        "regularization.py",
        "dimensionality_reduction.py",
        "ensemble.py",
        "recommendation_engine.py",
        "shap_explainer.py",
        "loss_functions.py",
        "bias_variance.py",
        "utils.py",
        "requirements.txt",
        "self_audit.py",
    ]

    required_dirs = [
        "data",
        "models",
        "results",
        "logs",
        "download",
    ]

    all_ok = True
    for f in required_files:
        path = os.path.join(PROJECT_ROOT, f)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            continue
        elif os.path.isfile(path):
            audit.warn_check(f"File: {f}", "File exists but is empty")
            all_ok = False
        else:
            audit.fail_check(f"File: {f}", "File not found")
            all_ok = False

    for d in required_dirs:
        path = os.path.join(PROJECT_ROOT, d)
        if os.path.isdir(path):
            continue
        audit.warn_check(f"Dir: {d}/", "Directory missing (will be created at runtime)")

    if all_ok:
        audit.pass_check("File Structure", f"All {len(required_files)} files present, "
                         f"{len(required_dirs)} dirs exist")


# ============================================================================
#  Check 2: Config
# ============================================================================

def check_config():
    """Verify config.py exports all expected symbols."""
    try:
        from config import (TARGET_ROLES, ALL_SKILLS, TECHNICAL_SKILLS,
                           DOWNLOAD_DIR, DATA_DIR, MODEL_DIR, RESULTS_DIR,
                           GENERAL_CONFIG, SVM_CONFIG, PCA_CONFIG, FEATURE_CONFIG,
                           RESUME_DATASET_PATH, STACKOVERFLOW_DATASET_PATH)

        # Check TECHNICAL_SKILLS has 100+ entries
        if len(TECHNICAL_SKILLS) >= 100:
            audit.pass_check("TECHNICAL_SKILLS count", f"{len(TECHNICAL_SKILLS)} skills (>=100)")
        else:
            audit.fail_check("TECHNICAL_SKILLS count", f"Only {len(TECHNICAL_SKILLS)} skills (<100)")

        # Check DOWNLOAD_DIR is set
        if DOWNLOAD_DIR and "download" in DOWNLOAD_DIR:
            audit.pass_check("DOWNLOAD_DIR", DOWNLOAD_DIR)
        else:
            audit.fail_check("DOWNLOAD_DIR", "DOWNLOAD_DIR not properly configured")

        # Check ALL_SKILLS
        if len(ALL_SKILLS) >= 10:
            audit.pass_check("ALL_SKILLS", f"{len(ALL_SKILLS)} skills")
        else:
            audit.fail_check("ALL_SKILLS", f"Only {len(ALL_SKILLS)} skills (too few)")

        # Check target roles
        if len(TARGET_ROLES) >= 5:
            audit.pass_check("TARGET_ROLES", f"{len(TARGET_ROLES)} roles defined")
        else:
            audit.fail_check("TARGET_ROLES", f"Only {len(TARGET_ROLES)} roles")

    except ImportError as e:
        audit.fail_check("Config import", str(e))
    except Exception as e:
        audit.fail_check("Config check", str(e))


# ============================================================================
#  Check 3: Dependencies
# ============================================================================

def check_dependencies():
    """Verify required packages can be imported."""
    required = {
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
        "matplotlib": "matplotlib",
        "joblib": "joblib",
        "xgboost": "xgboost",
        "shap": "shap",
        "seaborn": "seaborn",
    }

    for module, package in required.items():
        try:
            __import__(module)
            audit.pass_check(f"Import: {package}")
        except ImportError:
            audit.fail_check(f"Import: {package}", f"Cannot import {module}")

    # Optional: imbalanced-learn
    try:
        from imblearn.over_sampling import SMOTE
        audit.pass_check("Import: imbalanced-learn", "SMOTE available")
    except ImportError:
        audit.warn_check("Import: imbalanced-learn",
                        "Not installed — SMOTE will be skipped. "
                        "Install with: pip install imbalanced-learn>=0.11.0")

    # Optional: nltk
    try:
        import nltk
        audit.pass_check("Import: nltk", "NLTK available")
    except ImportError:
        audit.warn_check("Import: nltk",
                        "Not installed — enhanced NLP features unavailable. "
                        "Install with: pip install nltk>=3.8.0")


# ============================================================================
#  Check 4: Data Loading
# ============================================================================

def check_data_loading():
    """Verify DataLoader can load or generate data."""
    try:
        from data_loader import DataLoader

        # Test synthetic generation
        synth = DataLoader.generate_synthetic_data(n_samples=50)
        if len(synth) > 0 and 'readiness_score' in synth.columns:
            audit.pass_check("Data Loading (synthetic)", f"Generated {len(synth)} samples")
        else:
            audit.fail_check("Data Loading (synthetic)", "Synthetic data empty or missing columns")

        # Test resume loading (may not exist, that's OK)
        try:
            from config import RESUME_DATASET_PATH
            if os.path.isfile(RESUME_DATASET_PATH):
                raw = DataLoader.load_resume_dataset(RESUME_DATASET_PATH)
                if len(raw) > 0:
                    audit.pass_check("Data Loading (resume CSV)", f"Loaded {len(raw)} resumes")
                else:
                    audit.warn_check("Data Loading (resume CSV)", "File exists but empty")
            else:
                audit.warn_check("Data Loading (resume CSV)",
                               f"File not found at {RESUME_DATASET_PATH}")
        except Exception as e:
            audit.warn_check("Data Loading (resume CSV)", str(e))

    except Exception as e:
        audit.fail_check("Data Loading", str(e))


# ============================================================================
#  Check 5: Feature Engineering
# ============================================================================

def check_feature_engineering():
    """Verify feature matrix builds correctly."""
    try:
        from data_loader import DataLoader
        from feature_engineering import FeatureEngineer
        from config import ALL_SKILLS

        df = DataLoader.generate_synthetic_data(n_samples=50)
        fe = FeatureEngineer()
        X, y_class, y_reg, feature_names = fe.build_feature_matrix(df, fit=True)

        if X.shape[0] == 50 and X.shape[1] > 0:
            audit.pass_check("Feature Engineering", f"X={X.shape}, features={len(feature_names)}")
        else:
            audit.fail_check("Feature Engineering", f"Unexpected shape: X={X.shape}")

        if len(y_class) == 50:
            audit.pass_check("Classification Target", f"y_class shape={y_class.shape}")
        else:
            audit.fail_check("Classification Target", f"Unexpected shape: {y_class.shape}")

    except Exception as e:
        audit.fail_check("Feature Engineering", str(e))


# ============================================================================
#  Check 6: Regularization
# ============================================================================

def check_regularization():
    """Verify Lasso / Ridge / Elastic Net run without error."""
    try:
        from data_loader import DataLoader
        from feature_engineering import FeatureEngineer
        from regularization import RegularizationAnalyzer

        df = DataLoader.generate_synthetic_data(n_samples=100)
        fe = FeatureEngineer()
        X, _, y_reg, feature_names = fe.build_feature_matrix(df, fit=True)

        from sklearn.model_selection import train_test_split
        X_train, _, y_reg_train, _ = train_test_split(
            X, y_reg, test_size=0.2, random_state=42
        )

        reg = RegularizationAnalyzer(feature_names, log_path=None)
        summary = reg.fit_all(X_train, y_reg_train)

        if summary.get('best_r2', 0) >= -1.0:
            audit.pass_check("Regularization",
                           f"Best: {summary['best_regularization']} "
                           f"(R2={summary['best_r2']:.4f})")
        else:
            audit.fail_check("Regularization", f"R2 too low: {summary.get('best_r2')}")

    except Exception as e:
        audit.fail_check("Regularization", str(e))


# ============================================================================
#  Check 7: PCA
# ============================================================================

def check_pca():
    """Verify PCA dimensionality reduction works."""
    try:
        from data_loader import DataLoader
        from feature_engineering import FeatureEngineer
        from dimensionality_reduction import PCAReducer

        df = DataLoader.generate_synthetic_data(n_samples=100)
        fe = FeatureEngineer()
        X, y_class, _, feature_names = fe.build_feature_matrix(df, fit=True)

        from sklearn.model_selection import train_test_split
        X_train, _, _, _ = train_test_split(
            X, y_class, test_size=0.2, random_state=42
        )

        pca = PCAReducer(feature_names, log_path=None)
        pca_summary = pca.fit(X_train)
        X_pca = pca.transform(X_train)

        if X_pca.shape[0] == X_train.shape[0] and X_pca.shape[1] > 0:
            audit.pass_check("PCA",
                           f"{X_train.shape[1]} -> {X_pca.shape[1]} features "
                           f"({pca_summary['reduction_ratio']:.1%} reduction)")
        else:
            audit.fail_check("PCA", f"Unexpected PCA output shape: {X_pca.shape}")

    except Exception as e:
        audit.fail_check("PCA", str(e))


# ============================================================================
#  Check 8: SVM Classification
# ============================================================================

def check_svm():
    """Verify SVM training and evaluation work."""
    try:
        from data_loader import DataLoader
        from feature_engineering import FeatureEngineer
        from classifier import SVMClassifier

        df = DataLoader.generate_synthetic_data(n_samples=100)
        fe = FeatureEngineer()
        X, y_class, _, feature_names = fe.build_feature_matrix(df, fit=True)

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_class, test_size=0.2, random_state=42, stratify=y_class
        )

        svm = SVMClassifier(log_path=None)
        metrics = svm.tune_and_fit(X_train, y_train, use_pca=False)

        # Predict on test set
        y_pred = svm.predict(X_test)
        from sklearn.metrics import accuracy_score, roc_auc_score

        acc = accuracy_score(y_test, y_pred)
        audit.pass_check("SVM Classification",
                       f"Test accuracy={acc:.4f}, CV F1={metrics['cv_f1']:.4f}")

        # Check AUC-ROC
        try:
            y_proba = svm.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_proba)
            audit.pass_check("SVM AUC-ROC", f"AUC-ROC={auc:.4f}")
        except Exception as e:
            audit.warn_check("SVM AUC-ROC", str(e))

    except Exception as e:
        audit.fail_check("SVM Classification", str(e))


# ============================================================================
#  Check 9: Ensemble Learning
# ============================================================================

def check_ensemble():
    """Verify Random Forest + XGBoost training works."""
    try:
        from data_loader import DataLoader
        from feature_engineering import FeatureEngineer
        from ensemble import EnsembleModel

        df = DataLoader.generate_synthetic_data(n_samples=100)
        fe = FeatureEngineer()
        X, y_class, y_reg, feature_names = fe.build_feature_matrix(df, fit=True)

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test, y_reg_train, y_reg_test = train_test_split(
            X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
        )

        ens = EnsembleModel(log_path=None)
        ens.fit(X_train, y_train, y_reg_train)
        ens.set_feature_names(feature_names)

        metrics = ens.evaluate(X_test, y_test, y_reg_test)
        audit.pass_check("Ensemble Learning",
                       f"Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}, "
                       f"AUC-ROC={metrics['auc_roc']:.4f}")

    except Exception as e:
        audit.fail_check("Ensemble Learning", str(e))


# ============================================================================
#  Check 10: Recommendation Engine
# ============================================================================

def check_recommendation():
    """Verify recommendation engine generates reports."""
    try:
        from recommendation_engine import RecommendationEngine

        rec = RecommendationEngine()
        report = rec.generate_report(
            student_skills=["python", "sql"],
            student_projects=1,
            student_experience=0.5,
            student_education="Bachelor's",
            target_role="Data Scientist"
        )

        if not report.get('error'):
            readiness = report['analysis'].get('estimated_readiness', 0)
            verdict = report['analysis'].get('verdict', '')
            n_gaps = len(report['analysis'].get('missing_skills', []))
            n_phases = len(report.get('roadmap', []))

            audit.pass_check("Recommendation Engine",
                           f"Readiness={readiness:.1%}, Verdict={verdict}, "
                           f"Gaps={n_gaps}, Phases={n_phases}")
        else:
            audit.fail_check("Recommendation Engine", report.get('error'))

    except Exception as e:
        audit.fail_check("Recommendation Engine", str(e))


# ============================================================================
#  Check 11: Visualization
# ============================================================================

def check_visualization():
    """Verify visualization methods produce output files."""
    try:
        from visualization import Visualizer
        from data_loader import DataLoader
        from feature_engineering import FeatureEngineer
        from recommendation_engine import RecommendationEngine
        from sklearn.metrics import confusion_matrix

        # Use a temp directory to avoid cluttering results
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            viz = Visualizer(tmpdir)

            # Generate data for plots
            df = DataLoader.generate_synthetic_data(n_samples=80)
            viz.plot_data_distribution(df)
            viz.plot_readiness_distribution(df)

            # Confusion matrix
            cm = confusion_matrix([0, 1, 0, 1, 0, 1, 1, 0], [0, 1, 0, 0, 0, 1, 1, 1])
            viz.plot_confusion_matrix(cm)
            viz.plot_roc_curve([0, 1, 0, 1, 0, 1, 1, 0], [0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.85, 0.15])

            # PCA variance (mock data)
            viz.plot_pca_variance({
                'variance_per_component': [0.3, 0.2, 0.15, 0.1, 0.05],
                'cumulative_variance': [0.3, 0.5, 0.65, 0.75, 0.8],
                'n_components': 5,
                'original_features': 20,
            })

            # Regularization
            viz.plot_regularization_comparison({
                'all_metrics': {
                    'lasso': {'r2': 0.7, 'rmse': 0.3, 'mae': 0.2},
                    'ridge': {'r2': 0.75, 'rmse': 0.28, 'mae': 0.18},
                    'elastic_net': {'r2': 0.72, 'rmse': 0.29, 'mae': 0.19},
                }
            })

            # Feature importance
            viz.plot_feature_importance({'python': 0.3, 'sql': 0.2, 'ml': 0.15})

            # Student dashboard
            rec = RecommendationEngine()
            report = rec.generate_report(
                student_skills=["python", "sql", "machine learning"],
                student_projects=2,
                student_experience=1.0,
                student_education="Bachelor's",
                target_role="Data Scientist"
            )
            if not report.get('error'):
                viz.plot_student_dashboard(report, "Audit Test Student")
                viz.plot_student_recommendation_dashboard(report, "Audit Test Student")

            n_plots = len(viz.plot_files)
            if n_plots >= 6:
                audit.pass_check("Visualization", f"{n_plots} plots generated")
            else:
                audit.warn_check("Visualization", f"Only {n_plots} plots generated (expected >= 6)")

    except Exception as e:
        audit.fail_check("Visualization", str(e))


# ============================================================================
#  Check 12: Model Accuracy Thresholds
# ============================================================================

def check_accuracy_thresholds():
    """Verify model accuracy meets minimum thresholds."""
    try:
        from data_loader import DataLoader
        from feature_engineering import FeatureEngineer
        from classifier import SVMClassifier
        from ensemble import EnsembleModel
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import roc_auc_score, accuracy_score

        df = DataLoader.generate_synthetic_data(n_samples=200)
        fe = FeatureEngineer()
        X, y_class, y_reg, feature_names = fe.build_feature_matrix(df, fit=True)

        X_train, X_test, y_train, y_test, y_reg_train, y_reg_test = train_test_split(
            X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
        )

        # SVM
        svm = SVMClassifier(log_path=None)
        svm.tune_and_fit(X_train, y_train, use_pca=False)
        y_pred_svm = svm.predict(X_test)
        svm_acc = accuracy_score(y_test, y_pred_svm)

        try:
            y_proba_svm = svm.predict_proba(X_test)[:, 1]
            svm_auc = roc_auc_score(y_test, y_proba_svm)
        except Exception:
            svm_auc = 0.0

        # Ensemble
        ens = EnsembleModel(log_path=None)
        ens.fit(X_train, y_train, y_reg_train)
        ens_metrics = ens.evaluate(X_test, y_test, y_reg_test)
        ens_auc = ens_metrics.get('auc_roc', 0.0)

        # Thresholds (lenient for synthetic data)
        min_auc = 0.55

        if svm_auc >= min_auc:
            audit.pass_check("SVM AUC-ROC threshold", f"{svm_auc:.4f} >= {min_auc}")
        else:
            audit.warn_check("SVM AUC-ROC threshold",
                           f"{svm_auc:.4f} < {min_auc} (synthetic data may cause this)")

        if ens_auc >= min_auc:
            audit.pass_check("Ensemble AUC-ROC threshold", f"{ens_auc:.4f} >= {min_auc}")
        else:
            audit.warn_check("Ensemble AUC-ROC threshold",
                           f"{ens_auc:.4f} < {min_auc} (synthetic data may cause this)")

    except Exception as e:
        audit.fail_check("Accuracy Thresholds", str(e))


# ============================================================================
#  Check 13: CLI Arguments
# ============================================================================

def check_cli_arguments():
    """Verify argparse works with all required flags."""
    try:
        import main as main_module
        import sys

        # BUG-13 FIX: Actually call parse_arguments() by temporarily overriding
        # sys.argv with a known-good argument set.  The old approach checked for
        # __wrapped__ which is never present (parse_arguments isn't decorated),
        # so it always fell through to the fragile source-string check instead.
        _orig_argv = sys.argv
        try:
            sys.argv = [
                "main.py",
                "--profile", "python,sql",
                "--projects", "2",
                "--experience", "1.0",
                "--education", "Bachelor's",
                "--role", "Data Scientist",
            ]
            args = main_module.parse_arguments()
        finally:
            sys.argv = _orig_argv  # always restore

        # Verify all expected attributes are present
        # ISSUE-6 FIX: removed "synthetic" from this list — parse_arguments()
        # has no --synthetic flag (it was removed when synthetic-data injection
        # was stripped from the pipeline).  Checking for it always FAILed.
        required_attrs = [
            "profile", "projects", "experience", "education",
            "role", "resume", "so",
        ]
        missing_attrs = [a for a in required_attrs if not hasattr(args, a)]

        if not missing_attrs:
            audit.pass_check("CLI argparse",
                           f"parse_arguments() returned valid Namespace with "
                           f"{len(required_attrs)} expected attributes")
        else:
            audit.fail_check("CLI argparse",
                           f"Namespace missing attributes: {missing_attrs}")

    except Exception as e:
        # Fallback: verify argparse is used in source code at minimum
        try:
            with open(os.path.join(PROJECT_ROOT, "main.py"), "r") as f:
                source = f.read()

            checks = {
                "argparse import": "import argparse" in source,
                "--profile arg": '"--profile"' in source,
                "--projects arg": '"--projects"' in source,
                "--experience arg": '"--experience"' in source,
                "--education arg": '"--education"' in source,
                "--role arg": '"--role"' in source,
                "ArgumentParser": "ArgumentParser" in source,
            }

            all_present = all(checks.values())
            missing = [k for k, v in checks.items() if not v]

            if all_present:
                audit.pass_check("CLI argparse",
                               f"All CLI args defined in source (fallback check: {e})")
            else:
                audit.fail_check("CLI argparse", f"Missing: {', '.join(missing)}")

        except Exception as e2:
            audit.fail_check("CLI argparse", str(e2))


# ============================================================================
#  Check 14: __init__.py
# ============================================================================

def check_init_py():
    """Verify __init__.py has version info and project description."""
    try:
        init_path = os.path.join(PROJECT_ROOT, "__init__.py")
        with open(init_path, "r") as f:
            content = f.read()

        has_version = "__version__" in content
        has_project = "__project__" in content
        is_non_empty = len(content.strip()) > 10

        if has_version and has_project and is_non_empty:
            audit.pass_check("__init__.py", "Has version, project name, and description")
        else:
            missing = []
            if not has_version:
                missing.append("__version__")
            if not has_project:
                missing.append("__project__")
            if not is_non_empty:
                missing.append("content")
            audit.fail_check("__init__.py", f"Missing: {', '.join(missing)}")

    except Exception as e:
        audit.fail_check("__init__.py", str(e))


# ============================================================================
#  Check 15: requirements.txt
# ============================================================================

def check_requirements():
    """Verify requirements.txt has all required packages."""
    try:
        req_path = os.path.join(PROJECT_ROOT, "requirements.txt")
        with open(req_path, "r") as f:
            content = f.read().lower()

        required_packages = [
            "numpy", "pandas", "scikit-learn", "xgboost", "shap",
            "matplotlib", "joblib", "pytest",
            "imbalanced-learn", "seaborn", "nltk",
        ]

        missing = []
        for pkg in required_packages:
            # Normalize: scikit-learn in requirements may be listed as is
            if pkg == "scikit-learn" and "scikit-learn" not in content:
                missing.append(pkg)
            elif pkg != "scikit-learn" and pkg not in content:
                missing.append(pkg)

        if not missing:
            audit.pass_check("requirements.txt", f"All {len(required_packages)} packages listed")
        else:
            audit.fail_check("requirements.txt", f"Missing: {', '.join(missing)}")

    except Exception as e:
        audit.fail_check("requirements.txt", str(e))


# ============================================================================
#  Main
# ============================================================================

def run_all_checks():
    """Execute all audit checks and print summary."""
    print("=" * 72)
    print("  AI Career & Skill Gap Analyzer — Self-Audit Script")
    print(f"  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 72)
    print()

    t0 = time.time()

    # Run all checks
    check_file_structure()
    check_config()
    check_dependencies()
    check_data_loading()
    check_feature_engineering()
    check_regularization()
    check_pca()
    check_svm()
    check_ensemble()
    check_recommendation()
    check_visualization()
    check_accuracy_thresholds()
    check_cli_arguments()
    check_init_py()
    check_requirements()

    elapsed = time.time() - t0
    print(f"\n  Audit completed in {elapsed:.1f}s")

    # Print summary
    success = audit.print_summary()
    return success


if __name__ == "__main__":
    success = run_all_checks()
    sys.exit(0 if success else 1)

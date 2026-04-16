#!/usr/bin/env python3
"""
main.py — Full ML Pipeline for AI Career & Skill Gap Analyzer v2.2.0
====================================================================

A complete, end-to-end Machine Learning pipeline that analyzes career readiness,
identifies skill gaps, and generates personalized learning roadmaps for
technology professionals.  Uses real-world datasets and 6 rigorous ML steps.

Pipeline Steps
--------------
1.  Data Loading — Load resume CSV + Stack Overflow survey (real data only)
2.  Feature Engineering — TF-IDF, skill groups, derived features, scaling
3.  Regularization — Lasso / Ridge / Elastic Net with cross-validation
4.  PCA Dimensionality Reduction — Automated + manual linear-algebra PCA
5.  SVM Classification — Grid-search tuned SVM with probability calibration
6.  Ensemble Learning — Random Forest + XGBoost with bias-variance analysis
7.  SHAP Explanation — ML-driven skill importance via SHAP values
8.  Recommendation Engine — Personalized skill gap analysis & learning roadmaps
9.  Visualization — Publication-quality plots and student dashboards

Datasets
--------
Place CSV files in the ``data/`` folder:

*  Resume Dataset (Kaggle)
   https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
   Save as: ``data/resume_dataset.csv``

*  Stack Overflow Developer Survey 2024 (Kaggle)
   https://www.kaggle.com/datasets/stackoverflow/stack-overflow-developer-survey-2024
   Save as: ``data/stack_overflow_survey.csv``

Usage Examples (CLI Modes)
--------------------------
1. Full pipeline (auto-detects datasets in data/):
   python main.py

2. Student profile analysis:
   python main.py --profile "python,sql,ml" --projects 3 --experience 1.5 \
       --education "Bachelor's" --role "Data Scientist"

3. Custom dataset paths:
   python main.py --resume /path/to/resumes.csv --so /path/to/so_survey.csv
"""

import warnings
# ISSUE-24 FIX: replaced blanket warnings.filterwarnings("ignore") with
# targeted suppressions for known benign warning categories only.
# Suppressing ALL warnings hides convergence warnings from SVM/SGD,
# deprecation warnings from dependencies, and other useful diagnostics.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*n_jobs.*")    # joblib parallelism
warnings.filterwarnings("ignore", message=".*lbfgs.*")     # calibration solver
warnings.filterwarnings("ignore", message=".*XGBoost.*")
warnings.filterwarnings("ignore", message=".*use_label_encoder.*")

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
# ISSUE-21 FIX: sklearn metrics imported at module level (not inline inside step functions).
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix as sk_cm,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ISSUE-17 FIX: Replaced wildcard `from config import *` with explicit imports.
# Wildcard imports pollute the namespace and hide what's actually needed.
# The 9 names below are the complete set used by main.py (verified via AST scan).
from config import (
    ALL_SKILLS,
    COMBINED_TRAINING_DATA_PATH,
    DATA_DIR,
    DOWNLOAD_DIR,
    GENERAL_CONFIG,
    LOGS_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    RESUME_DATASET_PATH,
    STACKOVERFLOW_DATASET_PATH,
)
from utils import log, print_section_header, setup_logging, save_results

# Step modules
from data_loader import DataLoader
from feature_engineering import FeatureEngineer, enrich_dataframe_with_extracted_skills
from regularization import RegularizationAnalyzer
from dimensionality_reduction import PCAReducer
from classifier import SVMClassifier
from ensemble import EnsembleModel, DecisionTreeRegularizer
from recommendation_engine import RecommendationEngine
from shap_explainer import SkillShapExplainer
from loss_functions import LossFunctions
from bias_variance import BiasVarianceAnalyzer
from visualization import Visualizer


def parse_arguments():
    """Parse command-line arguments for flexible pipeline execution.

    Returns
    -------
    argparse.Namespace
        Parsed arguments with at least 5 fields:
        profile, projects, experience, education, role, resume, so.
    """
    parser = argparse.ArgumentParser(
        description="AI Career & Skill Gap Analyzer — Full ML Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --profile "python,sql,ml" --projects 3 --experience 1.5 \
      --education "Bachelor's" --role "Data Scientist"
  python main.py --resume /path/to/resumes.csv --so /path/to/so_survey.csv
        """,
    )

    # ── Student profile arguments (minimum 5) ──
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help='Comma-separated skill list, e.g. "python,sql,ml"',
    )
    parser.add_argument(
        "--projects",
        type=int,
        default=None,
        help="Number of projects as integer, e.g. 3",
    )
    parser.add_argument(
        "--experience",
        type=float,
        default=None,
        help="Years of experience as float, e.g. 1.5",
    )
    parser.add_argument(
        "--education",
        type=str,
        default=None,
        help='Degree level as string, e.g. "Bachelor\'s", "Master\'s", "PhD"',
    )
    parser.add_argument(
        "--role",
        type=str,
        default=None,
        help="Target job role, e.g. Data Scientist, Web Developer",
    )

    # ── Dataset path flags ──
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to custom resume CSV file (overrides config.py path)",
    )
    parser.add_argument(
        "--so",
        type=str,
        default=None,
        help="Path to custom Stack Overflow survey CSV file (overrides config.py path)",
    )

    return parser.parse_args()


def run_single_student_report(args, rec_engine, viz):
    """Run a single student report using CLI-provided profile.

    Parameters
    ----------
    args : argparse.Namespace
        Must contain: profile, projects, experience, education, role.
    rec_engine : RecommendationEngine
        Fully configured recommendation engine.
    viz : Visualizer
        Visualizer instance for generating dashboard plots.

    Returns
    -------
    dict or None
        Report dict if successful, None otherwise.
    """
    if not args.profile:
        return None

    skills = [s.strip().lower() for s in args.profile.split(",") if s.strip()]
    projects = args.projects or 0
    experience = args.experience or 0.0
    education = args.education or "Bachelor's"
    role = args.role or None

    if not skills:
        print("  WARNING: --profile provided but no skills parsed. Skipping student report.")
        return None

    report = rec_engine.generate_report(
        student_skills=skills,
        student_projects=projects,
        student_experience=experience,
        student_education=education,
        target_role=role,
    )

    if not report.get("error"):
        rec_engine.print_report(report)
        student_label = f"CLI Student - {report['analysis'].get('target_role', 'Unknown')}"
        viz.plot_student_dashboard(report, student_label)
        viz.plot_student_recommendation_dashboard(report, student_label)

    return report


def main():
    """Execute the full pipeline."""
    t_start = time.time()

    # ─── Parse CLI arguments ──────────────────────────────────────────────
    args = parse_arguments()

    # ─── Setup ────────────────────────────────────────────────────────────
    log_path = setup_logging("pipeline_run")
    def _log(msg):
        log(log_path, msg)

    _log("=" * 72)
    _log("  AI Career & Skill Gap Analyzer v2.2.0 — Full ML Pipeline")
    _log(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    _log("=" * 72)

    # Log CLI arguments
    if args.profile:
        _log(f"  CLI: profile={args.profile}, projects={args.projects}, "
             f"experience={args.experience}, education={args.education}, role={args.role}")
    if args.resume:
        _log(f"  CLI: --resume={args.resume}")
    if args.so:
        _log(f"  CLI: --so={args.so}")

    # Create all required directories
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    # Resolve dataset paths (CLI overrides config)
    resume_path = args.resume if args.resume else RESUME_DATASET_PATH
    so_path = args.so if args.so else STACKOVERFLOW_DATASET_PATH

    viz = Visualizer(RESULTS_DIR)
    results = {}

    # =====================================================================
    # STEP 1: Data Loading
    # =====================================================================
    print_section_header("STEP 1: Data Loading")

    # ── FAST PATH: load pre-built combined dataset ────────────────────────
    # combined_training_data.csv was created by create_combined_dataset.py
    # It already contains all 4 sources merged + preprocessed.
    # Skips the 45-second SO preprocessing step on every run.
    if os.path.exists(COMBINED_TRAINING_DATA_PATH):
        _log("[STEP 1] Using pre-built combined_training_data.csv (fast path)")
        df = pd.read_csv(COMBINED_TRAINING_DATA_PATH)

        # Ensure all skill columns present
        for skill in ALL_SKILLS:
            if skill not in df.columns:
                df[skill] = 0

        # Ensure standard columns
        for col, default in [
            ('readiness_score', 0.0), ('is_job_ready', 0),
            ('experience_years', 0.0), ('project_count', 0),
            ('education', 'Unknown'), ('category', 'Unknown'),
            ('salary', 0.0), ('resume_text', ''),
        ]:
            if col not in df.columns:
                df[col] = default

        # Fill NaN
        df['readiness_score']  = df['readiness_score'].fillna(0.0)
        df['is_job_ready']     = df['is_job_ready'].fillna(0).astype(int)
        df['experience_years'] = df['experience_years'].fillna(0.0)
        df['project_count']    = df['project_count'].fillna(0).astype(int)
        df['education']        = df['education'].fillna('Unknown')
        df['category']         = df['category'].fillna('Unknown')
        df['resume_text']      = df['resume_text'].fillna('')
        df['salary']           = df['salary'].fillna(0.0)
        for skill in ALL_SKILLS:
            df[skill] = df[skill].fillna(0).astype(int)

        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        _log(f"[STEP 1] Loaded combined dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
        _log(f"[STEP 1] Sources: {df['source'].value_counts().to_dict()}")

    # ── FALLBACK: build from raw files if combined CSV not found ──────────
    else:
        _log("[STEP 1] combined_training_data.csv not found — loading raw sources")
        _log("[STEP 1] TIP: Run create_combined_dataset.py once to build the fast-path cache")

        frames = []

        # Resume dataset
        try:
            raw_resume = DataLoader.load_resume_dataset(resume_path)
            _log(f"[STEP 1] Loaded {len(raw_resume)} resumes")
            if len(raw_resume) > 0:
                resume_df = DataLoader.preprocess_resume_dataset(raw_resume)
                frames.append(resume_df)
        except FileNotFoundError:
            _log("[STEP 1] WARNING: resume_dataset.csv not found")
        except Exception as e:
            _log(f"[STEP 1] ERROR loading resume dataset: {e}")

        # Stack Overflow survey
        try:
            raw_so = DataLoader.load_stackoverflow_dataset(so_path)
            _log(f"[STEP 1] Loaded {len(raw_so)} SO survey rows")
            if len(raw_so) > 0:
                so_df = DataLoader.preprocess_stackoverflow_dataset(raw_so)
                frames.append(so_df)
        except FileNotFoundError:
            _log("[STEP 1] WARNING: stack_overflow_survey.csv not found")
        except Exception as e:
            _log(f"[STEP 1] ERROR loading SO dataset: {e}")

        # Hiring ground truth (real Y)
        try:
            from hiring_data_loader import load_hiring_ground_truth
            hiring_raw = load_hiring_ground_truth()
            if hiring_raw is not None and len(hiring_raw) > 0:
                hiring_df = DataLoader._preprocess_hiring_ground_truth(hiring_raw)
                frames.append(hiring_df)
                _log(f"[STEP 1] Hiring ground truth: {len(hiring_df)} rows | REAL Y labels")
        except Exception as e:
            _log(f"[STEP 1] Hiring ground truth skipped: {e}")

        if not frames:
            raise RuntimeError(
                "No data loaded. Run create_combined_dataset.py first, or ensure "
                "stack_overflow_survey.csv exists in the data/ folder."
            )

        df = pd.concat(frames, ignore_index=True, sort=False)
        for skill in ALL_SKILLS:
            if skill not in df.columns:
                df[skill] = 0
        for col in ['readiness_score','is_job_ready','experience_years',
                    'project_count','education','category','salary']:
            if col not in df.columns:
                df[col] = 0 if col != 'salary' else 0.0
        df['readiness_score']  = df['readiness_score'].fillna(0.0)
        df['is_job_ready']     = df['is_job_ready'].fillna(0).astype(int)
        df['experience_years'] = df['experience_years'].fillna(0.0)
        df['project_count']    = df['project_count'].fillna(0).astype(int)
        df['education']        = df['education'].fillna('Unknown')
        df['category']         = df['category'].fillna('Unknown')
        df['salary']           = df['salary'].fillna(0.0)
        for skill in ALL_SKILLS:
            df[skill] = df[skill].fillna(0).astype(int)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    _log(f"[STEP 1] Final dataset: {df.shape[0]:,} samples, {df.shape[1]} columns")
    _log(f"[STEP 1] Class distribution: {df['is_job_ready'].value_counts().to_dict()}")
    _log(f"[STEP 1] Readiness mean={df['readiness_score'].mean():.4f}")

    # Visualization: data distribution
    viz.plot_data_distribution(df)
    viz.plot_readiness_distribution(df)

    results['data'] = {
        'n_samples': len(df),
        'n_features': len([c for c in df.columns if c not in
            ['source','category','resume_text','raw_text_length',
             'readiness_score','is_job_ready','education','salary']]),
        'class_distribution': df['is_job_ready'].value_counts().to_dict(),
        'avg_readiness': round(df['readiness_score'].mean(), 4),
        'sources': df['source'].value_counts().to_dict(),
        'categories': df['category'].value_counts().head(10).to_dict(),
    }



    # ══════════════════════════════════════════════════════════════════════
    # STEP 2: Train/Test Split (must happen BEFORE feature engineering
    # so that imputer/scaler fit ONLY on training rows — no data leakage)
    # ══════════════════════════════════════════════════════════════════════
    print_section_header("STEP 2 & 3: Split then Feature Engineering")
    from sklearn.model_selection import train_test_split as _tts

    # Stratified split of the raw DataFrame before any feature transformation
    y_strat = df['is_job_ready'].values
    df_train, df_test = _tts(
        df,
        test_size=GENERAL_CONFIG['test_size'],
        random_state=GENERAL_CONFIG['random_state'],
        stratify=y_strat,
    )
    df_train = df_train.reset_index(drop=True)
    df_test  = df_test.reset_index(drop=True)
    _log(f"[STEP 2] df split — train: {len(df_train):,}  test: {len(df_test):,}")

    # ── Feature Engineering (BUG-3 FIX) ──────────────────────────────────
    # Imputer and scaler are fitted ONLY on df_train, then applied to df_test.
    # This eliminates imputer data leakage through test-set mean statistics.
    print_section_header("STEP 3: Feature Engineering")
    _log("[STEP 3] Building feature matrix (fit on train, transform test)...")

    fe = FeatureEngineer(log_path=log_path)

    # NLP skill enrichment on raw resume text (train then test)
    if 'resume_text' in df_train.columns:
        df_train = enrich_dataframe_with_extracted_skills(df_train, ALL_SKILLS)
        df_test  = enrich_dataframe_with_extracted_skills(df_test,  ALL_SKILLS)
        _log("[STEP 3] Applied NLP skill extraction to train and test sets")

    # Fit on TRAIN only
    X_train, y_class_train, y_reg_train, feature_names = fe.build_feature_matrix(
        df_train, fit=True
    )
    # Transform TEST using already-fitted imputer/scaler (no leakage)
    X_test, y_class_test, y_reg_test, _ = fe.build_feature_matrix(
        df_test, fit=False
    )

    _log(f"[STEP 3] X_train={X_train.shape}  X_test={X_test.shape}")
    _log(f"[STEP 3] Train class dist: {dict(zip(*np.unique(y_class_train, return_counts=True)))}")
    _log(f"[STEP 3] Test  class dist: {dict(zip(*np.unique(y_class_test,  return_counts=True)))}")
    _log(f"[STEP 3] Feature names ({len(feature_names)}): {feature_names[:10]}...")

    results['feature_engineering'] = {
        'n_features': len(feature_names),
        'X_train_shape': list(X_train.shape),
        'X_test_shape':  list(X_test.shape),
        'feature_names_sample': feature_names[:15],
    }

    results['split'] = {
        'train_size': X_train.shape[0],
        'test_size': X_test.shape[0],
    }

    # ══════════════════════════════════════════════════════════════════════
    # STEP 4: Regularization (Lasso / Ridge / Elastic Net)
    # ══════════════════════════════════════════════════════════════════════════════════
    print_section_header("STEP 4: Regularization Analysis")
    _log("[STEP 4] Running Lasso, Ridge, and Elastic Net...")

    reg_analyzer = RegularizationAnalyzer(feature_names, log_path)
    reg_summary = reg_analyzer.fit_all(X_train, y_reg_train)

    _log(f"[STEP 4] Best regularizer: {reg_summary['best_regularization']} (R2={reg_summary['best_r2']:.4f})")

    viz.plot_regularization_comparison(reg_summary)
    viz.plot_skill_importance(reg_summary['skill_importance'])

    reg_analyzer.save(MODEL_DIR)

    # --- Parameters vs Hyperparameters analysis ---
    _log("[STEP 4] Extracting parameters vs hyperparameters...")
    param_report = reg_analyzer.extract_parameters_vs_hyperparameters()
    _log(f"[STEP 4] Lasso alpha (hyperparameter): {param_report['lasso']['hyperparameters']['alpha']}")
    _log(f"[STEP 4] Lasso nonzero coefficients (parameters): {param_report['lasso']['parameters_learned']['n_nonzero']}")
    _log(f"[STEP 4] Insight: {param_report['key_insight']}")

    # --- Loss Function comparison ---
    _log("[STEP 4] Computing loss function comparison...")
    lf = LossFunctions()
    weights = reg_analyzer.lasso_model.coef_
    intercept = float(reg_analyzer.lasso_model.intercept_)
    actual_alpha = float(reg_analyzer.lasso_model.alpha_)
    # BUG FIX: include intercept in predictions; use the actual CV-selected alpha
    # (old code did X_train @ weights without intercept and used default alpha=0.01)
    y_pred_lasso = (X_train @ weights) + intercept
    loss_report = lf.compare_all(y_reg_train, y_pred_lasso, weights, alpha=actual_alpha)
    _log(f"[STEP 4] Loss Function Comparison: {loss_report}")

    results['regularization'] = {
        'best_model': reg_summary['best_regularization'],
        'best_r2': reg_summary['best_r2'],
        'lasso_r2': reg_summary['all_metrics']['lasso']['r2'],
        'ridge_r2': reg_summary['all_metrics']['ridge']['r2'],
        'elastic_net_r2': reg_summary['all_metrics']['elastic_net']['r2'],
        'lasso_zeroed': len(reg_summary['lasso_zeroed_features']),
        'top_5_skills': list(reg_summary['skill_importance'].keys())[:5],
        'loss_comparison': loss_report,
        'parameters_vs_hyperparameters': param_report,
    }

    # ══════════════════════════════════════════════════════════════════════
    # STEP 5: PCA Dimensionality Reduction
    # ══════════════════════════════════════════════════════════════════════
    print_section_header("STEP 5: PCA Dimensionality Reduction")
    _log("[STEP 5] Applying PCA...")

    pca_reducer = PCAReducer(feature_names, log_path)
    pca_summary = pca_reducer.fit(X_train)
    X_train_pca = pca_reducer.transform(X_train)
    X_test_pca = pca_reducer.transform(X_test)

    _log(f"[STEP 5] PCA: {X_train.shape[1]} -> {X_train_pca.shape[1]} features "
         f"({pca_summary['reduction_ratio']:.1%} reduction)")

    viz.plot_pca_variance(pca_summary)

    pca_reducer.save(MODEL_DIR)

    # --- Manual PCA from scratch (linear algebra) ---
    _log("[STEP 5] Running manual PCA from scratch (linear algebra + dot product)...")
    manual_result = pca_reducer.manual_pca_with_linear_algebra(X_train, n_components=3)
    _log(f"[STEP 5] Manual PCA via dot product:")
    _log(f"  Covariance matrix: {manual_result['covariance_matrix_shape']}")
    _log(f"  Top eigenvalues:   {manual_result['top_eigenvalues']}")
    _log(f"  Variance captured: {manual_result['total_variance_captured']:.1%}")

    results['pca'] = {
        'original_features': pca_summary['original_features'],
        'n_components': pca_summary['n_components'],
        'reduction_ratio': pca_summary['reduction_ratio'],
        'total_variance_explained': pca_summary['total_variance_explained'],
        'manual_pca': {
            'covariance_matrix_shape': manual_result['covariance_matrix_shape'],
            'top_eigenvalues': manual_result['top_eigenvalues'],
            'total_variance_captured': manual_result['total_variance_captured'],
        },
    }

    # ══════════════════════════════════════════════════════════════════════
    # STEP 6: SVM Classification
    # ══════════════════════════════════════════════════════════════════════
    print_section_header("STEP 6: SVM Classification")
    _log("[STEP 6] Training SVM with Grid Search...")

    svm_clf = SVMClassifier(log_path)
    svm_metrics = svm_clf.tune_and_fit(X_train_pca, y_class_train, use_pca=True)

    # SVM evaluation on test set (original, non-oversampled test data)
    y_pred_svm = svm_clf.predict(X_test_pca)
    # ISSUE-21 FIX: metrics already imported at module top-level — no inline import needed.
    svm_test_acc = accuracy_score(y_class_test, y_pred_svm)
    svm_test_f1 = f1_score(y_class_test, y_pred_svm, average='weighted')
    svm_test_prec = precision_score(y_class_test, y_pred_svm, average='weighted')
    svm_test_rec = recall_score(y_class_test, y_pred_svm, average='weighted')

    # Compute AUC-ROC on test set — compute once, reuse for ROC curve
    svm_test_auc = 0.0
    y_proba_svm = None   # ISSUE-29 FIX: cache result to avoid calling predict_proba twice
    try:
        y_proba_svm = svm_clf.predict_proba(X_test_pca)[:, 1]
        svm_test_auc = roc_auc_score(y_class_test, y_proba_svm)
        _log(f"[STEP 6] SVM Test AUC-ROC: {svm_test_auc:.4f}")
    except Exception as e:
        _log(f"[STEP 6] Could not compute AUC-ROC: {e}")

    _log(f"[STEP 6] SVM Test: acc={svm_test_acc:.4f}, f1={svm_test_f1:.4f}, prec={svm_test_prec:.4f}, rec={svm_test_rec:.4f}")

    # Confusion matrix — sk_cm already imported at module top-level
    cm = sk_cm(y_class_test, y_pred_svm)
    viz.plot_confusion_matrix(cm)

    # ROC curve — reuse the already-computed y_proba_svm (ISSUE-29 FIX: no second call)
    try:
        if y_proba_svm is not None:
            viz.plot_roc_curve(y_class_test, y_proba_svm)
        else:
            _log("[STEP 6] Skipping ROC curve plot (no probability scores available)")
    except Exception as roc_err:
        _log(f"[STEP 6] Could not generate ROC curve: {roc_err}")

    svm_clf.save(MODEL_DIR)

    # --- Hinge loss (SVM's actual loss function) ---
    _log("[STEP 6] Computing SVM hinge loss on test set...")
    try:
        # ISSUE-7 FIX: svm_clf.model is the raw SVC (best_estimator_ from GridSearch).
        # svm_clf.predict() uses model.predict() (raw SVC) but predict_proba() uses
        # the calibrated_model.  This is inconsistent — calibrated probabilities may
        # not align with raw SVC class predictions at the default 0.5 threshold.
        # RESOLUTION: predict() now routes through calibrated_model when available
        # (see classifier.py predict() method) so both paths use the same model.
        # For hinge loss we need decision_function() which is only on the raw SVC.
        decision_scores = svm_clf.model.decision_function(X_test_pca)
        hinge = lf.hinge_loss(y_class_test, decision_scores)
        _log(f"[STEP 6] SVM Hinge Loss (test): {hinge:.6f}")
    except Exception as e:
        _log(f"[STEP 6] Could not compute hinge loss: {e}")

    results['svm'] = {
        'best_params': svm_metrics['best_params'],
        'cv_f1': svm_metrics['cv_f1'],           # cross-validated (real)
        'train_accuracy': svm_metrics['train_accuracy'],  # TRAINING SET (optimistic)
        'train_f1': svm_metrics['train_f1'],              # TRAINING SET (optimistic)
        'train_auc_roc': svm_metrics['train_auc_roc'],    # TRAINING SET (optimistic)
        'test_accuracy': svm_test_acc,            # HELD-OUT TEST (true performance)
        'test_f1': svm_test_f1,
        'test_precision': svm_test_prec,
        'test_recall': svm_test_rec,
        'test_auc_roc': svm_test_auc,
        'confusion_matrix': cm.tolist(),
    }

    # ══════════════════════════════════════════════════════════════════════
    # STEP 7: Ensemble Learning (RF + XGBoost)
    # ══════════════════════════════════════════════════════════════════════
    print_section_header("STEP 7: Ensemble Learning (Random Forest + XGBoost)")
    _log("[STEP 7] Training ensemble models...")

    ensemble = EnsembleModel(log_path=log_path)
    ensemble.fit(X_train, y_class_train, y_reg_train)
    ensemble.set_feature_names(feature_names)

    # Test evaluation
    ens_test_metrics = ensemble.evaluate(X_test, y_class_test, y_reg_test)

    _log(f"[STEP 7] Ensemble Test: acc={ens_test_metrics['accuracy']:.4f}, f1={ens_test_metrics['f1']:.4f}")

    viz.plot_model_comparison(
        {'accuracy': svm_test_acc, 'f1': svm_test_f1, 'precision': svm_test_prec, 'recall': svm_test_rec},
        ens_test_metrics
    )

    viz.plot_feature_importance(ensemble.get_feature_importance_summary(top_n=20))

    if ensemble.rf_cv_scores is not None and ensemble.xgb_cv_scores is not None:
        viz.plot_ensemble_learning_curves(ensemble.rf_cv_scores, ensemble.xgb_cv_scores)

    ensemble.save(MODEL_DIR)

    # --- Decision Tree Regularization comparison ---
    _log("[STEP 7] Running Decision Tree regularization comparison...")
    dt_reg = DecisionTreeRegularizer(X_train, y_class_train)
    dt_results = dt_reg.compare_regularization_levels()
    for r in dt_results:
        _log(f"[STEP 7] DT {r['config']:<35} leaves={r['n_leaves']:<6} "
             f"train={r['train_acc']} val={r['val_acc']} gap={r['overfit_gap']}")

    # --- Bias-Variance Tradeoff ---
    _log("[STEP 7] Running Bias-Variance tradeoff analysis...")
    bv = BiasVarianceAnalyzer(X_train, y_class_train)
    bv.run()
    bv.summary()
    bv.plot(save_path=os.path.join(RESULTS_DIR, "bias_variance_tradeoff.png"))
    _log("[STEP 7] Bias-variance plot saved to results/bias_variance_tradeoff.png")

    results['ensemble'] = {
        'test_accuracy': ens_test_metrics['accuracy'],
        'test_f1': ens_test_metrics['f1'],
        'test_precision': ens_test_metrics['precision'],
        'test_recall': ens_test_metrics['recall'],
        'test_auc_roc': ens_test_metrics['auc_roc'],
        'test_rmse': ens_test_metrics['rmse'],
        'test_r2': ens_test_metrics['r2'],
        'rf_cv_mean': float(ensemble.rf_cv_scores.mean()) if ensemble.rf_cv_scores is not None else None,
        'xgb_cv_mean': float(ensemble.xgb_cv_scores.mean()) if ensemble.xgb_cv_scores is not None else None,
        'dt_regularization': dt_results,
    }

    # ══════════════════════════════════════════════════════════════════════
    # STEP 8: SHAP Explanation + Recommendation Engine
    # ══════════════════════════════════════════════════════════════════════
    print_section_header("STEP 8: SHAP Explanation + Recommendation Engine")
    _log("[STEP 8] Setting up SHAP explainer and recommendation engine...")

    rec_engine = RecommendationEngine(log_path=log_path)
    rec_engine.set_feature_importance(ensemble.get_feature_importance_summary())
    rec_engine.set_skill_importance(reg_summary['skill_importance'])
    rec_engine.set_feature_engineer(fe)  # Enable SHAP skill impact analysis

    # Attach SHAP explainer to recommendation engine
    if ensemble.rf_classifier is not None:
        shap_exp = SkillShapExplainer(ensemble.rf_classifier, feature_names)
        rec_engine.set_shap_explainer(shap_exp)
        _log("[STEP 8] SHAP explainer attached to recommendation engine")

    # Generate reports for sample students
    _log("[STEP 8] Generating sample student reports...")

    # Student 1: Weak profile
    report1 = rec_engine.generate_report(
        student_skills=["python", "sql"],
        student_projects=1,
        student_experience=0.5,
        student_education="Bachelor's",
        target_role="Data Scientist"
    )
    rec_engine.print_report(report1)
    viz.plot_student_dashboard(report1, "Alice Johnson - Data Scientist")
    viz.plot_student_recommendation_dashboard(report1, "Alice Johnson - Data Scientist")

    # Student 2: Strong profile
    report2 = rec_engine.generate_report(
        student_skills=["python", "sql", "machine learning", "tensorflow", "statistics",
                       "pandas", "numpy", "deep learning", "data visualization", "r",
                       "scikit-learn", "keras", "tableau"],
        student_projects=8,
        student_experience=4.0,
        student_education="Master's",
        target_role="Data Scientist"
    )
    rec_engine.print_report(report2)
    viz.plot_student_dashboard(report2, "Bob Smith - Data Scientist")
    viz.plot_student_recommendation_dashboard(report2, "Bob Smith - Data Scientist")

    # Student 3: Web Developer
    report3 = rec_engine.generate_report(
        student_skills=["html", "css", "javascript", "react", "node.js"],
        student_projects=3,
        student_experience=1.0,
        student_education="Bachelor's",
        target_role="Web Developer"
    )
    rec_engine.print_report(report3)
    viz.plot_student_dashboard(report3, "Carol Davis - Web Developer")
    viz.plot_student_recommendation_dashboard(report3, "Carol Davis - Web Developer")

    results['recommendations'] = {
        'student1_readiness': report1['analysis'].get('estimated_readiness', 0),
        'student2_readiness': report2['analysis'].get('estimated_readiness', 0),
        'student3_readiness': report3['analysis'].get('estimated_readiness', 0),
        'student1_verdict': report1['analysis'].get('verdict', ''),
        'student2_verdict': report2['analysis'].get('verdict', ''),
        'student3_verdict': report3['analysis'].get('verdict', ''),
    }

    # ── CLI Student Report (if --profile is provided) ──
    if args.profile:
        print_section_header("CLI Student Profile Analysis")
        cli_report = run_single_student_report(args, rec_engine, viz)
        if cli_report and not cli_report.get('error'):
            results['cli_student'] = {
                'readiness': cli_report['analysis'].get('estimated_readiness', 0),
                'verdict': cli_report['analysis'].get('verdict', ''),
            }

    # ══════════════════════════════════════════════════════════════════════
    # FINAL: Save results and summary
    # ══════════════════════════════════════════════════════════════════════
    elapsed = time.time() - t_start

    print_section_header("PIPELINE COMPLETE — Summary")
    print(f"\n  Total runtime: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"\n  Dataset: {results['data']['n_samples']} samples")
    print(f"  Features: {results['feature_engineering']['n_features']}")
    print(f"  PCA: {results['pca']['original_features']} -> {results['pca']['n_components']} components")
    print(f"  Manual PCA variance captured: {results['pca']['manual_pca']['total_variance_captured']:.1%}")
    print(f"  SVM Test Accuracy: {results['svm']['test_accuracy']:.4f}")
    print(f"  SVM Test F1: {results['svm']['test_f1']:.4f}")
    print(f"  SVM Test AUC-ROC: {results['svm']['test_auc_roc']:.4f}")
    print(f"  Ensemble Test Accuracy: {results['ensemble']['test_accuracy']:.4f}")
    print(f"  Ensemble Test F1: {results['ensemble']['test_f1']:.4f}")
    print(f"  Best Regularizer: {results['regularization']['best_model']} (R2={results['regularization']['best_r2']:.4f})")
    print(f"  Loss Functions: {results['regularization']['loss_comparison']}")
    print(f"  Lasso eliminated {results['regularization']['lasso_zeroed']} features")
    print(f"\n  Sample Reports:")
    print(f"    Alice (Data Scientist): {results['recommendations']['student1_verdict']} ({results['recommendations']['student1_readiness']:.1%})")
    print(f"    Bob   (Data Scientist): {results['recommendations']['student2_verdict']} ({results['recommendations']['student2_readiness']:.1%})")
    print(f"    Carol (Web Developer) : {results['recommendations']['student3_verdict']} ({results['recommendations']['student3_readiness']:.1%})")

    # ── Class Distribution Note ──
    class_dist = results['data']['class_distribution']
    total = sum(class_dist.values())
    not_ready_pct = class_dist.get(0, 0) / total * 100 if total > 0 else 0
    ready_pct = class_dist.get(1, 0) / total * 100 if total > 0 else 0

    print(f"\n  {'=' * 60}")
    print(f"  NOTE: Class Distribution & Evaluation Metric Considerations")
    print(f"  {'=' * 60}")
    print(f"  Actual class distribution in this dataset:")
    print(f"    - Not Ready (0): {not_ready_pct:.1f}%  |  Job Ready (1): {ready_pct:.1f}%")

    if abs(not_ready_pct - ready_pct) < 5.0:
        # Near-balanced (within 5%) — the expected case after median/cosine split
        print(f"  Classes are BALANCED (within 5%): accuracy is a valid metric.")
        print(f"  AUC-ROC is still preferred because it evaluates the model's")
        print(f"  ranking ability across ALL classification thresholds, not just")
        print(f"  the default 0.5 cutoff — making it more robust for deployment.")
    else:
        # Genuinely imbalanced — warn accordingly
        majority_pct = max(not_ready_pct, ready_pct)
        print(f"  Classes are IMBALANCED: raw accuracy is misleading.")
        print(f"  A model that always predicts the majority class gets {majority_pct:.0f}%")
        print(f"  accuracy without learning anything useful.")
        print(f"  AUC-ROC is the correct metric: it is insensitive to imbalance")
        print(f"  and evaluates the trade-off between TPR and FPR at all thresholds.")

    print(f"  SVM AUC-ROC:      {results['svm']['test_auc_roc']:.4f}")
    print(f"  Ensemble AUC-ROC: {results['ensemble']['test_auc_roc']:.4f}")
    print(f"  {'=' * 60}")

    print(f"\n  Visualizations saved to: {RESULTS_DIR}")
    print(f"  Plots generated: {len(viz.plot_files)}")

    # Save results
    save_results(results, "pipeline_results", RESULTS_DIR)

    _log(f"\n{'=' * 72}")
    _log(f"  Pipeline completed in {elapsed:.1f}s")
    _log(f"  All results saved to {RESULTS_DIR}")
    _log(f"  All models saved to {MODEL_DIR}")
    _log(f"  Visualizations: {viz.plot_files}")
    _log(f"{'=' * 72}")

    return results


if __name__ == "__main__":
    main()

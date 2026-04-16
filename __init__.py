"""
AI Career & Skill Gap Analyzer v2.2.0
=======================================

A comprehensive, end-to-end Machine Learning pipeline that analyzes career
readiness, identifies skill gaps, and generates personalized learning roadmaps
for technology professionals.

Pipeline Steps (9-Stage ML Workflow):
------------------------------------
1. Data Loading          - Load and preprocess resume CSV + Stack Overflow survey data
2. Feature Engineering   - Build feature matrices with TF-IDF, skill groups, derived features
3. Regularization        - Lasso / Ridge / Elastic Net analysis for feature selection
4. Dimensionality Reduction - PCA with manual linear-algebra implementation
5. SVM Classification    - Grid-search tuned SVM with probability calibration
6. Ensemble Learning     - Random Forest + XGBoost with bias-variance analysis
7. SHAP Explanation      - ML-driven skill importance via SHAP values
8. Recommendation Engine - Personalized skill gap analysis and learning roadmaps
9. Visualization         - Publication-quality plots and student dashboards

Datasets Used:
-------------
1. Resume Dataset (Kaggle)
   https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
   Place as: data/resume_dataset.csv

2. Stack Overflow Developer Survey 2024 (Kaggle)
   https://www.kaggle.com/datasets/stackoverflow/stack-overflow-developer-survey-2024
   Place as: data/stack_overflow_survey.csv

Usage Examples:
--------------
# Full pipeline with default settings (uses real datasets)
python main.py

# Analyze a specific student profile
python main.py --profile "python,sql,ml" --projects 3 --experience 1.5 \\
    --education "Bachelor's" --role "Data Scientist"

# Custom dataset paths
python main.py --resume /path/to/custom_resumes.csv \\
    --so /path/to/custom_so_survey.csv

# Student profile with custom paths
python main.py --profile "javascript,react,node.js" --projects 5 --experience 2.0 \\
    --education "Bachelor's" --role "Web Developer" \\
    --resume data/resume_dataset.csv --so data/stack_overflow_survey.csv

NOTE: This pipeline uses REAL datasets only. Synthetic data is used internally
in unit tests (test_pipeline.py) only — never in the main pipeline run.

Author: AI Career & Skill Gap Analyzer Team
License: MIT
"""

__version__ = "2.2.0"
__project__ = "AI Career & Skill Gap Analyzer"

"""
visualization.py — Comprehensive visualization dashboard for the AI Career & Skill Gap Analyzer.

Generates publication-quality plots for:
  - Data distribution and class balance
  - Readiness score distribution
  - Regularization comparison (Lasso vs Ridge vs Elastic Net)
  - PCA variance explained
  - SVM confusion matrix and ROC curve
  - Ensemble model comparison
  - Feature importance
  - Skill importance
  - Student readiness dashboard (per-student report)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

# ── Cross-platform font setup ─────────────────────────────────────────────
def _setup_fonts():
    """Detect and register fonts for cross-platform compatibility."""
    font_candidates = {
        'SimHei': [
            '/usr/share/fonts/truetype/chinese/SimHei.ttf',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
            '/System/Library/Fonts/STHeiti Light.ttc',
            '/System/Library/Fonts/PingFang.ttc',
            '/Library/Fonts/Arial Unicode.ttf',
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/msyh.ttc',
            'C:/Windows/Fonts/simsun.ttc',
        ],
        'DejaVu Sans': [
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            '/System/Library/Fonts/Helvetica.ttc',
            'C:/Windows/Fonts/arial.ttf',
            'C:/Windows/Fonts/segoeui.ttf',
        ],
    }

    registered = []
    for font_name, paths in font_candidates.items():
        for p in paths:
            try:
                fm.fontManager.addfont(p)
                registered.append(font_name)
                break
            except (OSError, FileNotFoundError):
                continue

    if registered:
        plt.rcParams['font.sans-serif'] = registered + ['DejaVu Sans', 'Arial', 'Helvetica']
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
    plt.rcParams['axes.unicode_minus'] = False

_setup_fonts()

sns.set_style("whitegrid")

from sklearn.metrics import confusion_matrix, roc_curve, auc


class Visualizer:
    """Generate all plots and save them to results directory."""

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.plot_files = []

    def _save_fig(self, fig, name):
        path = os.path.join(self.results_dir, f"{name}.png")
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        self.plot_files.append(path)
        return path

    def plot_data_distribution(self, df):
        """Plot category distribution from the dataset."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Category counts
        if 'category' in df.columns:
            cat_counts = df['category'].value_counts()
            axes[0].barh(range(len(cat_counts)), cat_counts.values, color='steelblue')
            axes[0].set_yticks(range(len(cat_counts)))
            axes[0].set_yticklabels(cat_counts.index, fontsize=8)
            axes[0].set_xlabel('Count')
            axes[0].set_title('Samples per Role Category')
            axes[0].invert_yaxis()

        # Source distribution
        if 'source' in df.columns:
            src_counts = df['source'].value_counts()
            # BUG-12 FIX: palette was hardcoded to exactly 3 colors, causing
            # a ValueError when fewer or more data sources exist.
            # BUG-21 FIX: set_aspect('equal') prevents elliptical pie charts.
            _palette = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99',
                        '#c2c2f0', '#ffb3e6', '#c4e17f', '#f7d794']
            n_src = len(src_counts)
            colors = _palette[:n_src] if n_src <= len(_palette) else _palette * (n_src // len(_palette) + 1)
            axes[1].pie(src_counts.values, labels=src_counts.index, autopct='%1.1f%%',
                       colors=colors[:n_src], startangle=90)
            axes[1].set_aspect('equal')
            axes[1].set_title('Data Source Distribution')

        plt.tight_layout()
        return self._save_fig(fig, 'data_distribution')

    def plot_readiness_distribution(self, df):
        """Plot readiness score distribution and class balance."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Score distribution
        if 'readiness_score' in df.columns:
            axes[0].hist(df['readiness_score'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
            axes[0].axvline(df['readiness_score'].mean(), color='red', linestyle='--', label=f"Mean: {df['readiness_score'].mean():.3f}")
            axes[0].axvline(df['readiness_score'].median(), color='green', linestyle='--', label=f"Median: {df['readiness_score'].median():.3f}")
            axes[0].set_xlabel('Readiness Score')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Readiness Score Distribution')
            axes[0].legend(loc='best')

        # Class balance
        if 'is_job_ready' in df.columns:
            class_counts = df['is_job_ready'].value_counts().sort_index()
            bars = axes[1].bar(['Not Ready (0)', 'Job Ready (1)'], class_counts.values,
                             color=['#ff6b6b', '#51cf66'], edgecolor='black')
            axes[1].set_ylabel('Count')
            axes[1].set_title('Class Distribution: is_job_ready')
            for bar, val in zip(bars, class_counts.values):
                axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                           str(val), ha='center', fontweight='bold')

        plt.tight_layout()
        return self._save_fig(fig, 'readiness_distribution')

    def plot_regularization_comparison(self, reg_summary):
        """Compare Lasso, Ridge, and Elastic Net metrics."""
        metrics = reg_summary.get('all_metrics', {})
        if not metrics:
            return None

        models = list(metrics.keys())
        r2_scores = [metrics[m].get('r2', 0) for m in models]
        rmse_scores = [metrics[m].get('rmse', 0) for m in models]
        mae_scores = [metrics[m].get('mae', 0) for m in models]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        x = range(len(models))
        colors = ['#ff6b6b', '#4ecdc4', '#45b7d1']

        axes[0].bar(models, r2_scores, color=colors)
        axes[0].set_title('R-squared (higher is better)')
        axes[0].set_ylabel('R-squared')

        axes[1].bar(models, rmse_scores, color=colors)
        axes[1].set_title('RMSE (lower is better)')
        axes[1].set_ylabel('RMSE')

        axes[2].bar(models, mae_scores, color=colors)
        axes[2].set_title('MAE (lower is better)')
        axes[2].set_ylabel('MAE')

        for ax in axes:
            for label in ax.get_xticklabels():
                label.set_rotation(15)
                label.set_ha('right')

        fig.suptitle('Regularization Model Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return self._save_fig(fig, 'regularization_comparison')

    def plot_pca_variance(self, pca_summary):
        """Plot explained variance ratio per principal component."""
        var_ratio = pca_summary.get('variance_per_component', [])
        cum_var = pca_summary.get('cumulative_variance', [])
        if not var_ratio:
            return None

        n = pca_summary.get('n_components', len(var_ratio))
        original = pca_summary.get('original_features', '?')

        fig, ax = plt.subplots(figsize=(12, 5))
        x = range(1, len(var_ratio) + 1)

        ax.bar(x, var_ratio, alpha=0.6, color='steelblue', label='Individual Variance')
        ax.plot(x, cum_var, 'ro-', linewidth=2, markersize=5, label='Cumulative Variance')
        ax.axhline(y=0.95, color='green', linestyle='--', alpha=0.7, label='95% Threshold')

        ax.set_xlabel('Principal Component')
        ax.set_ylabel('Explained Variance Ratio')
        ax.set_title(f'PCA Variance Explained: {original} features -> {n} components')
        ax.legend(loc='best')
        ax.set_xlim(0.5, len(var_ratio) + 0.5)

        plt.tight_layout()
        return self._save_fig(fig, 'pca_variance')

    def plot_confusion_matrix(self, cm, title='SVM Confusion Matrix'):
        """Plot confusion matrix as seaborn heatmap with annotations."""
        fig, ax = plt.subplots(figsize=(8, 6))
        classes = ['Not Ready', 'Job Ready']
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes, yticklabels=classes,
            ax=ax, linewidths=0.5, linecolor='gray',
            cbar_kws={'label': 'Count'}
        )
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return self._save_fig(fig, 'confusion_matrix_svm')

    def plot_roc_curve(self, y_true, y_scores, title='SVM ROC Curve'):
        """Plot ROC curve with AUC score."""
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc_val = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2,
               label=f'ROC curve (AUC = {roc_auc_val:.4f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title)
        ax.legend(loc='lower right')

        plt.tight_layout()
        return self._save_fig(fig, 'roc_curve_svm')

    def plot_model_comparison(self, svm_metrics, ensemble_metrics):
        """Compare SVM vs Ensemble metrics side by side.

        NOTE (FIX MED-4): SVM operates on PCA-reduced features; Ensemble
        operates on the full feature matrix.  The comparison is valid as a
        performance benchmark but the two models see different representations.
        This is intentional — tree models do not benefit from PCA and may
        lose interpretability when applied to PCA-compressed features.
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        metrics_to_plot = ['accuracy', 'f1', 'precision', 'recall']
        titles = ['Accuracy', 'F1 Score', 'Precision', 'Recall']

        for idx, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
            ax = axes[idx // 2][idx % 2]
            svm_val = svm_metrics.get(metric, 0)
            ens_val = ensemble_metrics.get(metric, 0)

            bars = ax.bar(['SVM', 'Ensemble\n(RF + XGB)'], [svm_val, ens_val],
                         color=['#4ecdc4', '#ff6b6b'], edgecolor='black')
            ax.set_title(title)
            ax.set_ylim(0, 1.1)
            for bar, val in zip(bars, [svm_val, ens_val]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{val:.4f}', ha='center', fontweight='bold')

        fig.suptitle(
            'Model Performance Comparison\n'
            '(SVM: PCA-compressed features | Ensemble: full feature matrix)',
            fontsize=13, fontweight='bold'
        )
        plt.tight_layout()
        return self._save_fig(fig, 'model_comparison')

    def plot_feature_importance(self, feature_importance, top_n=20, title='Top Feature Importance'):
        """Plot top feature importance bar chart."""
        if not feature_importance:
            return None

        sorted_feats = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        names = [f[0] for f in sorted_feats]
        values = [f[1] for f in sorted_feats]

        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(range(len(names)), values, color='steelblue', edgecolor='black')
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Importance')
        ax.set_title(title)

        plt.tight_layout()
        return self._save_fig(fig, 'feature_importance')

    def plot_skill_importance(self, skill_importance, top_n=20, title='Top Skill Importance (Regularization)'):
        """Plot top skill importance from regularization analysis."""
        return self.plot_feature_importance(skill_importance, top_n, title)

    def plot_ensemble_learning_curves(self, rf_cv_scores, xgb_cv_scores):
        """Plot RF vs XGB cross-validation score distributions."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        if rf_cv_scores is not None and len(rf_cv_scores) > 0:
            axes[0].bar(range(1, len(rf_cv_scores)+1), rf_cv_scores, color='steelblue', alpha=0.7)
            axes[0].axhline(rf_cv_scores.mean(), color='red', linestyle='--',
                          label=f'Mean: {rf_cv_scores.mean():.4f}')
            axes[0].set_xlabel('Fold')
            axes[0].set_ylabel('F1 Score')
            axes[0].set_title(f'Random Forest CV F1 Scores')
            axes[0].legend(loc='best')

        if xgb_cv_scores is not None and len(xgb_cv_scores) > 0:
            axes[1].bar(range(1, len(xgb_cv_scores)+1), xgb_cv_scores, color='#ff6b6b', alpha=0.7)
            axes[1].axhline(xgb_cv_scores.mean(), color='red', linestyle='--',
                          label=f'Mean: {xgb_cv_scores.mean():.4f}')
            axes[1].set_xlabel('Fold')
            axes[1].set_ylabel('F1 Score')
            axes[1].set_title(f'XGBoost CV F1 Scores')
            axes[1].legend(loc='best')

        plt.tight_layout()
        return self._save_fig(fig, 'ensemble_learning_curves')

    def plot_student_dashboard(self, report, student_name="Student"):
        """Generate a comprehensive readiness dashboard for a student."""
        if report.get('error'):
            return None

        analysis = report['analysis']
        summary = report['summary']
        skill_impacts = report.get('skill_impacts', [])

        fig = plt.figure(figsize=(18, 12))
        fig.suptitle(f'Career Readiness Dashboard: {student_name}', fontsize=16, fontweight='bold', y=0.98)

        # 1. Gauge-like readiness score (top left)
        ax1 = fig.add_subplot(2, 3, 1)
        readiness = summary.get('readiness_score', 0)
        threshold = analysis.get('readiness_threshold', 0.7)
        colors = ['#ff6b6b' if readiness < threshold else '#51cf66']
        # MED-2 FIX: Draw background bar FIRST, then readiness bar on top.
        # Previously the gray bar was drawn after the colored bar, partially
        # obscuring it through alpha blending.
        ax1.barh([0], [1], color='lightgray', height=0.4, alpha=0.3, edgecolor='black')
        ax1.barh([0], [readiness], color=colors, height=0.4, edgecolor='black')
        ax1.axvline(threshold, color='orange', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.0%}')
        ax1.set_xlim(0, 1)
        ax1.set_yticks([])
        ax1.set_xlabel('Readiness Score')
        ax1.set_title(f'Readiness: {readiness:.1%}', fontsize=12, fontweight='bold')
        ax1.legend(loc='best')

        # 2. Skill coverage (top middle)
        ax2 = fig.add_subplot(2, 3, 2)
        present_count = summary.get('total_present_skills', 0)
        missing_count = summary.get('total_missing_skills', 0)
        # FIX MED-6: Guard against zero-total pie (matplotlib raises ValueError)
        if present_count + missing_count > 0:
            wedges, texts, autotexts = ax2.pie(
                [present_count, missing_count],
                labels=['Present', 'Missing'],
                colors=['#51cf66', '#ff6b6b'],
                autopct='%1.1f%%', startangle=90
            )
        else:
            ax2.text(0.5, 0.5, 'No skill data.', ha='center', va='center',
                     transform=ax2.transAxes, fontsize=11)
        ax2.set_title(f'Skill Coverage: {present_count}/{present_count + missing_count}', fontsize=12)

        # 3. Score breakdown (top right)
        ax3 = fig.add_subplot(2, 3, 3)
        scores = {
            'Skills': analysis.get('skill_coverage', 0),
            'Projects': analysis.get('project_score', 0),
            'Experience': analysis.get('experience_score', 0),
            'Education': analysis.get('education_score', 0),
        }
        bars = ax3.bar(scores.keys(), scores.values(), color=['#4ecdc4', '#45b7d1', '#96ceb4', '#ffeaa7'], edgecolor='black')
        ax3.set_ylim(0, 1.1)
        ax3.set_title('Score Breakdown', fontsize=12)
        for bar, val in zip(bars, scores.values()):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                    f'{val:.1%}', ha='center', fontsize=9)

        # 4. Top skill impacts (bottom left)
        ax4 = fig.add_subplot(2, 3, 4)
        if skill_impacts:
            top_skills = skill_impacts[:8]
            skill_names = [s['skill'] for s in top_skills]
            impact_vals = [s.get('adjusted_impact', s.get('score_penalty', 0)) for s in top_skills]
            y_pos = range(len(skill_names))
            ax4.barh(y_pos, impact_vals, color='#ff9ff3', edgecolor='black')
            ax4.set_yticks(y_pos)
            ax4.set_yticklabels(skill_names, fontsize=8)
            ax4.invert_yaxis()
            ax4.set_xlabel('Impact Score')
            ax4.set_title('Top Skill Gaps (Impact Ranking)', fontsize=12)
        else:
            ax4.text(0.5, 0.5, 'No missing skills!', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Top Skill Gaps', fontsize=12)

        # 5. Learning roadmap timeline (bottom middle+right)
        ax5 = fig.add_subplot(2, 3, (5, 6))
        roadmap = report.get('roadmap', [])
        if roadmap:
            phases = [f"Phase {p['phase']}: {p['name']}" for p in roadmap]
            readiness_vals = [p.get('readiness_after', 0) for p in roadmap]
            weeks = [p.get('estimated_weeks', 0) for p in roadmap]

            colors_rm = ['#ff6b6b' if p['priority'] == 'HIGH' else '#ffeaa7' if p['priority'] == 'MEDIUM' else '#51cf66' for p in roadmap]
            bars = ax5.barh(range(len(phases)), readiness_vals, color=colors_rm, edgecolor='black')
            ax5.set_yticks(range(len(phases)))
            ax5.set_yticklabels(phases, fontsize=8)
            ax5.invert_yaxis()
            ax5.set_xlim(0, 1.1)
            ax5.set_xlabel('Expected Readiness After Phase')
            ax5.set_title('Learning Roadmap', fontsize=12)

            for i, (bar, w) in enumerate(zip(bars, weeks)):
                ax5.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                        f'{w} weeks', va='center', fontsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        safe_name = student_name.lower().replace(' ', '_').replace('/', '_')
        return self._save_fig(fig, f'dashboard_{safe_name}')

    def plot_student_recommendation_dashboard(self, report, student_name="Student"):
        """Create a 2x2 subplot recommendation dashboard for a single student.
        
        Panel 1 (top-left): Horizontal gauge bar showing readiness % with color coding:
            - Green above 70%, yellow 50-70%, red below 50%
            - Dashed threshold line at 65%
        Panel 2 (top-right): Donut chart showing skills the student has vs skills missing
        Panel 3 (bottom-left): Top 5 skill gaps as horizontal bar chart
        Panel 4 (bottom-right): Roadmap timeline showing each learning phase as horizontal 
            bars with week estimates
        """
        if report.get('error'):
            return None

        analysis = report['analysis']
        summary = report['summary']
        skill_impacts = report.get('skill_impacts', [])
        roadmap = report.get('roadmap', [])

        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        fig.suptitle(f'Student Recommendation Dashboard: {student_name}',
                     fontsize=16, fontweight='bold', y=0.98)

        # ── Panel 1: Readiness Gauge Bar (top-left) ──
        ax1 = axes[0, 0]
        readiness = summary.get('readiness_score', 0)
        threshold = 0.65

        if readiness >= 0.70:
            bar_color = '#51cf66'  # green
        elif readiness >= 0.50:
            bar_color = '#ffd43b'  # yellow
        else:
            bar_color = '#ff6b6b'  # red

        # MED-2 FIX: Draw background bar first, then readiness bar on top.
        ax1.barh([0], [1.0], color='#e9ecef', height=0.5, alpha=0.3, edgecolor='black')
        ax1.barh([0], [readiness], color=bar_color, height=0.5, edgecolor='black',
                 label=f'Readiness: {readiness:.1%}')
        ax1.axvline(threshold, color='orange', linestyle='--', linewidth=2,
                    label=f'Threshold: {threshold:.0%}')
        ax1.axvline(0.70, color='green', linestyle=':', linewidth=1, alpha=0.6)
        ax1.axvline(0.50, color='red', linestyle=':', linewidth=1, alpha=0.6)
        ax1.set_xlim(0, 1.05)
        ax1.set_yticks([])
        ax1.set_xlabel('Readiness Score', fontsize=11)
        ax1.set_title(f'Readiness Score: {readiness:.1%}', fontsize=13, fontweight='bold')
        ax1.legend(loc='lower right', fontsize=9)

        # Add color zone labels
        ax1.text(0.35, 0.15, 'RED ZONE', ha='center', transform=ax1.transAxes,
                fontsize=8, color='#ff6b6b', alpha=0.6)
        ax1.text(0.60, 0.15, 'YELLOW', ha='center', transform=ax1.transAxes,
                fontsize=8, color='#cc9a06', alpha=0.6)
        ax1.text(0.85, 0.15, 'GREEN', ha='center', transform=ax1.transAxes,
                fontsize=8, color='#51cf66', alpha=0.6)

        # ── Panel 2: Donut Chart - Skills Present vs Missing (top-right) ──
        ax2 = axes[0, 1]
        present_count = summary.get('total_present_skills', 0)
        missing_count = summary.get('total_missing_skills', 0)

        if present_count + missing_count > 0:
            sizes = [present_count, missing_count]
            labels = [f'Present\n({present_count})', f'Missing\n({missing_count})']
            colors_donut = ['#51cf66', '#ff6b6b']
            explode = (0.03, 0.03)

            wedges, texts, autotexts = ax2.pie(
                sizes, labels=labels, colors=colors_donut, autopct='%1.1f%%',
                startangle=90, pctdistance=0.75, explode=explode,
                wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2)
            )
            for autotext in autotexts:
                autotext.set_fontsize(10)
                autotext.set_fontweight('bold')
            for text in texts:
                text.set_fontsize(9)

            # Add center text
            coverage_pct = (present_count / (present_count + missing_count) * 100
                           if (present_count + missing_count) > 0 else 0)
            ax2.text(0, 0, f'{coverage_pct:.0f}%\nCoverage', ha='center', va='center',
                    fontsize=14, fontweight='bold')
        ax2.set_title('Skill Coverage', fontsize=13, fontweight='bold')

        # ── Panel 3: Top 5 Skill Gaps (bottom-left) ──
        ax3 = axes[1, 0]
        if skill_impacts:
            top_5 = skill_impacts[:5]
            gap_names = [s['skill'].replace('_', ' ').title() for s in top_5]
            gap_values = [s.get('adjusted_impact', s.get('score_penalty', 0)) for s in top_5]
            priorities = [s.get('priority', 'LOW') for s in top_5]
            bar_colors = ['#ff6b6b' if p == 'HIGH' else '#ffd43b' if p == 'MEDIUM' else '#51cf66'
                         for p in priorities]

            y_pos = range(len(gap_names))
            bars = ax3.barh(y_pos, gap_values, color=bar_colors, edgecolor='black', height=0.6)
            ax3.set_yticks(y_pos)
            ax3.set_yticklabels(gap_names, fontsize=10)
            ax3.invert_yaxis()
            ax3.set_xlabel('Impact Score', fontsize=11)
            ax3.set_title('Top 5 Skill Gaps', fontsize=13, fontweight='bold')

            for bar, val, pri in zip(bars, gap_values, priorities):
                ax3.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                        f'{val:.4f} [{pri}]', va='center', fontsize=9, fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'No skill gaps detected!',
                    ha='center', va='center', transform=ax3.transAxes,
                    fontsize=14, color='#51cf66', fontweight='bold')
            ax3.set_title('Top 5 Skill Gaps', fontsize=13, fontweight='bold')

        # ── Panel 4: Learning Roadmap Timeline (bottom-right) ──
        ax4 = axes[1, 1]
        if roadmap:
            phases = [f"Phase {p['phase']}: {p['name']}" for p in roadmap]
            weeks = [p.get('estimated_weeks', 0) for p in roadmap]
            readiness_vals = [p.get('readiness_after', 0) for p in roadmap]

            phase_colors = [
                '#ff6b6b' if p['priority'] == 'HIGH'
                else '#ffd43b' if p['priority'] == 'MEDIUM'
                else '#51cf66'
                for p in roadmap
            ]

            bars = ax4.barh(range(len(phases)), weeks, color=phase_colors,
                           edgecolor='black', height=0.6)
            ax4.set_yticks(range(len(phases)))
            ax4.set_yticklabels(phases, fontsize=8)
            ax4.invert_yaxis()
            ax4.set_xlabel('Estimated Weeks', fontsize=11)
            ax4.set_title('Learning Roadmap Timeline', fontsize=13, fontweight='bold')

            for i, (bar, w, r) in enumerate(zip(bars, weeks, readiness_vals)):
                ax4.text(bar.get_width() + 0.3,
                        bar.get_y() + bar.get_height()/2,
                        f'{w} wks -> {r:.0%}', va='center', fontsize=8)
        else:
            ax4.text(0.5, 0.5, 'No roadmap generated.',
                    ha='center', va='center', transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Learning Roadmap Timeline', fontsize=13, fontweight='bold')

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        safe_name = student_name.lower().replace(' ', '_').replace('/', '_')
        return self._save_fig(fig, f'recommendation_dashboard_{safe_name}')

"""
bias_variance.py — Demonstrates the bias-variance tradeoff using actual training data.

The bias-variance tradeoff is fundamental to supervised learning:
  - High max_depth → model memorizes training data → LOW bias, HIGH variance → overfitting
  - Low  max_depth → model too simple            → HIGH bias, LOW variance  → underfitting
  - Sweet spot     → balanced depth              → generalizes well

This module trains Random Forest at multiple depth values and visualizes
the relationship between model complexity, training error, and test error.
"""

from typing import Dict, List, Optional
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ── Cross-platform font setup ─────────────────────────────────────────────
# Works on Linux, macOS, and Windows without hardcoding paths.
def _setup_fonts():
    """Detect and register fonts for cross-platform compatibility."""
    # Common font paths across OSes
    font_candidates = {
        'SimHei': [
            # Linux
            '/usr/share/fonts/truetype/chinese/SimHei.ttf',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
            # macOS
            '/System/Library/Fonts/STHeiti Light.ttc',
            '/System/Library/Fonts/PingFang.ttc',
            '/Library/Fonts/Arial Unicode.ttf',
            # Windows
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/msyh.ttc',
            'C:/Windows/Fonts/simsun.ttc',
        ],
        'DejaVu Sans': [
            # Linux
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            # macOS (fallback)
            '/System/Library/Fonts/Helvetica.ttc',
            # Windows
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
                break  # only need one working path per font
            except (OSError, FileNotFoundError):
                continue

    # Set rcParams with whatever we found, plus matplotlib defaults
    if registered:
        plt.rcParams['font.sans-serif'] = registered + ['DejaVu Sans', 'Arial', 'Helvetica']
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
    plt.rcParams['axes.unicode_minus'] = False

_setup_fonts()

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


class BiasVarianceAnalyzer:
    """
    Demonstrates the bias-variance tradeoff using your actual training data.

    - High max_depth → model memorizes training data → LOW bias, HIGH variance → overfit
    - Low  max_depth → model too simple            → HIGH bias, LOW variance  → underfitting
    - Sweet spot     → balanced depth              → generalizes well
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        # NOTE: We create an INTERNAL 80/20 split of the data that is passed in.
        # If this class receives X_train from the pipeline, the "test" split here
        # is a HOLDOUT OF TRAINING DATA, NOT the final test set.
        # The train_error approximates bias; the internal_val_error approximates variance.
        # The gap between them shows the overfitting trend at different model complexities.
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        self.results = []

    def run(self, depths: Optional[List[int]] = None) -> List[Dict]:
        """
        Train Random Forest at each depth.

        Train error  ≈ bias  (how wrong on seen data)
        Test  error  ≈ variance (how wrong on unseen data)
        Gap between them = overfitting = high variance
        """
        if depths is None:
            depths = [1, 2, 3, 5, 8, 12, 20, None]

        for d in depths:
            rf = RandomForestClassifier(
                n_estimators=50, max_depth=d, random_state=42
            )
            rf.fit(self.X_train, self.y_train)

            train_err = 1 - rf.score(self.X_train, self.y_train)
            # 'val_error' is from an internal holdout of the training split.
            # It is NOT the final test set — it approximates variance/overfitting.
            val_err = 1 - rf.score(self.X_val, self.y_val)

            self.results.append({
                "max_depth":   str(d) if d else "None(full)",
                "train_error": round(train_err, 4),
                "test_error":  round(val_err, 4),          # labelled 'test_error' for API compat
                "gap":         round(val_err - train_err, 4),
                "diagnosis":   self._diagnose(train_err, val_err),
            })

        return self.results

    @staticmethod
    def _diagnose(train_err: float, test_err: float) -> str:
        # ISSUE-6 FIX: The original thresholds (train_err > 0.25, gap > 0.15) were
        # too high for real ML data where well-fit Random Forests achieve <5-10%
        # train error.  With a 0.25 bar, a model with train_err=0.01 and
        # test_err=0.14 (gap=0.13) was labelled BALANCED even though it was clearly
        # overfitting.  New thresholds:
        #   HIGH BIAS  : train_err > 0.10  (model can't fit training data)
        #   HIGH VARIANCE: gap  > 0.05  (test error substantially above train error)
        # These are still heuristics but are calibrated for datasets where a decent
        # model achieves 85-95% train accuracy.
        gap = test_err - train_err
        if train_err > 0.10:
            return "HIGH BIAS (underfitting) — model too simple"
        elif gap > 0.05:
            return "HIGH VARIANCE (overfitting) — model memorizing"
        else:
            return "BALANCED — good generalization"

    def plot(self, save_path: str = "results/bias_variance_tradeoff.png"):
        """Generate a bias-variance tradeoff visualization plot."""
        if not self.results:
            self.run()

        depths_label = [r["max_depth"] for r in self.results]
        train_errs   = [r["train_error"] for r in self.results]
        test_errs    = [r["test_error"]  for r in self.results]

        # FIX LOW-4: Use integer x positions consistently for both plot() and fill_between().
        # Previously plot() used string category labels while fill_between() used
        # range() integers — mixing two coordinate systems.  Now both use the same
        # integer list and we set categorical tick labels separately.
        x_pos = list(range(len(depths_label)))

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(x_pos, train_errs, "bo-", label="Train Error (Bias proxy)")
        ax.plot(x_pos, test_errs,  "ro-", label="Test Error  (Variance proxy)")
        ax.fill_between(x_pos,
                        train_errs, test_errs, alpha=0.15, color="red",
                        label="Variance gap (overfitting zone)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(depths_label, rotation=15, ha='right')

        # BUG-6 FIX: sweet spot is the depth with MINIMUM test error, not
        # a hardcoded index 4 (which corresponded to depth=8, often already
        # overfitting).  We compute it from the actual results.
        sweet_spot_idx = int(np.argmin(test_errs))
        sweet_depth_label = depths_label[sweet_spot_idx]
        ax.axvline(
            x=sweet_spot_idx,
            color="green",
            linestyle="--",
            label=f"Sweet spot (depth={sweet_depth_label}, min test error)",
        )

        ax.set_xlabel("max_depth (model complexity ->)")
        ax.set_ylabel("Error Rate")
        ax.set_title("Bias-Variance Tradeoff — Random Forest depth vs Error")
        ax.legend(loc='best')
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return save_path

    def summary(self) -> None:
        """Print a formatted summary table of all depth experiments.

        Note: 'Test Err' is the validation error from an INTERNAL 20% holdout
        of whichever data set was passed to the constructor.  It is NOT the
        pipeline's final held-out test set.
        """
        if not self.results:
            self.run()

        print(f"\n[BiasVariance] Depth experiments (internal split of training data)")
        print(f"{'Depth':<15}{'Train Err':<12}{'Val Err':<12}{'Gap':<10}Diagnosis")
        print("-" * 75)
        for r in self.results:
            print(f"{r['max_depth']:<15}{r['train_error']:<12}"
                  f"{r['test_error']:<12}{r['gap']:<10}{r['diagnosis']}")

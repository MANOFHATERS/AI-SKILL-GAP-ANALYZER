"""
loss_functions.py — Implements and visualizes all loss functions used in this project from scratch.

This proves you understand what sklearn is minimizing internally:
  - SVM minimizes Hinge Loss
  - XGBoost minimizes Log Loss (Binary Cross-Entropy)
  - Ridge minimizes MSE + L2 penalty
  - Lasso minimizes MSE + L1 penalty
  - Elastic Net minimizes MSE + (alpha * L1 + (1-L1) * L2)

Each loss function is implemented using only numpy — no sklearn.
"""

import numpy as np


class LossFunctions:
    """
    Implements and visualizes all loss functions used in this project from scratch.
    This proves you understand what sklearn is minimizing internally.
    """

    @staticmethod
    def hinge_loss(y_true: np.ndarray, decision_scores: np.ndarray) -> float:
        """
        SVM uses this. Penalizes points inside the margin.

        hinge(z) = max(0, 1 - y * f(x))
        where y ∈ {-1, +1} and f(x) is the decision function score.
        Points correctly classified with margin > 1 contribute 0 loss.
        """
        y_svm = np.where(y_true == 1, 1, -1)
        losses = np.maximum(0, 1 - y_svm * decision_scores)
        return float(np.mean(losses))

    @staticmethod
    def log_loss(y_true: np.ndarray, y_prob: np.ndarray,
                 eps: float = 1e-9) -> float:
        """
        XGBoost classification uses this (Binary Cross-Entropy).

        L = -(1/N) * Σ [y*log(p) + (1-y)*log(1-p)]
        Measures how well predicted probabilities match true labels.
        """
        y_prob = np.clip(y_prob, eps, 1 - eps)
        return float(-np.mean(
            y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)
        ))

    @staticmethod
    def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Base loss for Ridge and Lasso regression.

        MSE = (1/N) * Σ (y_true - y_pred)²
        Measures average squared difference between predicted and actual values.
        """
        return float(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def ridge_loss(y_true: np.ndarray, y_pred: np.ndarray,
                   weights: np.ndarray, alpha: float) -> float:
        """
        MSE/2 + L2 penalty. Ridge minimizes this (matches sklearn internals).

        L_ridge = (1/(2N)) * ||y - Xw||^2  +  alpha * sum(w_i^2)
                = MSE/2  +  alpha * sum(w_i^2)

        ISSUE-10 FIX: was MSE (not MSE/2).  sklearn uses the 1/(2N) coefficient
        on the squared-error term, so dividing MSE by 2 is required for the
        loss value to match what sklearn actually minimised.

        The L2 penalty shrinks all coefficients toward zero but never
        eliminates them completely. This is why Ridge keeps all features.
        """
        return LossFunctions.mse_loss(y_true, y_pred) / 2.0 + alpha * np.sum(weights ** 2)

    @staticmethod
    def lasso_loss(y_true: np.ndarray, y_pred: np.ndarray,
                   weights: np.ndarray, alpha: float) -> float:
        """
        MSE/2 + L1 penalty. Lasso minimizes this. Drives coefficients to zero.

        L_lasso = (1/(2N)) * ||y - Xw||^2  +  alpha * sum(|w_i|)
                = MSE/2  +  alpha * sum(|w_i|)

        ISSUE-10 FIX: was MSE (not MSE/2).  Same reasoning as ridge_loss —
        sklearn uses the 1/(2N) coefficient on the data term.

        The L1 penalty can drive coefficients to exactly zero, performing
        automatic feature selection. This is the key difference from Ridge.
        """
        return LossFunctions.mse_loss(y_true, y_pred) / 2.0 + alpha * np.sum(np.abs(weights))

    @staticmethod
    def elastic_net_loss(y_true: np.ndarray, y_pred: np.ndarray,
                         weights: np.ndarray, alpha: float,
                         l1_ratio: float) -> float:
        """
        Blend of Ridge and Lasso losses (matches sklearn ElasticNet objective).

        L_enet = (1/(2N)) * ||y - Xw||^2
               + alpha * l1_ratio * sum(|w_i|)
               + (alpha * (1 - l1_ratio) / 2) * sum(w_i^2)

        ISSUE-11 FIX: was MSE (not MSE/2) and the L2 term lacked the /2
        factor that sklearn's ElasticNet applies.  Both are now corrected.

        l1_ratio controls the mix:
          l1_ratio=1.0 -> pure Lasso
          l1_ratio=0.0 -> pure Ridge
          l1_ratio=0.5 -> equal blend
        """
        mse_half = LossFunctions.mse_loss(y_true, y_pred) / 2.0
        l1 = alpha * l1_ratio * np.sum(np.abs(weights))
        l2 = (alpha * (1 - l1_ratio) / 2.0) * np.sum(weights ** 2)
        return mse_half + l1 + l2

    def compare_all(self, y_true: np.ndarray, y_pred: np.ndarray,
                    weights: np.ndarray, alpha: float = 0.01) -> dict:
        """
        Run all applicable losses on your actual model output and compare.

        BUG FIX vs original:
        - ``alpha`` is now passed in from the caller (main.py extracts the
          LassoCV-selected alpha) rather than always defaulting to 0.01.
        - ``log_loss`` is a CLASSIFICATION metric (requires binary y_true).
          It is only computed when y_true is actually binary {0, 1}.
          Calling log_loss on continuous regression targets (readiness_scores)
          is mathematically meaningless and has been guarded away.

        Parameters
        ----------
        y_true : np.ndarray
            True target values.  For regression: continuous.  For
            classification: 0/1 integers.
        y_pred : np.ndarray
            Predicted values (continuous, NOT probabilities).
        weights : np.ndarray
            Model coefficients (from Lasso/Ridge/ElasticNet).
        alpha : float
            Regularization strength (should be the model's actual best alpha,
            not a hardcoded default).

        Returns
        -------
        dict
            Dictionary with applicable loss values rounded to 6 decimal places.
        """
        result = {
            "mse":          round(self.mse_loss(y_true, y_pred), 6),
            "ridge_loss":   round(self.ridge_loss(y_true, y_pred, weights, alpha), 6),
            "lasso_loss":   round(self.lasso_loss(y_true, y_pred, weights, alpha), 6),
            "elastic_loss": round(self.elastic_net_loss(y_true, y_pred, weights, alpha, 0.5), 6),
        }

        # Log-loss is only valid for BINARY classification targets {0, 1}.
        # When y_true contains continuous regression values (e.g. readiness_score),
        # clipping to [0,1] produces a spurious "loss" that has no statistical meaning.
        unique_vals = set(np.unique(y_true))
        is_binary = unique_vals.issubset({0, 1, 0.0, 1.0})
        if is_binary:
            result["log_loss"] = round(
                self.log_loss(y_true, np.clip(y_pred, 0, 1)), 6
            )
        else:
            result["log_loss"] = None  # not applicable for regression targets

        return result

"""
regularization.py – Step 2: Lasso / Ridge / Elastic Net Regularization.

This module implements the ``RegularizationAnalyzer`` class, which trains three
linear regression models with different penalty norms and compares their
performance for career-readiness scoring.

Models
------
* **Lasso (L1)** – drives irrelevant feature coefficients to exactly zero,
  performing implicit feature selection.
* **Ridge (L2)** – shrinks all coefficients uniformly, useful when many
  correlated skills contribute jointly.
* **Elastic Net** – blends L1 and L2 penalties, balancing feature selection
  with coefficient stability.

Each model is tuned via cross-validated hyper-parameter search (``LassoCV``,
``RidgeCV``, ``ElasticNetCV``).  The analyser automatically picks the best
regularizer by R² score and exposes ranked skill-importance data for the
downstream recommendation engine.

Typical usage::

    analyzer = RegularizationAnalyzer(feature_names, log_path)
    summary = analyzer.fit_all(X_train, y_train)
    selected = analyzer.get_selected_features()
    scores   = analyzer.get_skill_impact_scores()
"""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import (
    ElasticNet,
    ElasticNetCV,
    Lasso,
    LassoCV,
    Ridge,
    RidgeCV,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

from config import GENERAL_CONFIG, REGULARIZATION_CONFIG
from utils import log, print_metrics, print_skill_ranking, save_model


class RegularizationAnalyzer:
    """Train and compare Lasso, Ridge, and Elastic Net regularized models.

    Parameters
    ----------
    feature_names : list[str]
        Names of the input features (skills / engineered columns).
    log_path : str
        Path to the log file used by :func:`utils.log`.
    """

    # --------------------------------------------------------------------- #
    # Construction
    # --------------------------------------------------------------------- #

    def __init__(self, feature_names: list[str], log_path: str) -> None:
        self.feature_names = list(feature_names)
        self.log_path = log_path

        # Three model slots
        self.lasso_model: LassoCV | None = None
        self.ridge_model: RidgeCV | None = None
        self.elastic_net_model: ElasticNetCV | None = None

        # Three importance dicts (feature_name → |coefficient|)
        self.lasso_importance: dict[str, float] = {}
        self.ridge_importance: dict[str, float] = {}
        self.elastic_net_importance: dict[str, float] = {}

        # Best model tracking (set by fit_all)
        self.best_model: Any = None
        self.best_model_name: str = ""
        self.best_importance: dict[str, float] = {}
        self.best_r2: float = -np.inf

        log(self.log_path, "[RegularizationAnalyzer] Initialized with "
                          f"{len(self.feature_names)} features.")

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    @staticmethod
    def _compute_regression_metrics(y_true: np.ndarray,
                                    y_pred: np.ndarray) -> dict[str, float]:
        """Return MSE, RMSE, MAE, and R² for a set of predictions."""
        mse = mean_squared_error(y_true, y_pred)
        return {
            "mse": mse,
            "rmse": np.sqrt(mse),
            "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
        }

    # --------------------------------------------------------------------- #
    # Lasso
    # --------------------------------------------------------------------- #

    def fit_lasso(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Fit a cross-validated Lasso (L1) model.

        Uses :class:`sklearn.linear_model.LassoCV` with alpha values drawn
        from ``REGULARIZATION_CONFIG["lasso"]["cv_alphas"]``.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training feature matrix.
        y : np.ndarray, shape (n_samples,)
            Continuous target (readiness score).

        Returns
        -------
        dict
            Metrics including ``mse``, ``rmse``, ``mae``, ``r2``,
            ``best_alpha``, ``n_features_selected``,
            ``n_features_zeroed``, and ``zeroed_features``.
        """
        cfg = REGULARIZATION_CONFIG["lasso"]
        alphas = cfg["cv_alphas"]

        log(self.log_path, "[Lasso] Fitting LassoCV "
                          f"(alphas={alphas}, cv=5, max_iter={cfg['max_iter']}) ...")

        self.lasso_model = LassoCV(
            alphas=alphas,
            cv=GENERAL_CONFIG["cv_folds"],   # NEW-6 FIX: was hardcoded cv=5
            max_iter=cfg["max_iter"],
            tol=cfg["tol"],
            selection=cfg["selection"],
            random_state=GENERAL_CONFIG["random_state"],
            n_jobs=GENERAL_CONFIG["n_jobs"],
        )
        # BUG-4 NOTE: The .fit() here is NOT redundant with the cross_val_predict below.
        # .fit() builds the FINAL model state (self.lasso_model.coef_, .alpha_) that is
        # used for predictions and coefficient inspection later in the pipeline.
        # cross_val_predict() re-fits internally per fold purely to compute unbiased OOF
        # metrics — it does NOT update the model attributes.
        self.lasso_model.fit(X, y)

        # HIGH-3 FIX: cross_val_predict on LassoCV causes alpha inconsistency—
        # each internal fold re-selects its own alpha, so OOF predictions are
        # made with per-fold alphas that may differ from self.lasso_model.alpha_.
        # Fix: use a fixed-alpha Lasso (with the CV-selected best alpha) so all
        # metric computations are consistent with the final model.
        fixed_alpha_model = Lasso(
            alpha=self.lasso_model.alpha_,
            max_iter=self.lasso_model.max_iter,
            tol=self.lasso_model.tol,
            random_state=GENERAL_CONFIG["random_state"],
        )
        cv_scores = cross_val_score(
            fixed_alpha_model, X, y,
            cv=GENERAL_CONFIG["cv_folds"],
            scoring="r2",
        )
        # Compute train-set predictions from the final fitted model for MSE/MAE
        y_pred = self.lasso_model.predict(X)

        metrics = self._compute_regression_metrics(y, y_pred)
        # Overwrite R2 with the more honest CV-estimate from fixed-alpha folds
        metrics["r2"] = float(cv_scores.mean())
        metrics["r2_cv_std"] = float(cv_scores.std())
        metrics["best_alpha"] = float(self.lasso_model.alpha_)

        # Feature importance = absolute value of coefficients
        coefs = np.abs(self.lasso_model.coef_)
        self.lasso_importance = {
            name: float(coefs[i])
            for i, name in enumerate(self.feature_names)
        }

        # Identify zeroed features
        zero_mask = self.lasso_model.coef_ == 0.0
        zeroed_features = [self.feature_names[i] for i, z in enumerate(zero_mask) if z]
        metrics["n_features_selected"] = int((~zero_mask).sum())
        metrics["n_features_zeroed"] = int(zero_mask.sum())
        metrics["zeroed_features"] = zeroed_features

        log(self.log_path,
            f"[Lasso] Done - best_alpha={metrics['best_alpha']:.6f}, "
            f"R2={metrics['r2']:.4f}, "
            f"features kept={metrics['n_features_selected']}, "
            f"zeroed={metrics['n_features_zeroed']}")
        print_metrics(metrics, model_name="Lasso (L1)")

        return metrics

    # --------------------------------------------------------------------- #
    # Ridge
    # --------------------------------------------------------------------- #

    def fit_ridge(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Fit a cross-validated Ridge (L2) model.

        Uses :class:`sklearn.linear_model.RidgeCV` with alpha values from
        ``REGULARIZATION_CONFIG["ridge"]["cv_alphas"]``.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)

        Returns
        -------
        dict
            Metrics including ``mse``, ``rmse``, ``mae``, ``r2``,
            ``best_alpha``, and ``top_5_skills``.
        """
        cfg = REGULARIZATION_CONFIG["ridge"]
        alphas = cfg["cv_alphas"]

        log(self.log_path, "[Ridge] Fitting RidgeCV "
                          f"(alphas={alphas}, cv=5) ...")

        self.ridge_model = RidgeCV(
            alphas=alphas,
            cv=GENERAL_CONFIG["cv_folds"],   # NEW-6 FIX: was hardcoded cv=5
        )
        # BUG-4 NOTE: .fit() builds the final model (self.ridge_model.coef_, .alpha_).
        # cross_val_predict below gives unbiased OOF metrics without updating model state.
        self.ridge_model.fit(X, y)

        # HIGH-3 FIX: Use fixed-alpha Ridge for consistent OOF metric computation.
        fixed_alpha_model = Ridge(alpha=self.ridge_model.alpha_)
        cv_scores = cross_val_score(
            fixed_alpha_model, X, y,
            cv=GENERAL_CONFIG["cv_folds"],
            scoring="r2",
        )
        y_pred = self.ridge_model.predict(X)

        metrics = self._compute_regression_metrics(y, y_pred)
        metrics["r2"] = float(cv_scores.mean())
        metrics["r2_cv_std"] = float(cv_scores.std())
        metrics["best_alpha"] = float(self.ridge_model.alpha_)

        # Feature importance
        coefs = np.abs(self.ridge_model.coef_)
        self.ridge_importance = {
            name: float(coefs[i])
            for i, name in enumerate(self.feature_names)
        }

        # Top-5 skills by coefficient magnitude
        sorted_skills = sorted(self.ridge_importance.items(),
                               key=lambda x: x[1], reverse=True)
        metrics["top_5_skills"] = [s[0] for s in sorted_skills[:5]]

        log(self.log_path,
            f"[Ridge] Done - best_alpha={metrics['best_alpha']:.6f}, "
            f"R2={metrics['r2']:.4f}")
        print_metrics(metrics, model_name="Ridge (L2)")

        return metrics

    # --------------------------------------------------------------------- #
    # Elastic Net
    # --------------------------------------------------------------------- #

    def fit_elastic_net(self, X: np.ndarray,
                        y: np.ndarray) -> dict[str, Any]:
        """Fit a cross-validated Elastic Net model.

        Uses :class:`sklearn.linear_model.ElasticNetCV` searching over
        both alpha and L1-ratio grids from the configuration.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)

        Returns
        -------
        dict
            Metrics including ``mse``, ``rmse``, ``mae``, ``r2``,
            ``best_alpha``, ``best_l1_ratio``, and ``n_features_selected``.
        """
        cfg = REGULARIZATION_CONFIG["elastic_net"]
        # Use the dedicated ElasticNet alpha grid from config; falls back to Lasso's
        # grid only if the elastic_net section has no cv_alphas key.
        alphas = cfg.get("cv_alphas", REGULARIZATION_CONFIG["lasso"]["cv_alphas"])
        l1_ratios = cfg["cv_l1_ratios"]

        log(self.log_path,
            f"[ElasticNet] Fitting ElasticNetCV "
            f"(alphas={alphas}, l1_ratios={l1_ratios}, cv=5, "
            f"max_iter={cfg['max_iter']}) ...")


        self.elastic_net_model = ElasticNetCV(
            alphas=alphas,
            l1_ratio=l1_ratios,
            cv=GENERAL_CONFIG["cv_folds"],   # NEW-6 FIX: was hardcoded cv=5
            max_iter=cfg["max_iter"],
            tol=cfg["tol"],
            selection=cfg["selection"],
            random_state=GENERAL_CONFIG["random_state"],
            n_jobs=GENERAL_CONFIG["n_jobs"],
        )
        # BUG-4 NOTE: .fit() builds the final model state.
        # cross_val_predict below gives unbiased OOF metrics without updating model state.
        self.elastic_net_model.fit(X, y)

        # HIGH-3 FIX: Use fixed-alpha/l1_ratio ElasticNet for consistent metrics.
        fixed_alpha_model = ElasticNet(
            alpha=self.elastic_net_model.alpha_,
            l1_ratio=self.elastic_net_model.l1_ratio_,
            max_iter=self.elastic_net_model.max_iter,
            tol=self.elastic_net_model.tol,
            random_state=GENERAL_CONFIG["random_state"],
        )
        cv_scores = cross_val_score(
            fixed_alpha_model, X, y,
            cv=GENERAL_CONFIG["cv_folds"],
            scoring="r2",
        )
        y_pred = self.elastic_net_model.predict(X)

        metrics = self._compute_regression_metrics(y, y_pred)
        metrics["r2"] = float(cv_scores.mean())
        metrics["r2_cv_std"] = float(cv_scores.std())
        metrics["best_alpha"] = float(self.elastic_net_model.alpha_)
        metrics["best_l1_ratio"] = float(self.elastic_net_model.l1_ratio_)

        # Feature importance
        coefs = np.abs(self.elastic_net_model.coef_)
        self.elastic_net_importance = {
            name: float(coefs[i])
            for i, name in enumerate(self.feature_names)
        }

        zero_mask = self.elastic_net_model.coef_ == 0.0
        metrics["n_features_selected"] = int((~zero_mask).sum())

        log(self.log_path,
            f"[ElasticNet] Done - best_alpha={metrics['best_alpha']:.6f}, "
            f"best_l1_ratio={metrics['best_l1_ratio']:.2f}, "
            f"R2={metrics['r2']:.4f}, "
            f"features kept={metrics['n_features_selected']}")
        print_metrics(metrics, model_name="Elastic Net")

        return metrics

    # --------------------------------------------------------------------- #
    # Combined fitting
    # --------------------------------------------------------------------- #

    def fit_all(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Run all three regularizers and select the best by R².

        After fitting, the analyser sets ``self.best_model`` and
        ``self.best_importance`` so that downstream consumers can query
        selected features or skill-impact scores.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)

        Returns
        -------
        dict
            Summary containing ``all_metrics``, ``best_regularization``,
            ``best_r2``, ``skill_importance`` (sorted desc), and
            ``lasso_zeroed_features``.
        """
        log(self.log_path, "=" * 60)
        log(self.log_path, "  Running ALL regularization models")
        log(self.log_path, "=" * 60)

        # ---- Fit individual models ------------------------------------ #
        lasso_metrics = self.fit_lasso(X, y)
        ridge_metrics = self.fit_ridge(X, y)
        en_metrics = self.fit_elastic_net(X, y)

        all_metrics = {
            "lasso": lasso_metrics,
            "ridge": ridge_metrics,
            "elastic_net": en_metrics,
        }

        # ---- Pick the best by R² -------------------------------------- #
        candidates = [
            ("lasso", lasso_metrics["r2"], self.lasso_model, self.lasso_importance),
            ("ridge", ridge_metrics["r2"], self.ridge_model, self.ridge_importance),
            ("elastic_net", en_metrics["r2"], self.elastic_net_model,
             self.elastic_net_importance),
        ]
        best_name, best_r2, best_model_obj, best_imp = max(
            candidates, key=lambda t: t[1]
        )

        self.best_model = best_model_obj
        self.best_model_name = best_name
        self.best_importance = best_imp
        self.best_r2 = best_r2

        # Sorted skill importance (desc)
        skill_importance = dict(
            sorted(self.best_importance.items(), key=lambda x: x[1], reverse=True)
        )

        log(self.log_path,
            f"[fit_all] Best regularizer: {best_name} (R2={best_r2:.4f})")

        # ---- Print skill ranking -------------------------------------- #
        print_skill_ranking(skill_importance, top_n=20)

        # Lasso zeroed features (for reporting even when Lasso isn't best)
        lasso_zeroed = lasso_metrics.get("zeroed_features", [])

        summary: dict[str, Any] = {
            "all_metrics": all_metrics,
            "best_regularization": best_name,
            "best_r2": float(best_r2),
            "skill_importance": skill_importance,
            "lasso_zeroed_features": lasso_zeroed,
        }

        log(self.log_path, "[fit_all] Summary complete.")
        return summary

    # --------------------------------------------------------------------- #
    # Post-fit queries
    # --------------------------------------------------------------------- #

    def get_selected_features(self, threshold: float = 1e-6) -> list[str]:
        """Return features whose absolute coefficient exceeds *threshold*.

        Only meaningful after :meth:`fit_all` has been called.

        Parameters
        ----------
        threshold : float
            Minimum absolute coefficient to be considered "selected".

        Returns
        -------
        list[str]
            Names of features with non-zero coefficients in the best model.
        """
        if self.best_model is None:
            log(self.log_path, "[get_selected_features] WARNING – no model "
                               "fitted yet; returning all features.")
            return list(self.feature_names)

        coefs = np.abs(self.best_model.coef_)
        return [
            name for i, name in enumerate(self.feature_names)
            if coefs[i] > threshold
        ]

    def get_skill_impact_scores(self) -> dict[str, float]:
        """Normalise the best model's importance scores to the [0, 1] range.

        Returns
        -------
        dict[str, float]
            Mapping of ``feature_name → normalised_impact``.
        """
        if not self.best_importance:
            log(self.log_path, "[get_skill_impact_scores] WARNING – no "
                               "importance data; returning empty dict.")
            return {}

        scores = self.best_importance.copy()
        min_val = min(scores.values())
        max_val = max(scores.values())

        if max_val - min_val < 1e-12:
            # All scores are effectively identical → uniform mapping
            return {k: 0.5 for k in scores}

        return {
            k: (v - min_val) / (max_val - min_val)
            for k, v in scores.items()
        }

    # --------------------------------------------------------------------- #
    # Persistence
    # --------------------------------------------------------------------- #

    def save(self, model_dir: str = "models") -> str:
        """Save the best model to disk.

        Parameters
        ----------
        model_dir : str
            Target directory (created if it does not exist).

        Returns
        -------
        str
            Absolute path of the saved ``.joblib`` file.
        """
        if self.best_model is None:
            raise RuntimeError("No model has been fitted yet.  Call "
                               "fit_all() or an individual fit_*() method first.")

        model_name = f"regularization_best_{self.best_model_name}"
        path = save_model(self.best_model, model_name, model_dir)
        log(self.log_path,
            f"[save] Best regularizer saved to {path}")
        return path

    def load(self, model_dir: str = "models") -> None:
        """Load a previously saved best model from disk.

        Attempts each regularizer name until a file is found.

        Parameters
        ----------
        model_dir : str
            Directory containing the serialised model.
        """
        for name in ("lasso", "ridge", "elastic_net"):
            candidate = os.path.join(model_dir,
                                     f"regularization_best_{name}.joblib")
            if os.path.isfile(candidate):
                self.best_model = joblib.load(candidate)
                self.best_model_name = name
                log(self.log_path,
                    f"[load] Loaded regularizer '{name}' from {candidate}")
                return

        raise FileNotFoundError(
            f"No saved regularization model found in {model_dir}. "
            f"Expected a file matching 'regularization_best_*.joblib'."
        )

    # --------------------------------------------------------------------- #
    # Parameters vs Hyperparameters demonstrator
    # --------------------------------------------------------------------- #

    def extract_parameters_vs_hyperparameters(self) -> dict:
        """
        Explicitly separates PARAMETERS (learned from data)
        from HYPERPARAMETERS (set before training).

        This distinction is fundamental to supervised learning:
        - You SET hyperparameters (alpha, C, max_depth) before training begins
        - The model LEARNS parameters (weights, coefficients) during training
        - Training = finding parameters that minimize the loss function
          given fixed hyperparameters

        The key insight: Lasso's L1 penalty can drive coefficients to exactly
        zero (feature selection), while Ridge's L2 penalty shrinks all
        coefficients toward zero but never eliminates them.

        Returns
        -------
        dict
            Contains hyperparameters and learned parameters for both Lasso
            and Ridge models, plus a key insight comparing them.

        Raises
        ------
        RuntimeError
            If fit_all() has not been called yet.
        """
        if self.lasso_model is None:
            raise RuntimeError("Call fit_all() before this method.")

        return {
            "lasso": {
                "hyperparameters": {
                    "alpha": float(self.lasso_model.alpha_),
                    "max_iter": self.lasso_model.max_iter,
                    "selection": self.lasso_model.selection,
                },
                "parameters_learned": {
                    # These are what gradient descent actually found
                    "n_coefficients":      len(self.lasso_model.coef_),
                    "n_nonzero":           int(np.sum(self.lasso_model.coef_ != 0)),
                    "n_zeroed_out":        int(np.sum(self.lasso_model.coef_ == 0)),
                    "largest_coef":        float(np.max(np.abs(self.lasso_model.coef_))),
                    "intercept":           float(self.lasso_model.intercept_),
                    "top_5_features":      sorted(
                        self.lasso_importance.items(),
                        key=lambda x: x[1], reverse=True
                    )[:5],
                },
            },
            "ridge": {
                "hyperparameters": {
                    "alpha": float(self.ridge_model.alpha_),
                    "solver": "auto",
                },
                "parameters_learned": {
                    "n_coefficients": len(self.ridge_model.coef_),
                    "n_nonzero":      int(np.sum(self.ridge_model.coef_ != 0)),
                    "n_zeroed_out":   0,   # Ridge never zeros — key difference from Lasso
                    "largest_coef":   float(np.max(np.abs(self.ridge_model.coef_))),
                    "intercept":      float(self.ridge_model.intercept_),
                },
            },
            "key_insight": (
                "Lasso zeroed out "
                f"{int(np.sum(self.lasso_model.coef_ == 0))} of "
                f"{len(self.lasso_model.coef_)} features. "
                "Ridge kept all. This IS the L1 vs L2 difference in action."
            ),
        }

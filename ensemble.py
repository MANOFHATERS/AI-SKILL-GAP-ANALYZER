"""
Step 5: Ensemble Learning — Random Forest + XGBoost.

This module implements a dual-model ensemble that combines a
:class:`~sklearn.ensemble.RandomForestClassifier` / `Regressor` with
XGBoost equivalents for both binary classification (job-readiness) and
continuous regression (readiness-score prediction).

Key capabilities:
* Per-model cross-validation (StratifiedKFold for classification)
* Weighted feature-importance blending (40 % RF, 60 % XGB)
* Full evaluation suite: accuracy, precision, recall, F1, AUC-ROC,
  MSE, RMSE, MAE, R²
* Model persistence via ``joblib``

Author: AI Career & Skill Gap Analyzer
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

# ---------------------------------------------------------------------------
# XGBoost — graceful import (the library may not be installed)
# ---------------------------------------------------------------------------
try:
    from xgboost import XGBClassifier, XGBRegressor

    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False
    XGBClassifier = None  # type: ignore[assignment, misc]
    XGBRegressor = None  # type: ignore[assignment, misc]

from config import ENSEMBLE_CONFIG, GENERAL_CONFIG
from utils import load_model, log, print_metrics, save_model


# ═══════════════════════════════════════════════════════════════════════════
#  EnsembleModel
# ═══════════════════════════════════════════════════════════════════════════

class EnsembleModel:
    """Weighted ensemble of Random Forest and XGBoost.

    Trains **both** a classifier (``is_job_ready``) and a regressor
    (``readiness_score``) for each sub-model, then blends predictions
    with configurable weights (default: RF 0.4, XGB 0.6).

    Parameters
    ----------
    log_path : str | None
        Optional path to a log file created by :func:`utils.setup_logging`.
        If ``None`` the helper still works but uses the default log path.
    """

    # ── construction ──────────────────────────────────────────────────────
    def __init__(self, log_path: Optional[str] = None) -> None:
        self.log_path: Optional[str] = log_path

        # Model instances (populated during fit)
        self.rf_classifier: Optional[RandomForestClassifier] = None
        self.rf_regressor: Optional[RandomForestRegressor] = None
        self.xgb_classifier: Optional[Any] = None  # XGBClassifier or None
        self.xgb_regressor: Optional[Any] = None    # XGBRegressor or None

        # Feature importance (set after fitting)
        self.feature_importance: Dict[str, float] = {}

        # Fitted flag
        self.is_fitted: bool = False

        # Stored evaluation metrics (populated by :meth:`evaluate`)
        self.evaluation_metrics: Dict[str, float] = {}

        # Cross-validation results (for inspection)
        self.rf_cv_scores: Optional[np.ndarray] = None
        self.xgb_cv_scores: Optional[np.ndarray] = None

        self._log(f"[EnsembleModel] initialised  (xgboost={'available' if _XGBOOST_AVAILABLE else 'NOT available'})")

    # ── internal: Random Forest ────────────────────────────────────────────
    def _fit_random_forest(
        self,
        X: np.ndarray,
        y_class: np.ndarray,
        y_reg: np.ndarray,
    ) -> None:
        """Train Random Forest classifier *and* regressor with cross-validation."""
        self._log("[EnsembleModel._fit_random_forest] Training Random Forest models ...")

        rf_cfg = ENSEMBLE_CONFIG["random_forest"]

        # ── Classifier ──
        self.rf_classifier = RandomForestClassifier(
            n_estimators=rf_cfg["n_estimators"],
            max_depth=rf_cfg["max_depth"],
            min_samples_split=rf_cfg["min_samples_split"],
            min_samples_leaf=rf_cfg["min_samples_leaf"],
            max_features=rf_cfg["max_features"],
            bootstrap=rf_cfg["bootstrap"],
            class_weight=rf_cfg["class_weight"],
            n_jobs=rf_cfg["n_jobs"],
            random_state=rf_cfg["random_state"],
        )
        self.rf_classifier.fit(X, y_class)

        train_acc = accuracy_score(y_class, self.rf_classifier.predict(X))
        self._log(f"[RF Classifier] training accuracy = {train_acc:.4f}")

        # Stratified K-Fold cross-validation
        cv_folds = GENERAL_CONFIG["cv_folds"]
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=GENERAL_CONFIG["random_state"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_scores = cross_val_score(
                self.rf_classifier, X, y_class,
                cv=cv, scoring="f1", n_jobs=rf_cfg["n_jobs"],
            )
        self.rf_cv_scores = cv_scores
        self._log(
            f"[RF Classifier] CV F1 scores : {cv_scores}"
            f"\n[RF Classifier] CV F1 mean   : {cv_scores.mean():.4f}  (+/- {cv_scores.std():.4f})"
        )

        # ── Regressor ──
        self.rf_regressor = RandomForestRegressor(
            n_estimators=rf_cfg["n_estimators"],
            max_depth=rf_cfg["max_depth"],
            min_samples_split=rf_cfg["min_samples_split"],
            min_samples_leaf=rf_cfg["min_samples_leaf"],
            max_features=rf_cfg["max_features"],
            bootstrap=rf_cfg["bootstrap"],
            n_jobs=rf_cfg["n_jobs"],
            random_state=rf_cfg["random_state"],
        )
        self.rf_regressor.fit(X, y_reg)

        rf_train_rmse = np.sqrt(mean_squared_error(y_reg, self.rf_regressor.predict(X)))
        self._log(f"[RF Regressor] training RMSE = {rf_train_rmse:.4f}")

    # ── internal: XGBoost ─────────────────────────────────────────────────
    def _fit_xgboost(
        self,
        X: np.ndarray,
        y_class: np.ndarray,
        y_reg: np.ndarray,
    ) -> None:
        """Train XGBoost classifier *and* regressor with cross-validation.

        If ``xgboost`` is not installed the method logs a warning and leaves
        ``self.xgb_classifier`` / ``self.xgb_regressor`` as ``None``.
        """
        if not _XGBOOST_AVAILABLE:
            self._log("[EnsembleModel._fit_xgboost] WARNING - xgboost is NOT installed. "
                "Skipping XGBoost training.  Install it with: pip install xgboost")
            return

        self._log("[EnsembleModel._fit_xgboost] Training XGBoost models ...")

        xgb_cfg = ENSEMBLE_CONFIG["xgboost"]

        # Compute scale_pos_weight for class imbalance:
        #   ratio = #negative / #positive
        n_neg = (y_class == 0).sum()
        n_pos = (y_class == 1).sum()
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
        self._log(f"[XGB] scale_pos_weight = {scale_pos_weight:.4f}  "
            f"(neg={n_neg}, pos={n_pos})")

        # Suppress harmless XGBoost warnings
        warnings.filterwarnings("ignore", category=FutureWarning)

        # ── Classifier ──
        xgb_params = {
            "n_estimators": xgb_cfg["n_estimators"],
            "max_depth": xgb_cfg["max_depth"],
            "learning_rate": xgb_cfg["learning_rate"],
            "subsample": xgb_cfg["subsample"],
            "colsample_bytree": xgb_cfg["colsample_bytree"],
            "reg_alpha": xgb_cfg["reg_alpha"],
            "reg_lambda": xgb_cfg["reg_lambda"],
            "eval_metric": xgb_cfg["eval_metric"],
            "n_jobs": xgb_cfg["n_jobs"],
            "random_state": xgb_cfg["random_state"],
            "scale_pos_weight": scale_pos_weight,
        }
        # NEW-4 FIX: use_label_encoder was removed from config.py (Bug 11 fix).
        # The version guard below referenced xgb_cfg["use_label_encoder"] which no
        # longer exists, causing a KeyError on XGBoost <2.0.  Removed entirely.
        # XGBoost >=1.6 works without use_label_encoder; just don't pass it.

        self.xgb_classifier = XGBClassifier(**xgb_params)
        self.xgb_classifier.fit(X, y_class)

        train_acc = accuracy_score(y_class, self.xgb_classifier.predict(X))
        self._log(f"[XGB Classifier] training accuracy = {train_acc:.4f}")

        # Cross-validation
        cv_folds = GENERAL_CONFIG["cv_folds"]
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=GENERAL_CONFIG["random_state"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_scores = cross_val_score(
                self.xgb_classifier, X, y_class,
                cv=cv, scoring="f1", n_jobs=xgb_cfg["n_jobs"],
            )
        self.xgb_cv_scores = cv_scores
        self._log(
            f"[XGB Classifier] CV F1 scores : {cv_scores}"
            f"\n[XGB Classifier] CV F1 mean   : {cv_scores.mean():.4f}  (+/- {cv_scores.std():.4f})"
        )

        # ── Regressor ──
        self.xgb_regressor = XGBRegressor(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample=xgb_cfg["subsample"],
            colsample_bytree=xgb_cfg["colsample_bytree"],
            reg_alpha=xgb_cfg["reg_alpha"],
            reg_lambda=xgb_cfg["reg_lambda"],
            n_jobs=xgb_cfg["n_jobs"],
            random_state=xgb_cfg["random_state"],
        )
        self.xgb_regressor.fit(X, y_reg)

        xgb_train_rmse = np.sqrt(mean_squared_error(y_reg, self.xgb_regressor.predict(X)))
        self._log(f"[XGB Regressor] training RMSE = {xgb_train_rmse:.4f}")

    # ── public: fit ───────────────────────────────────────────────────────
    def fit(
        self,
        X: np.ndarray,
        y_class: np.ndarray,
        y_reg: np.ndarray,
    ) -> "EnsembleModel":
        """Train the full ensemble (RF + XGBoost).

        Parameters
        ----------
        X : np.ndarray, shape ``(n_samples, n_features)``
        y_class : np.ndarray, shape ``(n_samples,)``
            Binary classification target (0 / 1).
        y_reg : np.ndarray, shape ``(n_samples,)``
            Continuous regression target.

        Returns
        -------
        EnsembleModel
            ``self`` for method chaining.
        """
        # FIX LOW-3: cast to int before np.bincount — SMOTE can return float64
        # y_class. np.bincount requires non-negative integers. y_class is always
        # {0, 1} in this pipeline but the cast guarantees it.
        self._log(f"[EnsembleModel.fit] X shape = {X.shape}, "
            f"y_class distribution = {np.bincount(y_class.astype(int))}, "
            f"y_reg range = [{y_reg.min():.4f}, {y_reg.max():.4f}]")

        # Train Random Forest
        self._fit_random_forest(X, y_class, y_reg)

        # Train XGBoost (graceful fallback if not installed)
        self._fit_xgboost(X, y_class, y_reg)

        # Compute blended feature importance
        self._compute_feature_importance(X.shape[1])

        # Mark as fitted so evaluate() won't raise
        self.is_fitted = True

        # Quick in-sample evaluation
        self._log("[EnsembleModel.fit] Running in-sample evaluation ...")
        self.evaluate(X, y_class, y_reg)

        self._log("[EnsembleModel.fit] Ensemble training complete.")
        return self

    # ── feature importance ────────────────────────────────────────────────
    def _compute_feature_importance(self, n_features: int) -> None:
        """Compute weighted average of RF and XGB feature importances.

        Weights: 40 % Random Forest, 60 % XGBoost (XGB typically provides
        more calibrated importance when available).  If XGBoost was not
        trained, the weight falls entirely on RF (100 %).

        The result is normalised so that importances sum to 1 and stored
        with ``feature_{i}`` keys (replaceable via :meth:`set_feature_names`).
        """
        importance = np.zeros(n_features, dtype=np.float64)

        has_rf = self.rf_classifier is not None
        has_xgb = self.xgb_classifier is not None

        if has_rf and has_xgb:
            rf_imp = self.rf_classifier.feature_importances_  # type: ignore[union-attr]
            xgb_imp = self.xgb_classifier.feature_importances_  # type: ignore[union-attr]
            importance = 0.4 * rf_imp + 0.6 * xgb_imp
            self._log("[feature_importance] blended  RF (40 %) + XGB (60 %)")
        elif has_rf:
            importance = self.rf_classifier.feature_importances_  # type: ignore[union-attr]
            self._log("[feature_importance] using RF only (XGB not available)")
        elif has_xgb:
            importance = self.xgb_classifier.feature_importances_  # type: ignore[union-attr]
            self._log("[feature_importance] using XGB only")
        else:
            self._log("[feature_importance] WARNING - no models available; importance all zeros")
            importance = np.zeros(n_features, dtype=np.float64)

        # Normalise to sum to 1
        total = importance.sum()
        if total > 0:
            importance = importance / total

        self.feature_importance = {f"feature_{i}": float(importance[i]) for i in range(n_features)}
        self._log(f"[feature_importance] computed for {n_features} features  "
            f"(top-5: {sorted(importance, reverse=True)[:5]})")

    def set_feature_names(self, feature_names: List[str]) -> None:
        """Replace ``feature_{i}`` keys with human-readable feature names.

        The dictionary is re-sorted by descending importance so that the
        most predictive features appear first.

        Parameters
        ----------
        feature_names : list[str]
            Must have the same length as the number of features used
            during :meth:`fit`.
        """
        n_current = len(self.feature_importance)
        if len(feature_names) != n_current:
            self._log(f"[set_feature_names] WARNING - length mismatch "
                f"(names={len(feature_names)}, features={n_current}). Skipping.")
            return

        renamed: Dict[str, float] = {}
        for i, name in enumerate(feature_names):
            key = f"feature_{i}"
            if key in self.feature_importance:
                renamed[name] = self.feature_importance[key]

        # Sort descending by importance
        self.feature_importance = dict(
            sorted(renamed.items(), key=lambda kv: kv[1], reverse=True)
        )
        self._log(f"[set_feature_names] replaced keys; top-3: "
            f"{list(self.feature_importance.keys())[:3]}")

    # ── predictions ───────────────────────────────────────────────────────
    def predict_readiness_score(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous readiness scores via weighted ensemble.

        Each sub-model's regression prediction is blended:
        ``0.4 * rf + 0.6 * xgb`` (falls back to whichever is available).

        Scores are clipped to [0, 1].

        Parameters
        ----------
        X : np.ndarray

        Returns
        -------
        np.ndarray of shape ``(n_samples,)``
        """
        self._check_fitted()

        preds: np.ndarray = np.zeros(X.shape[0], dtype=np.float64)

        has_rf = self.rf_regressor is not None
        has_xgb = self.xgb_regressor is not None

        if has_rf and has_xgb:
            preds = 0.4 * self.rf_regressor.predict(X) + 0.6 * self.xgb_regressor.predict(X)
        elif has_rf:
            preds = self.rf_regressor.predict(X).ravel()  # type: ignore[union-attr]
        elif has_xgb:
            preds = self.xgb_regressor.predict(X).ravel()  # type: ignore[union-attr]
        else:
            self._log("[predict_readiness_score] WARNING - no regressor available; returning zeros")
            return np.zeros(X.shape[0])

        return np.clip(preds, 0.0, 1.0)

    def predict_class(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary job-readiness labels.

        ISSUE-8 FIX: The original implementation thresholded the regressor
        score (predict_readiness_score) at 0.5 to produce class predictions.
        This caused an inconsistency: classification metrics (accuracy, F1)
        used regressor-thresholded labels while AUC-ROC used classifier
        probabilities from rf_classifier.predict_proba().  Both metrics
        must come from the same predictor for the evaluation to be coherent.

        New logic:
        1. Prefer rf_classifier (or xgb_classifier) class predictions, which
           are the outputs of the models TRAINED on the classification target.
        2. Fall back to regressor-thresholded predictions ONLY when no
           classifier models are available (and log a warning).

        The *threshold* parameter is kept for API compatibility but is only
        used in the fallback path.

        Parameters
        ----------
        X : np.ndarray
        threshold : float, default 0.5
            Used ONLY in fallback mode (no classifier available).

        Returns
        -------
        np.ndarray of int
        """
        self._check_fitted()

        # Primary path: use classifier models directly
        if self.rf_classifier is not None:
            return self.rf_classifier.predict(X).astype(int)
        if self.xgb_classifier is not None:
            return self.xgb_classifier.predict(X).astype(int)

        # Fallback: no classifier available — threshold regressor score
        self._log(
            "[predict_class] WARNING: no classifier trained; falling back to "
            "regressor threshold (ISSUE-8). Classification metrics may be misleading."
        )
        scores = self.predict_readiness_score(X)
        return (scores >= threshold).astype(int)

    def predict_detailed(
        self,
        X: np.ndarray,
        threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Return a list of per-sample prediction dicts.

        Each dict contains:
        * ``score``          — continuous readiness score [0, 1]
        * ``percentage``     — score as percentage string
        * ``is_job_ready``   — boolean
        * ``label``          — ``"Job Ready"`` or ``"Not Ready"``
        """
        scores = self.predict_readiness_score(X)
        results: List[Dict[str, Any]] = []
        for s in scores:
            ready = bool(s >= threshold)
            results.append({
                "score": round(float(s), 4),
                "percentage": f"{s * 100:.1f}%",
                "is_job_ready": ready,
                "label": "Job Ready" if ready else "Not Ready",
            })
        return results

    # ── evaluation ────────────────────────────────────────────────────────
    def evaluate(
        self,
        X: np.ndarray,
        y_class: np.ndarray,
        y_reg: np.ndarray,
    ) -> Dict[str, float]:
        """Compute comprehensive evaluation metrics on the given data.

        Classification metrics
        ~~~~~~~~~~~~~~~~~~~~~~~
        * accuracy, precision, recall, f1
        * auc_roc

        Regression metrics
        ~~~~~~~~~~~~~~~~~~~
        * mse, rmse, mae, r2

        Returns
        -------
        dict[str, float]
        """
        self._check_fitted()

        y_pred_class = self.predict_class(X)
        y_pred_reg = self.predict_readiness_score(X)

        # --- Classification ---
        acc = accuracy_score(y_class, y_pred_class)
        prec = precision_score(y_class, y_pred_class, zero_division=0)
        rec = recall_score(y_class, y_pred_class, zero_division=0)
        f1 = f1_score(y_class, y_pred_class, zero_division=0)

        # NEW-8 FIX: AUC-ROC must use classifier probabilities, NOT regression scores.
        # predict_readiness_score() is a blended regressor (trained on salary/cosine
        # targets), not calibrated for the binary classification task.
        # Use rf_classifier.predict_proba() which IS trained on y_class.
        try:
            if self.rf_classifier is not None:
                y_proba_pos = self.rf_classifier.predict_proba(X)[:, 1]
            elif self.xgb_classifier is not None:
                y_proba_pos = self.xgb_classifier.predict_proba(X)[:, 1]
            else:
                y_proba_pos = y_pred_reg   # last-resort fallback
            auc_roc = roc_auc_score(y_class, y_proba_pos)
        except ValueError:
            # Only one class present in y_class
            self._log("[evaluate] Cannot compute AUC-ROC (single class in y_class). Setting to 0.0")
            auc_roc = 0.0

        # --- Regression ---
        mse = mean_squared_error(y_reg, y_pred_reg)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_reg, y_pred_reg)
        r2 = r2_score(y_reg, y_pred_reg)

        metrics: Dict[str, float] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc_roc": auc_roc,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
        }
        self.evaluation_metrics = metrics

        self._log("[EnsembleModel.evaluate] Classification metrics:")
        self._log(f"  accuracy  = {acc:.4f}")
        self._log(f"  precision = {prec:.4f}")
        self._log(f"  recall    = {rec:.4f}")
        self._log(f"  f1        = {f1:.4f}")
        self._log(f"  auc_roc   = {auc_roc:.4f}")

        self._log("[EnsembleModel.evaluate] Regression metrics:")
        self._log(f"  mse  = {mse:.4f}")
        self._log(f"  rmse = {rmse:.4f}")
        self._log(f"  mae  = {mae:.4f}")
        self._log(f"  r2   = {r2:.4f}")

        print_metrics(metrics, model_name="Ensemble (RF + XGB)")
        return metrics

    # ── persistence ───────────────────────────────────────────────────────
    def save(self, model_dir: str) -> None:
        """Save all trained models and metadata to *model_dir*.

        Files created:
        * ``ensemble_rf_classifier.joblib``
        * ``ensemble_rf_regressor.joblib``
        * ``ensemble_xgb_classifier.joblib`` (if XGBoost was trained)
        * ``ensemble_xgb_regressor.joblib``  (if XGBoost was trained)
        * ``ensemble_feature_importance.joblib``
        * ``ensemble_evaluation_metrics.joblib``
        """
        self._check_fitted()
        os.makedirs(model_dir, exist_ok=True)

        # ISSUE-4 FIX: save_model(obj, name, model_dir) already joins model_dir+name.
        # The original code passed os.path.join(model_dir, "name") as the name arg,
        # producing paths like models/models/name.joblib.  Now pass bare names only.
        if self.rf_classifier is not None:
            save_model(self.rf_classifier, "ensemble_rf_classifier", model_dir)
        if self.rf_regressor is not None:
            save_model(self.rf_regressor, "ensemble_rf_regressor", model_dir)
        if self.xgb_classifier is not None:
            save_model(self.xgb_classifier, "ensemble_xgb_classifier", model_dir)
        if self.xgb_regressor is not None:
            save_model(self.xgb_regressor, "ensemble_xgb_regressor", model_dir)

        save_model(self.feature_importance, "ensemble_feature_importance", model_dir)
        save_model(self.evaluation_metrics, "ensemble_evaluation_metrics", model_dir)

        # Also save CV scores if available
        if self.rf_cv_scores is not None:
            save_model(self.rf_cv_scores, "ensemble_rf_cv_scores", model_dir)
        if self.xgb_cv_scores is not None:
            save_model(self.xgb_cv_scores, "ensemble_xgb_cv_scores", model_dir)

        self._log(f"[EnsembleModel.save] All artefacts saved to {model_dir}")

    def load(self, model_dir: str) -> "EnsembleModel":
        """Load previously saved models from *model_dir*.

        Returns
        -------
        EnsembleModel
            ``self`` for method chaining.
        """
        self._log(f"[EnsembleModel.load] Loading artefacts from {model_dir} ...")

        def _try_load(name: str) -> Any:
            path = os.path.join(model_dir, f"{name}.joblib")
            if os.path.exists(path):
                return load_model(name, model_dir)
            self._log(f"[EnsembleModel.load] {name}.joblib not found - skipping")
            return None

        self.rf_classifier = _try_load("ensemble_rf_classifier")
        self.rf_regressor = _try_load("ensemble_rf_regressor")
        self.xgb_classifier = _try_load("ensemble_xgb_classifier")
        self.xgb_regressor = _try_load("ensemble_xgb_regressor")
        self.feature_importance = _try_load("ensemble_feature_importance") or {}
        self.evaluation_metrics = _try_load("ensemble_evaluation_metrics") or {}

        cv_rf = _try_load("ensemble_rf_cv_scores")
        if cv_rf is not None:
            self.rf_cv_scores = cv_rf
        cv_xgb = _try_load("ensemble_xgb_cv_scores")
        if cv_xgb is not None:
            self.xgb_cv_scores = cv_xgb

        # Determine if at least one model was loaded
        self.is_fitted = (
            self.rf_classifier is not None
            or self.rf_regressor is not None
            or self.xgb_classifier is not None
            or self.xgb_regressor is not None
        )

        if self.is_fitted:
            self._log(f"[EnsembleModel.load] Models loaded successfully from {model_dir}")
        else:
            self._log(f"[EnsembleModel.load] WARNING - no model files found in {model_dir}")

        return self

    # ── helpers ───────────────────────────────────────────────────────────
    def _log(self, message: str) -> None:
        """Write *message* to the log file (if a log_path is set) and stdout."""
        if self.log_path:
            log(self.log_path, message)
        else:
            print(message)

    def _check_fitted(self) -> None:
        """Raise ``RuntimeError`` if the model has not been fitted."""
        if not self.is_fitted:
            raise RuntimeError(
                "EnsembleModel has not been fitted yet.  Call .fit() or .load() first."
            )

    def get_feature_importance_summary(self, top_n: int = 15) -> Dict[str, float]:
        """Return the *top_n* most important features.

        Parameters
        ----------
        top_n : int
            Number of features to return (sorted descending).

        Returns
        -------
        dict[str, float]
        """
        self._check_fitted()
        sorted_imp = sorted(
            self.feature_importance.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return dict(sorted_imp[:top_n])

    def summary(self) -> str:
        """Return a human-readable summary string of the ensemble state."""
        # NEW-14 FIX: replaced Unicode checkmarks (✓/✗) with ASCII [YES]/[NO]
        # to prevent UnicodeEncodeError on Windows CP1252 terminals.
        lines = [
            "EnsembleModel Summary",
            "-" * 40,
            f"  Fitted           : {self.is_fitted}",
            f"  RF Classifier    : {'[YES]' if self.rf_classifier is not None else '[NO]'}",
            f"  RF Regressor     : {'[YES]' if self.rf_regressor is not None else '[NO]'}",
            f"  XGB Classifier   : {'[YES]' if self.xgb_classifier is not None else '[NO]'}",
            f"  XGB Regressor    : {'[YES]' if self.xgb_regressor is not None else '[NO]'}",
            f"  Features         : {len(self.feature_importance)}",
        ]

        # BUG-7 FIX: Moved CV score lines out of the list literal so the
        # conditional is a plain if/else block — easier to read and debug.
        if self.rf_cv_scores is not None:
            lines.append(f"  RF CV F1 (mean)  : {self.rf_cv_scores.mean():.4f}")
        else:
            lines.append("  RF CV F1         : N/A")

        if self.xgb_cv_scores is not None:
            lines.append(f"  XGB CV F1 (mean) : {self.xgb_cv_scores.mean():.4f}")
        else:
            lines.append("  XGB CV F1        : N/A")


        if self.evaluation_metrics:
            lines.append("-" * 40)   # ISSUE-22 FIX: was U+2500 ─ (UnicodeEncodeError on Windows CP1252)
            lines.append("  Evaluation Metrics (last):")
            for k, v in self.evaluation_metrics.items():
                lines.append(f"    {k:<12} = {v:.4f}")

        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
#  DecisionTreeRegularizer
# ═══════════════════════════════════════════════════════════════════════════

class DecisionTreeRegularizer:
    """
    Explicitly demonstrates how regularization works in decision trees
    by training the same tree with different constraint levels
    and measuring overfitting at each level.

    In a decision tree, regularization means constraining the tree structure:
      - max_depth        → limits how deep the tree can grow (like L-infinity constraint)
      - min_samples_leaf → minimum support per leaf (like L2 smoothing)
      - ccp_alpha        → cost-complexity pruning (explicit regularization term)

    Without regularization → tree memorizes training data → 100% train accuracy
    With regularization  → tree generalizes better → smaller train-test gap
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        # ISSUE-18 FIX: This split is made from whatever data is passed in
        # (typically the pipeline's TRAINING set, not the final test set).
        # So X_te/y_te here is a VALIDATION holdout of training data —
        # NOT the pipeline's real held-out test set.
        # Results must be labelled 'val_acc', not 'test_acc', to avoid
        # misleading anyone reading the summary.
        from sklearn.model_selection import train_test_split
        self.X_tr, self.X_val, self.y_tr, self.y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    def compare_regularization_levels(self) -> list:
        """
        Train Decision Trees with increasing regularization levels.

        Each parameter below IS a regularization knob:
          max_depth        -> L-infinity constraint on tree structure
          min_samples_leaf -> minimum support per leaf (like L2 smoothing)
          ccp_alpha        -> cost-complexity pruning (explicit regularization term)

        ISSUE-18 NOTE: train_acc and val_acc are BOTH computed on subsets of
        whatever data was passed to __init__() (typically the pipeline training
        set). val_acc is an internal 20% validation holdout -- NOT the
        pipeline's real test set. The key is named 'val_acc' (not 'test_acc')
        to prevent confusion in the printed summary.

        Returns
        -------
        list[dict]
            Each dict contains config name, n_leaves, train_acc, val_acc,
            and overfit_gap.
        """
        from sklearn.tree import DecisionTreeClassifier

        configs = [
            # No regularization -> pure overfit
            {"label": "No regularization",
             "max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.0},
            # Depth only
            {"label": "max_depth=5",
             "max_depth": 5,    "min_samples_leaf": 1, "ccp_alpha": 0.0},
            # Depth + leaf size
            {"label": "max_depth=5, min_leaf=5",
             "max_depth": 5,    "min_samples_leaf": 5, "ccp_alpha": 0.0},
            # Cost-complexity pruning (most rigorous regularization)
            {"label": "ccp_alpha=0.01",
             "max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.01},
            # All combined
            {"label": "All regularizers combined",
             "max_depth": 5,    "min_samples_leaf": 5, "ccp_alpha": 0.005},
        ]

        results = []
        for cfg in configs:
            dt = DecisionTreeClassifier(
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                ccp_alpha=cfg["ccp_alpha"],
                random_state=42,
            )
            dt.fit(self.X_tr, self.y_tr)
            train_acc = dt.score(self.X_tr, self.y_tr)
            val_acc   = dt.score(self.X_val, self.y_val)  # ISSUE-18: renamed
            results.append({
                "config":      cfg["label"],
                "n_leaves":    dt.get_n_leaves(),
                "train_acc":   round(train_acc, 4),
                "val_acc":     round(val_acc,   4),   # renamed from test_acc
                "overfit_gap": round(train_acc - val_acc, 4),
            })
        return results

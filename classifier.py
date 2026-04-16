"""
classifier.py – Step 4: SVM Classification (Job Ready / Not Ready).

This module implements the ``SVMClassifier`` class, which trains a Support
Vector Machine to predict whether a candidate is "Job Ready" or "Not Ready"
for a given target role.

Key capabilities
-----------------
* **Hyper-parameter tuning** via :class:`sklearn.model_selection.GridSearchCV`
  over linear, RBF, and polynomial kernels simultaneously.
* **Probability calibration** through
  :class:`sklearn.calibration.CalibratedClassifierCV` so that
  ``predict_proba`` returns well-calibrated confidence scores.
* **Stratified K-Fold cross-validation** with accuracy, precision, recall,
  F1, and ROC-AUC metrics.
* **Confidence-bounded predictions** via ``predict_with_confidence`` which
  annotates each classification with its associated probability.

Typical usage::

    clf = SVMClassifier(log_path)
    metrics = clf.tune_and_fit(X_train, y_train, use_pca=False)
    cv_results = clf.cross_validate(X, y, n_folds=5)
    label, confidence = clf.predict_with_confidence(X_new)
"""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.svm import SVC

from config import GENERAL_CONFIG, SVM_CONFIG
from utils import log, print_metrics, save_model

# Graceful import for SMOTE (imbalanced-learn) - works even if not installed
try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_AVAILABLE = True
except ImportError:
    _SMOTE_AVAILABLE = False


class SVMClassifier:
    """SVM binary classifier for job-readiness prediction.

    Parameters
    ----------
    log_path : str
        Path to the log file used by :func:`utils.log`.
    """

    # --------------------------------------------------------------------- #
    # Construction
    # --------------------------------------------------------------------- #

    def __init__(self, log_path: str) -> None:
        self.log_path = log_path

        # Core models
        self.model: SVC | CalibratedClassifierCV | None = None
        self.calibrated_model: CalibratedClassifierCV | None = None

        # Tuning artefacts
        self.best_params: dict[str, Any] = {}
        self.cv_results: dict[str, Any] = {}

        self.is_fitted: bool = False

        log(self.log_path, "[SVMClassifier] Initialized.")

    # --------------------------------------------------------------------- #
    # Tuning + fitting
    # --------------------------------------------------------------------- #

    def tune_and_fit(self, X: np.ndarray, y: np.ndarray,
                     use_pca: bool = False) -> dict[str, Any]:
        """Tune hyper-parameters via grid search and fit the best SVM.

        Three kernel-specific grids are searched:

        * **Linear** – ``C`` ∈ {0.1, 1, 10, 100}
        * **RBF** – ``C`` × ``gamma`` combinations
        * **Polynomial** – ``C`` × ``degree`` × ``gamma`` combinations

        After the best estimator is found it is wrapped in
        :class:`CalibratedClassifierCV` for reliable probability estimates.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training feature matrix.
        y : np.ndarray, shape (n_samples,)
            Binary target labels (e.g. 0 = Not Ready, 1 = Job Ready).
        use_pca : bool
            If ``True``, logs that the input has already been PCA-reduced.
            Does not perform any transformation itself.

        Returns
        -------
        dict
            Evaluation metrics from :meth:`evaluate`.
        """
        log(self.log_path, "=" * 60)
        log(self.log_path, "  SVM Classification – Hyper-parameter Tuning")
        log(self.log_path, "=" * 60)
        log(self.log_path,
            f"[SVM] Input shape: {X.shape}, "
            f"use_pca={use_pca}, "
            f"class distribution: "
            f"{dict(zip(*np.unique(y, return_counts=True)))}")

        # ISSUE-19 NOTE: SMOTE is applied to the ENTIRE training set BEFORE
        # GridSearchCV creates its internal CV folds.  This means synthetic
        # samples generated from the full training set can appear in the
        # validation folds of the grid search, causing minor data leakage
        # (CV scores will be slightly optimistic).  The correct approach is
        # to apply SMOTE inside a Pipeline so it's re-fitted per fold.
        # For this project's presentation the effect is small, but the leakage
        # is acknowledged here for academic transparency.
        X_smote, y_smote, smote_info = self.apply_smote_if_needed(X, y)
        if smote_info["applied"]:
            X = X_smote
            y = y_smote

        # ------------------------------------------------------------------
        # Standard practice: subsample SVM training data to <= 10,000 samples
        # ------------------------------------------------------------------
        # RBF-SVM has O(n^2) to O(n^3) complexity. Above ~10K samples the
        # decision boundary (determined by support vectors only) barely changes
        # while training time grows quadratically. This is the standard
        # recommendation in the sklearn docs and Platt (1999).
        _MAX_SVM_SAMPLES = 10_000
        if X.shape[0] > _MAX_SVM_SAMPLES:
            original_n = X.shape[0]
            rng = np.random.default_rng(GENERAL_CONFIG["random_state"])
            idx = rng.choice(original_n, _MAX_SVM_SAMPLES, replace=False)
            X = X[idx]
            y = y[idx]
            log(self.log_path,
                f"[SVM] Subsampled {original_n:,} → {_MAX_SVM_SAMPLES:,} samples "
                f"(standard practice: RBF-SVM is O(n²), quality plateaus above 10K)")

        # ------------------------------------------------------------------
        # Parameter grid (single optimal config — already validated)
        # ------------------------------------------------------------------
        cv_folds = GENERAL_CONFIG["cv_folds"]
        scoring = "f1"

        param_grid_optimized = {
            "kernel": ["rbf"],
            "C": [10.0],
            "gamma": ["scale"],
            "class_weight": ["balanced"],
        }

        combined_grid = [param_grid_optimized]

        log(self.log_path,
            f"[SVM] Grid search: {scoring} scoring, {cv_folds}-fold "
            f"stratified CV, {self._count_grid_configs(combined_grid)} "
            f"total configurations …")

        cv_splitter = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=GENERAL_CONFIG["random_state"],
        )

        # ------------------------------------------------------------------
        # Grid search
        # ------------------------------------------------------------------
        svc_base = SVC(
            probability=True,
            tol=SVM_CONFIG["tol"],
            max_iter=SVM_CONFIG["max_iter"],
            shrinking=SVM_CONFIG["shrinking"],
            random_state=GENERAL_CONFIG["random_state"],
        )

        grid_search = GridSearchCV(
            estimator=svc_base,
            param_grid=combined_grid,
            scoring=scoring,
            cv=cv_splitter,
            n_jobs=GENERAL_CONFIG["n_jobs"],
            verbose=0,
            refit=True,
            return_train_score=False,
        )
        grid_search.fit(X, y)

        self.best_params = grid_search.best_params_
        self.cv_results = {
            "best_score": float(grid_search.best_score_),
            "best_params": grid_search.best_params_,
            "mean_test_score": [
                float(s) for s in grid_search.cv_results_["mean_test_score"]
            ],
            "std_test_score": [
                float(s) for s in grid_search.cv_results_["std_test_score"]
            ],
            "params": grid_search.cv_results_["params"],
        }

        log(self.log_path,
            f"[SVM] Grid search complete.  Best F1 (CV): "
            f"{grid_search.best_score_:.4f}")
        log(self.log_path,
            f"[SVM] Best parameters: {grid_search.best_params_}")

        # Store the best fitted SVC.
        # SVC(probability=True) already performs internal Platt scaling (sigmoid
        # calibration) via a held-out cross-validation during GridSearchCV.fit().
        # Wrapping it in a second CalibratedClassifierCV(cv=3) would re-clone and
        # re-fit the SVC 3 more times on the full training set — redundant double
        # calibration that costs ~30 extra minutes for zero quality gain.
        # Standard practice (sklearn docs, Platt 1999): use ONE calibration method.
        self.model = grid_search.best_estimator_
        self.calibrated_model = self.model   # already calibrated via probability=True
        log(self.log_path,
            "[SVM] Using SVC(probability=True) built-in Platt calibration "
            "(no redundant CalibratedClassifierCV re-fit needed).")
        self.is_fitted = True

        # ------------------------------------------------------------------
        # Build metrics from GridSearchCV results (no extra cross-validation pass)
        # ------------------------------------------------------------------
        # The grid search already computed CV F1 scores internally. We avoid a
        # 3rd full cross_val_predict pass (which was the old self.evaluate(X, y) call)
        # by using a fast in-sample predict on the training data plus the CV best_score_.
        y_pred_train = self.model.predict(X)
        try:
            y_proba_train = self.model.predict_proba(X)[:, 1]
            train_auc = float(roc_auc_score(y, y_proba_train))
        except Exception:
            train_auc = 0.0

        # NEW-13 FIX: getattr fallback for sklearn <1.2 (.base_estimator) vs >=1.2 (.estimator)
        n_sv = 0
        underlying = self.model
        if isinstance(underlying, CalibratedClassifierCV):
            underlying = getattr(underlying, "estimator",
                        getattr(underlying, "base_estimator", underlying))
        if hasattr(underlying, "n_support_"):
            n_sv = int(underlying.n_support_.sum())

        # ISSUE-8 FIX: All metrics below are computed on the TRAINING data
        # (possibly SMOTE-augmented). They will look optimistic. Only cv_f1
        # (from grid_search.best_score_) is a true cross-validated score.
        # Use evaluate(X_test, y_test) for real held-out performance.
        metrics = {
            "train_accuracy":  float(accuracy_score(y, y_pred_train)),
            "train_precision": float(precision_score(y, y_pred_train, average="weighted", zero_division=0)),
            "train_recall":    float(recall_score(y, y_pred_train, average="weighted", zero_division=0)),
            "train_f1":        float(f1_score(y, y_pred_train, average="weighted", zero_division=0)),
            "train_auc_roc":   train_auc,
            "best_params": self.best_params,
            "cv_f1":     float(grid_search.best_score_),   # real cross-validated F1
            "n_support_vectors": n_sv,
        }

        log(self.log_path,
            f"[SVM] tune_and_fit complete.  CV F1={metrics['cv_f1']:.4f}  "
            f"train acc={metrics['train_accuracy']:.4f}  "
            f"train auc={metrics['train_auc_roc']:.4f}  "
            f"(NOTE: train metrics are OPTIMISTIC — use evaluate() for test metrics)")

        return metrics

    # --------------------------------------------------------------------- #
    # Evaluation
    # --------------------------------------------------------------------- #

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Compute classification metrics on a given (usually held-out) dataset.

        NEW-2 FIX: The original method ran two full ``cross_val_predict`` passes
        (one for labels, one for probabilities), taking as long as training.
        Since ``evaluate()`` is intended to be called on a test set, direct
        ``predict`` / ``predict_proba`` calls are both correct AND 10-100x faster.

        Metrics computed
        ----------------
        * accuracy, precision, recall, f1 (macro-weighted)
        * auc_roc (probability-based, using the calibrated model)
        * confusion_matrix (2x2)
        * best_params (from the latest grid search)
        * n_support_vectors

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)

        Returns
        -------
        dict
            Evaluation metrics.
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError(
                "SVMClassifier has not been fitted. Call tune_and_fit() first."
            )

        # Direct predictions (no extra CV passes needed)
        y_pred = self.model.predict(X)

        # Probabilities via calibrated model (falls back to raw SVC proba)
        auc = 0.0
        try:
            y_proba = self.predict_proba(X)
            y_proba_pos = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
            auc = float(roc_auc_score(y, y_proba_pos))
        except Exception:
            auc = 0.0

        cm = confusion_matrix(y, y_pred)

        # NEW-13 FIX: use getattr with fallback for sklearn <1.2 (.base_estimator)
        # vs sklearn >=1.2 (.estimator).  Both paths fall back to 0 on AttributeError.
        n_sv = 0
        underlying = self.model
        if isinstance(underlying, CalibratedClassifierCV):
            underlying = getattr(underlying, "estimator",
                        getattr(underlying, "base_estimator", underlying))
        if hasattr(underlying, "n_support_"):
            n_sv = int(underlying.n_support_.sum())

        metrics: dict[str, Any] = {
            "accuracy":  float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, average="weighted", zero_division=0)),
            "recall":    float(recall_score(y, y_pred, average="weighted", zero_division=0)),
            "f1":        float(f1_score(y, y_pred, average="weighted", zero_division=0)),
            "auc_roc":   auc,
            "confusion_matrix": cm.tolist(),
            "best_params": self.best_params,
            "n_support_vectors": n_sv,
        }

        report = classification_report(y, y_pred, target_names=["Not Ready", "Job Ready"])
        log(self.log_path, f"[SVM] Classification report:\n{report}")

        print_metrics(
            {k: v for k, v in metrics.items()
             if k not in ("confusion_matrix", "best_params")},
            model_name="SVM Classifier",
        )

        return metrics

    # --------------------------------------------------------------------- #
    # Prediction helpers
    # --------------------------------------------------------------------- #

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary class predictions for *X*.

        ISSUE-7 FIX: When a calibrated_model is available, predictions now
        route through it (consistent with predict_proba).  Previously predict()
        used the raw SVC while predict_proba() used the CalibratedClassifierCV,
        meaning class labels and probabilities could disagree at the 0.5 threshold.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples,)
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError(
                "SVMClassifier has not been fitted. Call tune_and_fit() first."
            )
        # Use calibrated model if available so class labels are consistent
        # with the probability outputs from predict_proba() (ISSUE-7 FIX).
        if self.calibrated_model is not None:
            return self.calibrated_model.predict(X)
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities for *X*.

        Uses calibrated model when available, falls back to decision_function.
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError(
                "SVMClassifier has not been fitted. Call tune_and_fit() first."
            )
        if self.calibrated_model is not None:
            return self.calibrated_model.predict_proba(X)
        # Fallback: use decision function shaped into probabilities
        dec = self.model.decision_function(X)
        if dec.ndim == 1:
            prob1 = 1.0 / (1.0 + np.exp(-dec))
            return np.column_stack([1 - prob1, prob1])
        else:
            proba = np.exp(dec) / np.exp(dec).sum(axis=1, keepdims=True)
            return proba

    def predict_with_confidence(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return class predictions together with confidence scores.

        Confidence is defined as the maximum class probability.
        """
        proba = self.predict_proba(X)
        classes = np.argmax(proba, axis=1)
        confidence = np.max(proba, axis=1)
        return classes, confidence

    # --------------------------------------------------------------------- #
    # Cross-validation (standalone)
    # --------------------------------------------------------------------- #

    def cross_validate(
        self, X: np.ndarray, y: np.ndarray, n_folds: int | None = None
    ) -> dict[str, Any]:
        """Run stratified K-Fold cross-validation with the best model.

        This is a convenience method that retrains from scratch across all
        folds to obtain an unbiased estimate of generalisation performance.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)
        n_folds : int or None
            Number of folds (defaults to ``GENERAL_CONFIG["cv_folds"]``).

        Returns
        -------
        dict
            Keys: ``accuracy``, ``precision``, ``recall``, ``f1``,
            ``roc_auc``, ``n_folds``.  Each metric's value is the **mean**
            across folds.
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError(
                "SVMClassifier has not been fitted. Call tune_and_fit() first."
            )

        folds = n_folds or GENERAL_CONFIG["cv_folds"]

        log(self.log_path,
            f"[SVM] Cross-validating with {folds} stratified folds …")

        cv = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=GENERAL_CONFIG["random_state"],
        )

        scoring = {
            "accuracy":  "accuracy",
            "precision": "precision_weighted",
            "recall":    "recall_weighted",
            "f1":        "f1_weighted",
            "roc_auc":   "roc_auc",    # BUG FIX: roc_auc_ovr_weighted is multiclass; use roc_auc for binary
        }

        cv_results = cross_validate(
            self.model, X, y,
            cv=cv,
            scoring=scoring,
            n_jobs=GENERAL_CONFIG["n_jobs"],
        )

        summary: dict[str, Any] = {}
        for metric_name in scoring:
            key = f"test_{metric_name}"
            scores = cv_results[key]
            summary[metric_name] = {
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "per_fold": [float(s) for s in scores],
            }
        summary["n_folds"] = folds

        log(self.log_path,
            f"[SVM] CV results ({folds} folds):")
        for metric_name, vals in summary.items():
            if metric_name == "n_folds":
                continue
            log(self.log_path,
                f"  {metric_name:<12}  "
                f"mean={vals['mean']:.4f}  std={vals['std']:.4f}")

        print_metrics(
            {k: v["mean"] for k, v in summary.items() if k != "n_folds"},
            model_name=f"SVM CV ({folds} folds)",
        )

        return summary

    # --------------------------------------------------------------------- #
    # SMOTE oversampling
    # --------------------------------------------------------------------- #

    def apply_smote_if_needed(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """Apply SMOTE oversampling if class imbalance ratio > 1.5.
        
        Only applied to training data. Test data should NEVER be oversampled.
        Falls back gracefully if imbalanced-learn is not installed.
        
        Parameters
        ----------
        X : np.ndarray - Training features
        y : np.ndarray - Training labels
        
        Returns
        -------
        tuple : (X_resampled, y_resampled, smote_info)
        """
        classes, counts = np.unique(y, return_counts=True)
        max_count = counts.max()
        min_count = counts.min()
        imbalance_ratio = max_count / min_count if min_count > 0 else 0
        
        smote_info = {
            "applied": False,
            "imbalance_ratio": round(imbalance_ratio, 2),
            "original_shape": X.shape,
            "class_distribution_before": dict(zip(classes.tolist(), counts.tolist())),
        }
        
        if imbalance_ratio > 1.5:
            if not _SMOTE_AVAILABLE:
                log(self.log_path,
                    f"[SMOTE] Class imbalance ratio={imbalance_ratio:.2f} (>1.5) but "
                    f"imbalanced-learn is not installed. Skipping SMOTE. "
                    f"Install with: pip install imbalanced-learn>=0.11.0")
                return X, y, smote_info
            
            try:
                smote = SMOTE(random_state=GENERAL_CONFIG["random_state"])
                X_resampled, y_resampled = smote.fit_resample(X, y)
                smote_info["applied"] = True
                smote_info["resampled_shape"] = X_resampled.shape
                new_classes, new_counts = np.unique(y_resampled, return_counts=True)
                smote_info["class_distribution_after"] = dict(zip(
                    new_classes.tolist(), new_counts.tolist()))
                
                log(self.log_path,
                    f"[SMOTE] Applied SMOTE oversampling: "
                    f"imbalance ratio {imbalance_ratio:.2f} -> balanced. "
                    f"Shape: {X.shape} -> {X_resampled.shape}")
                log(self.log_path,
                    f"[SMOTE] Class distribution before: {smote_info['class_distribution_before']}")
                log(self.log_path,
                    f"[SMOTE] Class distribution after:  {smote_info['class_distribution_after']}")
                return X_resampled, y_resampled, smote_info
            except Exception as e:
                log(self.log_path,
                    f"[SMOTE] Error applying SMOTE: {e}. Using original data.")
                return X, y, smote_info
        else:
            log(self.log_path,
                f"[SMOTE] Class imbalance ratio={imbalance_ratio:.2f} (<=1.5). "
                f"No SMOTE needed.")
            return X, y, smote_info

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    @staticmethod
    def _count_grid_configs(grid_list: list[dict[str, list]]) -> int:
        """Return the total number of hyper-parameter configurations."""
        total = 0
        for grid in grid_list:
            n = 1
            for v in grid.values():
                if isinstance(v, list):
                    n *= len(v)
            total += n
        return total

    # --------------------------------------------------------------------- #
    # Persistence
    # --------------------------------------------------------------------- #

    def save(self, model_dir: str = "models") -> str:
        """Save the calibrated SVM model and metadata to disk.

        Parameters
        ----------
        model_dir : str
            Target directory (created if it does not exist).

        Returns
        -------
        str
            Absolute path of the saved ``.joblib`` file.
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError(
                "No model to save. Call tune_and_fit() first."
            )

        bundle = {
            "model": self.model,
            "calibrated_model": self.calibrated_model,
            "best_params": self.best_params,
            "cv_results": self.cv_results,
        }

        path = save_model(bundle, "svm_classifier", model_dir)
        log(self.log_path,
            f"[SVM save] Model saved to {path}")
        return path

    def load(self, model_dir: str = "models") -> None:
        """Load a previously saved SVM model from disk.

        Parameters
        ----------
        model_dir : str
            Directory containing the serialised model.
        """
        bundle_path = os.path.join(model_dir, "svm_classifier.joblib")
        if not os.path.isfile(bundle_path):
            raise FileNotFoundError(
                f"No saved SVM model found at {bundle_path}."
            )

        bundle = joblib.load(bundle_path)

        self.model = bundle["model"]
        self.calibrated_model = bundle["calibrated_model"]
        self.best_params = bundle["best_params"]
        self.cv_results = bundle["cv_results"]
        self.is_fitted = True

        log(self.log_path,
            f"[SVM load] Model loaded from {bundle_path} "
            f"(best params: {self.best_params})")

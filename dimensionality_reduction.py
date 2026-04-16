"""
dimensionality_reduction.py – Step 3: PCA Dimensionality Reduction.

This module implements the ``PCAReducer`` class, which applies Principal
Component Analysis to compress a high-dimensional skill-feature space into
a smaller set of orthogonal components while preserving the majority of
variance.

Workflow
--------
1. Fit PCA with up to ``max_components`` (default 50) components to explore
   the full variance distribution.
2. Determine the number of components required to meet the variance threshold
   (default 95 %) configured in ``PCA_CONFIG``.
3. Refit PCA with exactly that many components.
4. Expose the loadings matrix so callers can identify which original skills
   contribute most strongly to each principal component.

Typical usage::

    reducer = PCAReducer(feature_names, log_path)
    summary = reducer.fit(X_train)
    X_reduced = reducer.transform(X_test)
    top_feats = reducer.get_top_features_per_component(n_top=5)
"""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from config import PCA_CONFIG
from utils import log, save_model


class PCAReducer:
    """Principal Component Analysis for skill-feature space compression.

    Parameters
    ----------
    feature_names : list[str]
        Names of the original features (columns of *X* before PCA).
    log_path : str
        Path to the log file used by :func:`utils.log`.
    """

    # --------------------------------------------------------------------- #
    # Construction
    # --------------------------------------------------------------------- #

    def __init__(self, feature_names: list[str], log_path: str) -> None:
        self.feature_names = list(feature_names)
        self.log_path = log_path

        # PCA model – initialised on fit
        self.pca: PCA | None = None

        # Metadata set after fitting
        self.n_components: int = 0
        self.explained_variance_ratio_: np.ndarray = np.array([])
        self.cumulative_variance: np.ndarray = np.array([])
        self.components_df: pd.DataFrame | None = None

        self.is_fitted: bool = False

        log(self.log_path,
            f"[PCAReducer] Initialized with {len(self.feature_names)} features.")

    # --------------------------------------------------------------------- #
    # Fit
    # --------------------------------------------------------------------- #

    def fit(self, X: np.ndarray) -> dict[str, Any]:
        """Fit PCA and automatically determine the number of components.

        Strategy
        --------
        1. Fit a full PCA (up to 50 components) to examine variance
           distribution.
        2. Find the smallest *n* that captures ≥ 95 % variance
           (configurable via ``PCA_CONFIG["n_components"]``).
        3. Refit PCA with exactly that *n*.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training feature matrix.

        Returns
        -------
        dict
            Summary containing ``original_features``, ``n_components``,
            ``reduction_ratio``, ``total_variance_explained``,
            ``variance_per_component``, and ``cumulative_variance``.
        """
        n_samples, n_features = X.shape
        # FIX MED-5: was min(n_features, 50). With 390+ TF-IDF features the cap
        # of 50 often couldn't reach the 95% target. Raised to 100 to allow
        # larger feature spaces to meet the variance threshold.
        max_components = min(n_features, PCA_CONFIG.get("max_components", 100))
        variance_threshold = PCA_CONFIG["n_components"]  # e.g. 0.95
        if isinstance(variance_threshold, float) and variance_threshold < 1.0:
            target_variance = variance_threshold
        else:
            target_variance = 0.95

        log(self.log_path, "=" * 60)
        log(self.log_path, "  PCA Dimensionality Reduction")
        log(self.log_path, "=" * 60)
        log(self.log_path,
            f"[PCA] Input shape: {X.shape}, max_components={max_components}, "
            f"variance_target={target_variance:.2%}")

        # Step 1: full exploration PCA --------------------------------- #
        log(self.log_path,
            f"[PCA] Step 1 – fitting exploratory PCA with {max_components} "
            f"components …")

        exploratory_pca = PCA(
            n_components=max_components,
            whiten=PCA_CONFIG.get("whiten", False),
            random_state=PCA_CONFIG["random_state"],
            svd_solver=PCA_CONFIG["svd_solver"],
        )
        exploratory_pca.fit(X)

        cumulative = np.cumsum(exploratory_pca.explained_variance_ratio_)

        # Step 2: find n_components for target variance ---------------- #
        # At least 2, at most max_components
        n_needed = int(np.searchsorted(cumulative, target_variance) + 1)
        n_needed = max(2, min(n_needed, max_components))

        # FIX MED-5: warn when the cap prevents reaching the target variance
        if n_needed == max_components and cumulative[n_needed - 1] < target_variance:
            log(self.log_path,
                f"[PCA] WARNING: max_components cap ({max_components}) reached before "
                f"{target_variance:.2%} target. Actual variance captured: "
                f"{cumulative[n_needed - 1]:.4%}. Consider raising PCA_CONFIG['max_components'].")

        log(self.log_path,
            f"[PCA] Step 2 – {n_needed} components needed for "
            f"{target_variance:.2%} variance "
            f"(cumulative variance at n_needed: "
            f"{cumulative[n_needed - 1]:.4%})")

        # Step 3: refit with the determined number --------------------- #
        log(self.log_path,
            f"[PCA] Step 3 - refitting PCA with n_components={n_needed} ...")

        self.pca = PCA(
            n_components=n_needed,
            whiten=PCA_CONFIG.get("whiten", False),
            random_state=PCA_CONFIG["random_state"],
            svd_solver=PCA_CONFIG["svd_solver"],
        )
        self.pca.fit(X)

        self.n_components = n_needed
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        self.cumulative_variance = np.cumsum(self.explained_variance_ratio_)

        # Build components DataFrame (features x components)
        # BUG FIX: pca.n_features_in_ is the ground truth for how many columns X had.
        # If feature_names was constructed before TF-IDF columns were added, the lengths
        # can silently diverge.  Detect the mismatch and pad/trim feature_names.
        n_features_in = self.pca.n_features_in_
        if len(self.feature_names) < n_features_in:
            # Pad with synthetic names for any extra columns (e.g. late-added TF-IDF cols)
            extra = [f"feature_{i}" for i in range(len(self.feature_names), n_features_in)]
            log(self.log_path,
                f"[PCA] WARNING: feature_names has {len(self.feature_names)} entries "
                f"but X has {n_features_in} columns. Padding {len(extra)} names.")
            feat_index = self.feature_names + extra
        elif len(self.feature_names) > n_features_in:
            log(self.log_path,
                f"[PCA] WARNING: feature_names has {len(self.feature_names)} entries "
                f"but X has {n_features_in} columns. Trimming to match.")
            feat_index = self.feature_names[:n_features_in]
        else:
            feat_index = self.feature_names

        self.components_df = pd.DataFrame(
            self.pca.components_.T,
            index=feat_index,
            columns=[f"PC{i + 1}" for i in range(n_needed)],
        )

        self.is_fitted = True

        # Log variance for the first 10 components --------------------- #
        log(self.log_path,
            "\n[PCA] Variance explained per component (first 10):")
        for i in range(min(10, n_needed)):
            log(self.log_path,
                f"  PC{i + 1:>2d}:  "
                f"{self.explained_variance_ratio_[i]:.6f}  "
                f"(cumulative: {self.cumulative_variance[i]:.6f})")

        # Build summary ------------------------------------------------ #
        reduction_ratio = 1.0 - (n_needed / n_features)
        summary: dict[str, Any] = {
            "original_features": n_features,
            "n_components": n_needed,
            "reduction_ratio": float(reduction_ratio),
            "total_variance_explained": float(self.cumulative_variance[-1]),
            "variance_per_component": [
                float(v) for v in self.explained_variance_ratio_
            ],
            "cumulative_variance": [
                float(v) for v in self.cumulative_variance
            ],
        }

        log(self.log_path,
            f"[PCA] Fit complete - {n_features} -> {n_needed} features "
            f"({reduction_ratio:.1%} reduction), "
            f"total variance explained: "
            f"{self.cumulative_variance[-1]:.4%}")

        return summary

    # --------------------------------------------------------------------- #
    # Transform
    # --------------------------------------------------------------------- #

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project *X* into the PCA subspace.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples, n_components)

        Raises
        ------
        RuntimeError
            If the reducer has not been fitted yet.
        """
        if not self.is_fitted or self.pca is None:
            raise RuntimeError(
                "PCAReducer has not been fitted. Call fit() first."
            )
        return self.pca.transform(X)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit the reducer and return the transformed data in one call.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples, n_components)
        """
        self.fit(X)
        return self.transform(X)

    # --------------------------------------------------------------------- #
    # Inverse transform
    # --------------------------------------------------------------------- #

    def inverse_transform(self, X_pca: np.ndarray) -> np.ndarray:
        """Project PCA-space data back to the original feature space.

        Parameters
        ----------
        X_pca : np.ndarray, shape (n_samples, n_components)

        Returns
        -------
        np.ndarray, shape (n_samples, n_features)

        Raises
        ------
        RuntimeError
            If the reducer has not been fitted yet.
        """
        if not self.is_fitted or self.pca is None:
            raise RuntimeError(
                "PCAReducer has not been fitted. Call fit() first."
            )
        return self.pca.inverse_transform(X_pca)

    # --------------------------------------------------------------------- #
    # Post-fit queries
    # --------------------------------------------------------------------- #

    def get_top_features_per_component(
        self, n_top: int = 10
    ) -> dict[str, dict[str, float]]:
        """Return the top contributing features for each principal component.

        Parameters
        ----------
        n_top : int
            Number of top-loading features to return per component.

        Returns
        -------
        dict[str, dict[str, float]]
            Mapping ``"PC1" → {"feature_name": loading, …}`` sorted by
            absolute loading in descending order.

        Raises
        ------
        RuntimeError
            If the reducer has not been fitted yet.
        """
        if not self.is_fitted or self.components_df is None:
            raise RuntimeError(
                "PCAReducer has not been fitted. Call fit() first."
            )

        result: dict[str, dict[str, float]] = {}
        for col in self.components_df.columns:
            abs_loadings = self.components_df[col].abs().sort_values(
                ascending=False
            )
            top_features = abs_loadings.head(n_top)
            # Map to actual signed loading values for interpretability
            result[col] = {
                feat: float(self.components_df.loc[feat, col])
                for feat in top_features.index
            }
        return result

    # --------------------------------------------------------------------- #
    # Manual PCA from scratch (linear algebra + dot product)
    # --------------------------------------------------------------------- #

    def manual_pca_with_linear_algebra(self, X: np.ndarray, n_components: int = 3) -> dict:
        """
        Computes PCA FROM SCRATCH using raw linear algebra.
        No sklearn. This is what sklearn.decomposition.PCA does internally.

        Steps:
          1. Center the data         (subtract column means)
          2. Covariance matrix       (dot product: X^T * X / (n-1))
          3. Eigendecomposition      (find eigenvectors = principal components)
          4. Sort by eigenvalue      (largest = most variance explained)
          5. Project data            (dot product: X * top eigenvectors)

        This demonstrates understanding of the mathematical foundations:
        - The covariance matrix captures how features vary together
        - Eigenvectors of the covariance matrix ARE the principal components
        - Eigenvalues represent the variance captured by each component
        - The dot product projects data onto the new component axes

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training feature matrix.
        n_components : int
            Number of principal components to keep.

        Returns
        -------
        dict
            Contains covariance_matrix_shape, top_eigenvalues,
            variance_explained_each, total_variance_captured,
            projection_shape, and X_projected.
        """
        n_samples, n_features = X.shape

        # Step 1 — Center the data
        mean = np.mean(X, axis=0)
        X_centered = X - mean

        # Step 2 — Covariance matrix via explicit dot product
        # cov(X) = (1/(n-1)) * X_centered^T * X_centered
        # Shape: (n_features, n_features)
        # Entry [i,j] = how much feature i and feature j vary together
        n = X_centered.shape[0]
        covariance_matrix = np.dot(X_centered.T, X_centered) / (n - 1)

        # Step 3 — Eigendecomposition
        # Eigenvectors = directions of maximum variance (principal components)
        # Eigenvalues  = how much variance each direction captures
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

        # Step 4 — Sort descending (largest variance first)
        sorted_idx  = np.argsort(eigenvalues)[::-1]
        eigenvalues  = eigenvalues[sorted_idx]
        eigenvectors = eigenvectors[:, sorted_idx]

        # MED-3 FIX: np.linalg.eigh can return small NEGATIVE eigenvalues for
        # near-singular covariance matrices (floating-point precision). A sparse
        # binary skill matrix is especially prone to this. Negative eigenvalues
        # deflate the total variance sum, causing individual ratios to exceed 100%.
        # Clipping to zero is the standard fix — these values represent numerical
        # noise, not real variance.
        eigenvalues = np.clip(eigenvalues, 0.0, None)

        # Step 5 — Project onto top n_components via dot product
        # Each row becomes a compressed representation of a student's skill profile
        top_components = eigenvectors[:, :n_components]
        X_projected = np.dot(X_centered, top_components)

        total_variance = float(eigenvalues.sum()) or 1.0  # guard div-by-zero
        variance_explained = eigenvalues[:n_components] / total_variance

        log(self.log_path,
            f"[Manual PCA] Covariance matrix shape: {covariance_matrix.shape}")
        log(self.log_path,
            f"[Manual PCA] Top eigenvalues: {eigenvalues[:n_components].round(4).tolist()}")
        log(self.log_path,
            f"[Manual PCA] Variance captured by {n_components} components: "
            f"{variance_explained.sum():.2%}")
        log(self.log_path,
            f"[Manual PCA] Projection shape: {X_projected.shape}")

        return {
            "covariance_matrix_shape": covariance_matrix.shape,
            "top_eigenvalues":         eigenvalues[:n_components].round(4).tolist(),
            "variance_explained_each": variance_explained.round(4).tolist(),
            "total_variance_captured": round(float(variance_explained.sum()), 4),
            "projection_shape":        X_projected.shape,
            "X_projected":             X_projected,
        }

    # --------------------------------------------------------------------- #
    # Persistence
    # --------------------------------------------------------------------- #

    def save(self, model_dir: str = "models") -> str:
        """Save the fitted PCA model and metadata to disk.

        Parameters
        ----------
        model_dir : str
            Target directory (created if it does not exist).

        Returns
        -------
        str
            Absolute path of the saved ``.joblib`` file.
        """
        if not self.is_fitted or self.pca is None:
            raise RuntimeError("No PCA model to save. Call fit() first.")

        # Bundle the PCA model together with small metadata so the
        # reducer can be fully reconstructed on load.
        bundle = {
            "pca": self.pca,
            "feature_names": self.feature_names,
            "n_components": self.n_components,
            "explained_variance_ratio_": self.explained_variance_ratio_,
            "cumulative_variance": self.cumulative_variance,
            "components_df": self.components_df,
        }

        path = save_model(bundle, "pca_reducer", model_dir)
        log(self.log_path,
            f"[PCA save] Model saved to {path}")
        return path

    def load(self, model_dir: str = "models") -> None:
        """Load a previously saved PCA model and metadata from disk.

        Parameters
        ----------
        model_dir : str
            Directory containing the serialised PCA model.
        """
        bundle_path = os.path.join(model_dir, "pca_reducer.joblib")
        if not os.path.isfile(bundle_path):
            raise FileNotFoundError(
                f"No saved PCA model found at {bundle_path}."
            )

        bundle = joblib.load(bundle_path)

        self.pca = bundle["pca"]
        self.feature_names = bundle["feature_names"]
        self.n_components = bundle["n_components"]
        self.explained_variance_ratio_ = bundle["explained_variance_ratio_"]
        self.cumulative_variance = bundle["cumulative_variance"]
        self.components_df = bundle["components_df"]
        self.is_fitted = True

        log(self.log_path,
            f"[PCA load] Model loaded from {bundle_path} "
            f"({self.n_components} components)")

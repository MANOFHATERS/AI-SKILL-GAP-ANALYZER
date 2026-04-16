"""
shap_explainer.py — ML-driven skill importance using SHAP values.

Instead of guessing which skills matter, SHAP computes the exact
contribution of each feature to the model's prediction for THIS student.

BUG-5 FIX: SHAP is now optional. If not installed or if model is
incompatible, the class degrades gracefully (returns empty list)
instead of crashing the pipeline at import time.
"""
import numpy as np

try:
    import shap as _shap
    SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover
    _shap = None  # type: ignore[assignment]
    SHAP_AVAILABLE = False


class SkillShapExplainer:
    """Wraps a trained ensemble model with SHAP explanations.

    Gracefully handles missing SHAP library or incompatible models by
    setting self.available = False.  Callers should check this flag.
    """

    def __init__(self, rf_model, feature_names: list):
        self.feature_names = feature_names
        self.explainer = None
        self.available = False

        if not SHAP_AVAILABLE:
            import warnings
            warnings.warn(
                "[SkillShapExplainer] 'shap' package not installed. "
                "Install with: pip install shap>=0.41. "
                "Skill-impact analysis will be unavailable.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        try:
            self.explainer = _shap.TreeExplainer(rf_model)
            self.available = True
        except Exception as exc:  # pragma: no cover
            import warnings
            warnings.warn(
                f"[SkillShapExplainer] Could not create TreeExplainer: {exc}. "
                "Skill-impact analysis will be unavailable.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _extract_shap_array(self, shap_vals, n_features: int) -> np.ndarray:
        """Extract a flat 1-D numpy array of SHAP values for the positive class.

        SHAP output formats vary by version and model type:

        * **SHAP < 0.40** (old API):
          - Regressor  → ``np.ndarray`` of shape ``(n_samples, n_features)``
          - Classifier → ``list`` of arrays, one per class, each ``(n_samples, n_features)``

        * **SHAP >= 0.40 / 0.44** (Explanation objects):
          - Regressor  → ``Explanation`` where ``.values`` has shape ``(n_samples, n_features)``
          - Classifier → ``Explanation`` where ``.values`` has shape ``(n_samples, n_features, n_classes)``

        This method always returns a ``(n_features,)`` array for the **positive
        class** (class index 1 for binary classification).

        BUG FIX (vs original): The original code did ``arr.reshape(-1)`` on all
        formats, which for the 3-D Explanation case concatenated ALL class SHAP
        values into ``(n_features * n_classes,)`` and then silently truncated to
        ``n_features``, mixing class-0 and class-1 values.  This fix extracts only
        the class-1 slice before any reshape.
        """
        # ── Case 1: SHAP Explanation object (SHAP >= 0.40) ──────────────────
        if hasattr(shap_vals, "values"):
            arr = np.array(shap_vals.values, dtype=np.float64)
            # Classifier: shape is (n_samples, n_features, n_classes)
            if arr.ndim == 3:
                arr = arr[:, :, 1]  # slice class-1 → shape (n_samples, n_features)
            # Regressor or already 2-D: shape is (n_samples, n_features)
            if arr.ndim == 2:
                arr = arr[0]        # take the single-row sample → (n_features,)
            # Should now be (n_features,); ravel just in case
            arr = arr.ravel()

        # ── Case 2: list of arrays (old SHAP multi-class API) ───────────────
        elif isinstance(shap_vals, list):
            # Take class-1 (last element in binary classification)
            arr = np.array(
                shap_vals[-1] if len(shap_vals) > 1 else shap_vals[0],
                dtype=np.float64,
            )
            # Each element is (n_samples, n_features); take sample 0
            if arr.ndim == 2:
                arr = arr[0]
            arr = arr.ravel()

        # ── Case 3: plain numpy array ────────────────────────────────────────
        elif isinstance(shap_vals, np.ndarray):
            arr = shap_vals.astype(np.float64)
            # Could be (n_features,) or (n_samples, n_features) or 3-D
            if arr.ndim == 3:
                arr = arr[:, :, 1][0]   # class-1, first sample
            elif arr.ndim == 2:
                arr = arr[0]
            arr = arr.ravel()

        # ── Case 4: unexpected type ──────────────────────────────────────────
        else:
            arr = np.array(shap_vals, dtype=np.float64).ravel()

        return arr

    def get_skill_impact_for_student(
        self, student_feature_vector: np.ndarray, top_n: int = 10
    ) -> list:
        """
        Return which skills, if ADDED, would increase this student's score most.

        Returns an empty list if SHAP is unavailable or explainer failed.
        """
        if not self.available or self.explainer is None:
            return []  # BUG-5 FIX: graceful degradation instead of crash

        input_vec = np.array(student_feature_vector, dtype=np.float64).reshape(1, -1)
        n_features = len(self.feature_names)

        try:
            shap_vals = self.explainer.shap_values(input_vec)
        except Exception as exc:  # pragma: no cover
            import warnings
            warnings.warn(
                f"[SkillShapExplainer] shap_values() failed: {exc}. "
                "Returning empty impact list.",
                RuntimeWarning,
            )
            return []

        vals = self._extract_shap_array(shap_vals, n_features)

        # Safety: if lengths don't match after extraction, trim or pad
        if len(vals) != n_features:
            if len(vals) > n_features:
                vals = vals[:n_features]
            else:
                vals = np.pad(vals, (0, n_features - len(vals)))

        impacts = []
        for i, (name, val) in enumerate(zip(self.feature_names, vals)):
            scalar_val = float(val)
            # ISSUE-27 FIX: The original code labelled ANY negative SHAP value as a
            # "skill gap" regardless of whether the student already has the skill.
            # A negative SHAP value on a feature the student ALREADY possesses means
            # that skill is HURTING their prediction (unusual, but possible with
            # correlated features). That is NOT a skill the student should "learn".
            # We only report a skill as a gap when:
            #   1. Its SHAP value is negative (absence of skill hurts readiness), AND
            #   2. The student's feature value is near 0 (they don't have the skill).
            # Threshold 0.5 is used so that scaled binary skill features (which
            # cluster near -1..+1 after StandardScaler) are handled correctly.
            feature_value = float(student_feature_vector[i]) if i < len(student_feature_vector) else 0.0
            student_lacks_skill = feature_value < 0.5
            if scalar_val < 0 and student_lacks_skill:
                impacts.append({
                    "skill": name,
                    "shap_value": round(scalar_val, 4),
                    "score_penalty": round(abs(scalar_val), 4),
                    "interpretation": (
                        f"Not having '{name}' reduces your readiness score by {abs(scalar_val):.3f}"
                    ),
                })

        impacts.sort(key=lambda x: x["score_penalty"], reverse=True)
        return impacts[:top_n]

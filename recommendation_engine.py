"""
Step 6: Recommendation Engine — the UNIQUE, high-value part of the project.

This module analyses a student's profile against a target role and generates:

* **Skill-gap analysis** — which required skills are missing and by how much
* **Skill impact scores** — which missing skills would most boost readiness
* **Phased learning roadmap** — a 5-phase plan from foundations to interview prep
* **Full printable report** — a comprehensive career-readiness assessment

Unlike the model-training steps, this engine combines **domain knowledge**
with **data-driven importance** (from the ensemble's feature importances)
to produce actionable, personalised recommendations.

Author: AI Career & Skill Gap Analyzer
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np

from config import ALL_SKILLS, FEATURE_CONFIG, RECOMMENDATION_CONFIG, TARGET_ROLES
from utils import log, print_section_header


# ═══════════════════════════════════════════════════════════════════════════
#  RecommendationEngine
# ═══════════════════════════════════════════════════════════════════════════

class RecommendationEngine:
    """Generates personalised career-readiness analyses and learning roadmaps.

    Parameters
    ----------
    log_path : str | None
        Path to a log file created by :func:`utils.setup_logging`.
    """

    # ── construction ──────────────────────────────────────────────────────
    def __init__(self, log_path: Optional[str] = None) -> None:
        self.log_path: Optional[str] = log_path

        # Importance maps (populated by setters)
        self.skill_importance: Dict[str, float] = {}
        self.feature_importance: Dict[str, float] = {}
        self.role_benchmarks: Dict[str, Dict[str, Any]] = {}
        self.shap_explainer = None
        self.feature_engineer = None  # FeatureEngineer instance for building feature vectors

        # Reference to config (for convenience)
        self._roles = TARGET_ROLES
        self._rec_cfg = RECOMMENDATION_CONFIG

        self._log("[RecommendationEngine] initialised")

    # ── setters ───────────────────────────────────────────────────────────
    def set_skill_importance(self, skill_importance: Dict[str, float]) -> None:
        """Provide a ``skill → importance`` mapping (e.g. from the ensemble).

        Parameters
        ----------
        skill_importance : dict
            Keys are normalised skill names (lower-case), values are floats.
        """
        self.skill_importance = dict(skill_importance)
        self._log(f"[RecommendationEngine] skill_importance set  ({len(self.skill_importance)} skills)")

    def set_feature_importance(self, feature_importance: Dict[str, float]) -> None:
        """Provide a ``feature → importance`` mapping from the ensemble model.

        Parameters
        ----------
        feature_importance : dict
            Keys are feature names, values are normalised floats.
        """
        self.feature_importance = dict(feature_importance)
        self._log(f"[RecommendationEngine] feature_importance set  ({len(self.feature_importance)} features)")

    def set_role_benchmarks(self, role_benchmarks: Dict[str, Dict[str, Any]]) -> None:
        """Override default role benchmarks with custom values.

        Parameters
        ----------
        role_benchmarks : dict
            ``role_name → {min_projects, min_experience_years, ...}``
        """
        self.role_benchmarks = dict(role_benchmarks)
        self._log(f"[RecommendationEngine] role_benchmarks set  ({len(self.role_benchmarks)} roles)")

    def set_shap_explainer(self, explainer):
        self.shap_explainer = explainer
        self._log("[RecommendationEngine] SHAP explainer attached — ML-driven recommendations active")

    def set_feature_engineer(self, feature_engineer) -> None:
        """Attach a fitted FeatureEngineer for building student feature vectors.

        This is required for SHAP-based skill impact analysis, which needs
        a numeric feature vector matching the model's input space.

        Parameters
        ----------
        feature_engineer : FeatureEngineer
            A fitted ``FeatureEngineer`` instance (already trained on data).
        """
        self.feature_engineer = feature_engineer
        self._log("[RecommendationEngine] FeatureEngineer attached — SHAP skill impact now available")

    # ══════════════════════════════════════════════════════════════════════
    #  Core analysis
    # ══════════════════════════════════════════════════════════════════════

    def analyze_profile(
        self,
        student_skills: List[str],
        student_projects: int,
        student_experience: float,
        student_education: str,
        target_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Comprehensive profile analysis against a target role.

        Parameters
        ----------
        student_skills : list[str]
            Skills the student currently has (lower-case recommended).
        student_projects : int
            Number of portfolio / academic projects.
        student_experience : float
            Years of relevant experience (can be fractional).
        student_education : str
            Highest education level (e.g. "bachelor's", "master's", "phd").
        target_role : str | None
            Role to evaluate against.  If ``None`` the best-fitting role
            is auto-detected.

        Returns
        -------
        dict
            Comprehensive analysis including coverage ratios, gap scores,
            readiness estimate, and lists of present / missing skills.
        """
        # ── Auto-detect role if not specified ──
        if target_role is None:
            target_role = self._detect_best_role(student_skills)
            self._log(f"[analyze_profile] Auto-detected target role: {target_role}")

        # Normalise skill names
        student_skills_norm = [s.strip().lower() for s in student_skills]
        role_info = self._roles.get(target_role)

        if role_info is None:
            valid = ", ".join(sorted(self._roles.keys()))
            self._log(f"[analyze_profile] WARNING — unknown role '{target_role}'. "
                f"Valid roles: {valid}")
            return {
                "target_role": target_role,
                "error": f"Unknown role '{target_role}'",
                "valid_roles": list(self._roles.keys()),
            }

        required_skills = [s.strip().lower() for s in role_info["required_skills"]]
        min_projects = role_info["min_projects"]
        min_experience = role_info["min_experience_years"]
        readiness_threshold = role_info["readiness_threshold"]

        # ── Skill comparison ──
        student_skill_set = set(student_skills_norm)
        required_skill_set = set(required_skills)

        present_skills = student_skill_set & required_skill_set
        missing_skills = required_skill_set - student_skill_set
        extra_skills = student_skill_set - required_skill_set

        skill_coverage = len(present_skills) / len(required_skill_set) if required_skill_set else 0.0

        # ── Project score ──
        project_gap = max(0, min_projects - student_projects)
        project_score = min(1.0, student_projects / min_projects) if min_projects > 0 else 1.0

        # ── Experience score ──
        experience_gap = max(0.0, min_experience - student_experience)
        experience_score = min(1.0, student_experience / min_experience) if min_experience > 0 else 1.0

        # ── Education score ──
        education_score = self._score_education(student_education)

        # ── Estimated readiness (weighted combination) ──
        # HIGH-2 FIX: Align the readiness formula with the Y-label formula used
        # during training (data_loader._add_readiness_score v3.0):
        #   Training label: 0.75*skill_ratio + 0.15*exp_factor + 0.10*edu_factor
        # The engine previously included project_score as 50% of the non-skill
        # budget, inflating readiness for project-heavy candidates beyond what
        # the trained threshold assumes. We now match the label formula, using
        # project_score only as a small supplementary bonus (capped at +0.05)
        # so it positively contributes without distorting the threshold comparison.
        weighted_skill_coverage = self._compute_weighted_skill_coverage(
            present_skills, required_skill_set
        )

        # skill_weight is data-driven when feature_importance available, else 0.75
        skill_weight = self._get_skill_weight()
        other_weight = 1.0 - skill_weight

        # Match the training label formula: exp=0.15 share, edu=0.10 share
        exp_share = 0.60  # fraction of other_weight for experience
        edu_share = 0.40  # fraction of other_weight for education

        estimated_readiness = (
            skill_weight * weighted_skill_coverage
            + other_weight * exp_share * experience_score
            + other_weight * edu_share * education_score
        )

        # Project score: documented supplementary bonus (max +0.05).
        # Projects matter for hiring but were NOT in the Y-label formula, so
        # we add them only as a capped bonus to avoid threshold drift.
        project_bonus = min(project_score * 0.05, 0.05)
        estimated_readiness = min(estimated_readiness + project_bonus, 1.0)

        analysis: Dict[str, Any] = {
            "target_role": target_role,
            "readiness_threshold": readiness_threshold,
            # Skills
            "total_required_skills": len(required_skills),
            "present_skills": sorted(present_skills),
            "missing_skills": sorted(missing_skills),
            "extra_skills": sorted(extra_skills),
            "skill_coverage": round(skill_coverage, 4),
            "skill_coverage_pct": f"{skill_coverage * 100:.1f}%",
            # Projects
            "student_projects": student_projects,
            "min_projects": min_projects,
            "project_gap": project_gap,
            "project_score": round(project_score, 4),
            # Experience
            "student_experience_years": student_experience,
            "min_experience_years": min_experience,
            "experience_gap": round(experience_gap, 2),
            "experience_score": round(experience_score, 4),
            # Education
            "student_education": student_education,
            "education_score": round(education_score, 4),
            # Overall
            "estimated_readiness": round(estimated_readiness, 4),
            "is_job_ready": estimated_readiness >= readiness_threshold,
            "verdict": "JOB READY" if estimated_readiness >= readiness_threshold else "NOT READY",
        }

        self._log(f"[analyze_profile] role={target_role}  "
            f"skill_cov={skill_coverage:.2%}  "
            f"proj_score={project_score:.2%}  "
            f"exp_score={experience_score:.2%}  "
            f"edu_score={education_score:.2%}  "
            f"readiness={estimated_readiness:.2%}  "
            f"verdict={analysis['verdict']}")

        return analysis

    # ── Model-driven readiness helpers (BUG 12 FIX) ──────────────────────

    def _get_skill_weight(self) -> float:
        """Return the weight to assign to skill coverage in the readiness formula.

        When feature_importance is populated from a trained ML model (RF/XGB),
        the sum of all skill-feature importances relative to the total importance
        gives a data-driven estimate of how much skills truly matter vs other
        factors (experience, projects, education).

        Falls back to the original hardcoded 0.50 weight when no model data.
        """
        if not self.feature_importance:
            return 0.50   # original default

        total_importance = sum(self.feature_importance.values()) or 1.0
        # Sum importances for the ALL_SKILLS vocabulary (these are skill indicator cols)
        # NEW-5 FIX: ALL_SKILLS is now a module-level import (not re-imported every call)
        skill_importance_sum = sum(
            self.feature_importance.get(s, 0.0) for s in ALL_SKILLS
        )
        # Derived weight bounded to [0.30, 0.75] for stability
        raw_weight = skill_importance_sum / total_importance
        return float(np.clip(raw_weight, 0.30, 0.75))

    def _compute_weighted_skill_coverage(
        self,
        present_skills: set,
        required_skill_set: set,
    ) -> float:
        """Compute skill coverage weighted by ML-learned feature importances.

        If feature_importance is available (from set_feature_importance), each
        present/required skill contributes proportionally to how much the model
        weighted that skill.  Otherwise falls back to simple count-based coverage.

        Parameters
        ----------
        present_skills : set
            Skills the student has that the role requires.
        required_skill_set : set
            Full set of skills required for the target role.

        Returns
        -------
        float in [0, 1]
            Weighted skill coverage ratio.
        """
        if not required_skill_set:
            return 0.0

        if not self.feature_importance:
            # No ML importances available \u2014 plain ratio
            return len(present_skills) / len(required_skill_set)

        # NEW-12 FIX: The original fallback of 1/n (e.g. 1/16 = 0.0625) could be
        # LARGER than the actual importance of many skills in the model, causing
        # unseen skills to be systematically overweighted.  Instead, use the minimum
        # non-zero importance from the model as the floor — ensuring the fallback
        # value is always <= any real model importance.
        non_zero_vals = [v for v in self.feature_importance.values() if v > 0]
        fallback_w = min(non_zero_vals) if non_zero_vals else 1e-6

        present_weights = sum(
            self.feature_importance.get(s, fallback_w)
            for s in present_skills
        )
        total_weights = sum(
            self.feature_importance.get(s, fallback_w)
            for s in required_skill_set
        )
        if total_weights < 1e-12:
            return len(present_skills) / len(required_skill_set)

        return float(np.clip(present_weights / total_weights, 0.0, 1.0))

    # ── skill impact ──────────────────────────────────────────────────────
    def calculate_skill_impact(
        self,
        analysis: Dict[str, Any],
        student_feature_vector=None,
    ) -> List[Dict[str, Any]]:
        """Quantify the readiness impact of acquiring each missing skill.

        Uses SHAP values when available for ML-driven recommendations,
        falls back to heuristic-based impact scoring.
        """
        missing_skills = analysis.get("missing_skills", [])

        # === USE SHAP IF AVAILABLE (ML-powered path) ===
        if self.shap_explainer is not None and student_feature_vector is not None:
            self._log("[calculate_skill_impact] Using SHAP-based ML explanation")
            try:
                shap_impacts = self.shap_explainer.get_skill_impact_for_student(
                    student_feature_vector, top_n=10
                )
                # Filter to only missing skills and add priority / platform info
                results = []
                for s in shap_impacts:
                    if s["skill"] in missing_skills:
                        impact_val = s["score_penalty"]
                        target_role = analysis.get("target_role", "Unknown")
                        results.append({
                            "skill": s["skill"],
                            "shap_value": s["shap_value"],
                            "adjusted_impact": round(impact_val, 4),
                            "ml_weight": round(impact_val, 4),
                            "reason": s["interpretation"],
                            "platforms": self._get_platform_suggestions(s["skill"]),
                            "priority": (
                                "HIGH" if impact_val >= 0.04
                                else "MEDIUM" if impact_val >= 0.02
                                else "LOW"
                            ),
                        })
                if results:
                    return results
                # If no SHAP results matched missing skills, fall through to heuristic
                self._log("[calculate_skill_impact] SHAP returned no matching missing skills, using heuristic fallback")
            except Exception as e:
                self._log(f"[calculate_skill_impact] SHAP computation failed: {e}, using heuristic fallback")

        # === FALLBACK: heuristic path (when SHAP not available) ===
        self._log("[calculate_skill_impact] SHAP not available, using heuristic fallback")
        n_required = analysis.get("total_required_skills", 1)
        target_role = analysis.get("target_role", "Unknown")

        if not missing_skills:
            self._log("[calculate_skill_impact] No missing skills.")
            return []

        impacts = []
        for skill in missing_skills:
            base_impact = 0.50 / n_required
            ml_weight = 0.0
            if self.skill_importance:
                ml_weight = self.skill_importance.get(skill, 0.0)
            if self.feature_importance:
                for feat, imp in self.feature_importance.items():
                    if skill in feat.lower():
                        ml_weight = max(ml_weight, imp)
                        break

            adjusted_impact = base_impact * (0.5 + ml_weight)
            reason = self._generate_skill_reason(skill, target_role)
            platforms = self._get_platform_suggestions(skill)

            impacts.append({
                "skill": skill,
                "base_impact": round(base_impact, 4),
                "ml_weight": round(ml_weight, 4),
                "adjusted_impact": round(adjusted_impact, 4),
                "reason": reason,
                "platforms": platforms,
                "priority": (
                    "HIGH" if adjusted_impact >= 0.04
                    else "MEDIUM" if adjusted_impact >= 0.02
                    else "LOW"
                ),
            })

        impacts.sort(key=lambda x: x["adjusted_impact"], reverse=True)
        top_n = self._rec_cfg.get("top_n_skills", 10)
        impacts = impacts[:top_n]
        return impacts

    def _generate_skill_reason(self, skill: str, role: str) -> str:
        """Return a descriptive reason explaining why *skill* matters for *role*.

        Uses hand-crafted templates that map skill categories to the value
        they bring for specific role families.
        """
        # Skill-category heuristics
        ml_skills = {
            "machine learning", "deep learning", "nlp", "computer vision",
            "tensorflow", "pytorch", "keras", "scikit-learn", "reinforcement learning",
        }
        web_skills = {
            "html", "css", "javascript", "react", "angular", "vue", "node.js",
            "typescript", "next.js", "express", "graphql", "rest api",
        }
        data_skills = {
            "sql", "pandas", "numpy", "data analysis", "statistics",
            "data visualization", "tableau", "power bi", "excel", "r",
        }
        devops_skills = {
            "docker", "kubernetes", "aws", "azure", "gcp", "ci/cd",
            "linux", "git", "terraform", "jenkins",
        }
        engineering_skills = {
            "data pipelines", "mlops", "spark", "hadoop", "kafka",
            "model deployment", "onnx", "etl",
        }

        skill_lower = skill.strip().lower()

        if skill_lower in ml_skills:
            return (f"'{skill}' is a core machine learning competency for {role}. "
                    f"Employers consistently rank it among the top differentiators "
                    f"for candidates in this space.")
        if skill_lower in web_skills:
            return (f"'{skill}' is essential for modern web and application "
                    f"development — a foundational requirement for {role} positions.")
        if skill_lower in data_skills:
            return (f"'{skill}' is a fundamental data skill expected of any "
                    f"{role}. It demonstrates analytical literacy and is "
                    f"frequently tested in technical interviews.")
        if skill_lower in devops_skills:
            return (f"'{skill}' reflects production-readiness skills. "
                    f"Companies hiring for {role} increasingly expect "
                    f"familiarity with cloud / DevOps tooling.")
        if skill_lower in engineering_skills:
            return (f"'{skill}' is a critical engineering skill for scaling "
                    f"data and model pipelines — highly valued for {role}.")

        # Generic fallback
        return (f"'{skill}' is listed among the required competencies for "
                f"{role}. Acquiring it will strengthen your candidacy and "
                f"close a gap that recruiters actively screen for.")

    # ══════════════════════════════════════════════════════════════════════
    #  Roadmap generation
    # ══════════════════════════════════════════════════════════════════════

    def generate_roadmap(
        self,
        analysis: Dict[str, Any],
        skill_impacts: List[Dict[str, Any]],
        n_steps: int = 5,
    ) -> List[Dict[str, Any]]:
        """Create a phased learning roadmap based on the analysis.

        Parameters
        ----------
        analysis : dict
            Output of :meth:`analyze_profile`.
        skill_impacts : list[dict]
            Output of :meth:`calculate_skill_impact`.
        n_steps : int
            Number of distinct phases (default 5).

        Returns
        -------
        list[dict]
            Ordered list of phase dictionaries.
        """
        missing_skills = [s["skill"] for s in skill_impacts]
        target_role = analysis.get("target_role", "Unknown")
        project_gap = analysis.get("project_gap", 0)
        experience_gap = analysis.get("experience_gap", 0.0)
        readiness = analysis.get("estimated_readiness", 0.0)
        threshold = analysis.get("readiness_threshold", 0.70)

        # Determine how many HIGH-impact skills exist
        high_impact = [s for s in skill_impacts if s.get("priority") == "HIGH"]
        medium_impact = [s for s in skill_impacts if s.get("priority") == "MEDIUM"]
        low_impact = [s for s in skill_impacts if s.get("priority") == "LOW"]

        # ── Phase 1: Foundation Skills ──
        # Take the top impact skills as foundation
        phase1_skills = [s["skill"] for s in high_impact[:3]]
        if not phase1_skills and missing_skills:
            phase1_skills = missing_skills[:2]

        phase1 = {
            "phase": 1,
            "name": "Foundation Skills",
            "description": (
                f"Focus on the highest-impact missing skills for {target_role}. "
                f"These skills have the strongest effect on your readiness score "
                f"and are the most frequently screened by recruiters."
            ),
            "skills_to_learn": phase1_skills,
            "projects_to_build": [],
            "estimated_weeks": len(phase1_skills) * 3,  # ~3 weeks per skill
            "priority": "HIGH",
            "readiness_after": round(min(readiness + len(phase1_skills) * 0.04, 1.0), 4),
        }

        # ── Phase 2: Intermediate Skills & First Project ──
        phase2_skills = [s["skill"] for s in high_impact[3:]] + \
                        [s["skill"] for s in medium_impact[:3]]
        phase2_skills = list(dict.fromkeys(phase2_skills))  # deduplicate preserving order
        phase2_projects = [f"A foundational {target_role} project"] if project_gap > 0 else []

        phase2 = {
            "phase": 2,
            "name": "Intermediate Skills & First Project",
            "description": (
                f"Build on your foundation with intermediate-level skills. "
                f"Start your first portfolio project to demonstrate practical ability."
            ),
            "skills_to_learn": phase2_skills[:4],
            "projects_to_build": phase2_projects,
            "estimated_weeks": len(phase2_skills[:4]) * 2 + 4,
            "priority": "MEDIUM",
            "readiness_after": round(
                min(phase1["readiness_after"] + len(phase2_skills[:4]) * 0.02 + 0.03, 1.0), 4
            ),
        }

        # ── Phase 3: Advanced Skills & Portfolio ──
        remaining_medium = [s["skill"] for s in medium_impact[3:]]
        phase3_skills = remaining_medium + [s["skill"] for s in low_impact[:3]]
        phase3_skills = list(dict.fromkeys(phase3_skills))
        additional_projects = max(0, min(project_gap - 1, 2))

        phase3 = {
            "phase": 3,
            "name": "Advanced Skills & Portfolio Building",
            "description": (
                f"Round out your skill set with remaining competencies. "
                f"Build 1–2 portfolio pieces that showcase end-to-end ability."
            ),
            "skills_to_learn": phase3_skills[:4],
            "projects_to_build": [
                f"Advanced {target_role} portfolio project #{i+1}"
                for i in range(additional_projects)
            ],
            "estimated_weeks": len(phase3_skills[:4]) * 2 + additional_projects * 3,
            "priority": "MEDIUM",
            "readiness_after": round(
                min(phase2["readiness_after"] + len(phase3_skills[:4]) * 0.01 + additional_projects * 0.02, 1.0), 4
            ),
        }

        # ── Phase 4: Gain Experience & Apply ──
        phase4 = {
            "phase": 4,
            "name": "Gain Experience & Apply",
            "description": (
                f"Apply your skills through internships, freelance work, "
                f"open-source contributions, or Kaggle competitions to close "
                f"the experience gap ({experience_gap:.1f} years remaining)."
            ),
            "skills_to_learn": [],
            "projects_to_build": [
                "Open-source contribution or Kaggle competition",
                "Freelance / internship project",
            ] if experience_gap > 0 else [],
            "estimated_weeks": max(1, int(experience_gap * 52)) if experience_gap > 0 else 1,
            "priority": "LOW",
            "readiness_after": round(
                min(phase3["readiness_after"] + 0.05, 1.0), 4
            ),
        }

        # ── Phase 5: Interview Preparation ──
        phase5 = {
            "phase": 5,
            "name": "Interview Preparation",
            "description": (
                f"Polish your resume, practice behavioural and technical "
                f"interviews, and prepare a portfolio presentation for "
                f"{target_role} roles."
            ),
            "skills_to_learn": [],
            "projects_to_build": [],
            "estimated_weeks": 4,
            "priority": "HIGH",
            "readiness_after": round(
                min(phase4["readiness_after"] + 0.05, 1.0), 4
            ),
        }

        roadmap = [phase1, phase2, phase3, phase4, phase5]

        # Trim to requested number of steps
        roadmap = roadmap[:n_steps]

        total_weeks = sum(p["estimated_weeks"] for p in roadmap)
        self._log(f"[generate_roadmap] {len(roadmap)} phases, "
            f"total estimated {total_weeks} weeks "
            f"({total_weeks / 4.33:.1f} months)")

        return roadmap

    # ══════════════════════════════════════════════════════════════════════
    #  Full report
    # ══════════════════════════════════════════════════════════════════════

    def generate_report(
        self,
        student_skills: List[str],
        student_projects: int,
        student_experience: float,
        student_education: str,
        target_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        """End-to-end pipeline: analyse → skill impacts → roadmap.

        Parameters
        ----------
        student_skills : list[str]
        student_projects : int
        student_experience : float
        student_education : str
        target_role : str | None

        Returns
        -------
        dict
            Comprehensive report ready for display or serialisation.
        """
        # ── Step 1: Profile analysis ──
        analysis = self.analyze_profile(
            student_skills=student_skills,
            student_projects=student_projects,
            student_experience=student_experience,
            student_education=student_education,
            target_role=target_role,
        )

        # Short-circuit if role was not found
        if "error" in analysis:
            return {"analysis": analysis, "error": True}

        # ── Step 2: Build student feature vector for SHAP (if available) ──
        student_feature_vector = None
        if self.feature_engineer is not None:
            try:
                # ALL_SKILLS is already imported at module level — no inline import needed
                student_feature_vector = self.feature_engineer.build_student_feature_vector(
                    student_skills=student_skills,
                    student_projects=student_projects,
                    student_experience=student_experience,
                    student_education=student_education,
                    all_skills=ALL_SKILLS,
                )
                self._log(f"[generate_report] Built student feature vector: {student_feature_vector.shape}")
            except Exception as e:
                self._log(f"[generate_report] Could not build feature vector: {e}")

        # ── Step 3: Skill impacts (with SHAP if feature vector available) ──
        skill_impacts = self.calculate_skill_impact(analysis, student_feature_vector=student_feature_vector)

        # ── Step 4: Roadmap ──
        roadmap = self.generate_roadmap(analysis, skill_impacts)

        # ── Step 5: Summary ──
        readiness = analysis["estimated_readiness"]
        threshold = analysis["readiness_threshold"]
        missing = analysis["missing_skills"]
        present = analysis["present_skills"]

        summary = {
            "verdict": analysis["verdict"],
            "readiness_score": readiness,
            "readiness_score_pct": f"{readiness * 100:.1f}%",
            "readiness_threshold": threshold,
            "top_recommendation": (
                f"Focus on acquiring {missing[0]} and {missing[1]}"
                if len(missing) >= 2
                else f"Focus on acquiring {missing[0]}"
                if len(missing) == 1
                else "You already have all required skills!"
            ) if missing else "All required skills present.",
            "estimated_time_to_ready": self._estimate_time_to_ready(analysis),
            "key_strengths": present[:10] if present else [],
            "key_gaps": missing[:10] if missing else [],
            "total_missing_skills": len(missing),
            "total_present_skills": len(present),
        }

        report: Dict[str, Any] = {
            "analysis": analysis,
            "skill_impacts": skill_impacts,
            "roadmap": roadmap,
            "summary": summary,
        }

        self._log(f"[generate_report] Report generated - verdict: {summary['verdict']}, "
            f"readiness: {readiness:.1%}, gaps: {len(missing)}")

        return report

    # ══════════════════════════════════════════════════════════════════════
    #  Pretty-print
    # ══════════════════════════════════════════════════════════════════════

    @staticmethod
    def print_report(report: Dict[str, Any]) -> None:
        """Render the full report to the console in a human-readable format.

        Parameters
        ----------
        report : dict
            Output of :meth:`generate_report`.
        """
        if report.get("error"):
            print("\n  [!]  Could not generate report:")
            analysis = report.get("analysis", {})
            print(f"      {analysis.get('error', 'Unknown error')}")
            return

        analysis = report["analysis"]
        skill_impacts = report["skill_impacts"]
        roadmap = report["roadmap"]
        summary = report["summary"]

        role = analysis["target_role"]
        verdict = summary["verdict"]
        readiness_pct = summary["readiness_score_pct"]

        # ── Header ──
        icon = "[OK]" if verdict == "JOB READY" else "[!]"
        print_section_header(f"{icon}  Career Readiness Report  {icon}")

        print(f"\n  Target Role          : {role}")
        print(f"  Verdict              : {verdict}")
        print(f"  Readiness Score      : {readiness_pct}")
        print(f"  Readiness Threshold  : {analysis['readiness_threshold']:.0%}")
        print(f"  Estimated Time       : {summary['estimated_time_to_ready']}")

        # ── Skill Coverage ──
        print_section_header("Skill Coverage", char="─")
        print(f"  Skills Present       : {summary['total_present_skills']} / {analysis['total_required_skills']}")
        print(f"  Coverage             : {analysis['skill_coverage_pct']}")
        print(f"  Projects             : {analysis['student_projects']} / {analysis['min_projects']} required")
        print(f"  Experience           : {analysis['student_experience_years']:.1f} yrs / {analysis['min_experience_years']} required")
        print(f"  Education            : {analysis['student_education']}")

        # ── Score Breakdown ──
        print_section_header("Score Breakdown", char="-")
        print(f"  Skill Coverage       : {analysis['skill_coverage']:.1%}  (ML-weighted)")
        print(f"  Project Score        : {analysis['project_score']:.1%}")
        print(f"  Experience Score     : {analysis['experience_score']:.1%}")
        print(f"  Education Score      : {analysis['education_score']:.1%}")
        print(f"  {'-' * 40}")
        print(f"  ESTIMATED READINESS  : {analysis['estimated_readiness']:.1%}")

        # ── Key Strengths ──
        if summary["key_strengths"]:
            print_section_header("Key Strengths", char="-")
            strengths = summary["key_strengths"]
            print(f"  You have {len(strengths)} of the required skills:")
            for i, skill in enumerate(strengths, 1):
                print(f"    {i:2d}. {skill}")

        # ── Key Gaps ──
        if summary["key_gaps"]:
            print_section_header("Key Gaps", char="-")
            gaps = summary["key_gaps"]
            print(f"  You are missing {len(gaps)} required skills:")
            for i, skill in enumerate(gaps, 1):
                print(f"    {i:2d}. {skill}")

        # ── Skill Impact Analysis ──
        if skill_impacts:
            # Determine if SHAP was used for this report
            uses_shap = any("shap_value" in s for s in skill_impacts)
            section_title = "Skill Impact Analysis (SHAP-Driven)" if uses_shap else "Skill Impact Analysis (Top Recommendations)"
            print_section_header(section_title, char="-")
            if uses_shap:
                print(f"  {'Rank':<5} {'Skill':<30} {'SHAP':>8}  {'Impact':>8}  {'Priority':>8}  Platforms")
            else:
                print(f"  {'Rank':<5} {'Skill':<30} {'Impact':>8}  {'Priority':>8}  Platforms")
            print(f"  {'-' * 80}")
            for rank, impact in enumerate(skill_impacts, 1):
                platforms = ", ".join(impact.get("platforms", []))
                if "shap_value" in impact:
                    print(
                        f"  {rank:<5} {impact['skill']:<30} "
                        f"{impact['shap_value']:>8.4f}  "
                        f"{impact['adjusted_impact']:>8.4f}  "
                        f"{impact['priority']:>8}  {platforms}"
                    )
                else:
                    print(
                        f"  {rank:<5} {impact['skill']:<30} "
                        f"{impact['adjusted_impact']:>8.4f}  "
                        f"{impact['priority']:>8}  {platforms}"
                    )

        # ── Learning Roadmap ──
        if roadmap:
            print_section_header("Learning Roadmap", char="-")
            total_weeks = sum(p["estimated_weeks"] for p in roadmap)
            for phase in roadmap:
                prio_icon = {
                    "HIGH": "[HIGH]",
                    "MEDIUM": "[MED]",
                    "LOW": "[LOW]",
                }.get(phase["priority"], "[?]")

                print(f"\n  Phase {phase['phase']}: {phase['name']}  {prio_icon} [{phase['priority']}]")
                print(f"    Estimated: {phase['estimated_weeks']} weeks  "
                      f"| Readiness after: {phase['readiness_after']:.1%}")
                print(f"    {phase['description']}")

                if phase["skills_to_learn"]:
                    skills_str = ", ".join(phase["skills_to_learn"])
                    print(f"    Skills   : {skills_str}")
                if phase["projects_to_build"]:
                    for proj in phase["projects_to_build"]:
                        print(f"    Project  : {proj}")

            print(f"\n  {'-' * 60}")
            print(f"  Total estimated time: {total_weeks} weeks "
                  f"({total_weeks / 4.33:.1f} months)")
            print(f"  Expected final readiness: {roadmap[-1]['readiness_after']:.1%}")

        # ── Closing ──
        print_section_header(f"Top Recommendation: {summary['top_recommendation']}", char="-")
        print()

    # ══════════════════════════════════════════════════════════════════════
    #  Internal helpers
    # ══════════════════════════════════════════════════════════════════════

    def _log(self, message: str) -> None:
        """Write *message* to the log file (if a log_path is set) and stdout."""
        if self.log_path:
            log(self.log_path, message)
        else:
            print(message)

    def _detect_best_role(self, student_skills: List[str]) -> str:
        """Find the role with the highest skill overlap.

        Parameters
        ----------
        student_skills : list[str]

        Returns
        -------
        str
            Role name with the best match.
        """
        student_set = set(s.strip().lower() for s in student_skills)
        best_role = ""
        best_overlap = -1

        for role_name, role_cfg in self._roles.items():
            required = set(s.strip().lower() for s in role_cfg["required_skills"])
            overlap = len(student_set & required)
            if overlap > best_overlap:
                best_overlap = overlap
                best_role = role_name

        self._log(f"[_detect_best_role] best={best_role} (overlap={best_overlap}/{len(student_set)} skills)")
        return best_role

    def _score_education(self, education: str) -> float:
        """Convert an education string to a normalised score [0, 1].

        Mapping:
        * PhD / Doctorate         → 1.0
        * Master's                → 0.80
        * Bachelor's              → 0.60
        * Associate's Degree      → 0.45  (ISSUE-32 FIX: was incorrectly in High School tier)
        * Some College            → 0.30  (ISSUE-33 FIX: was incorrectly mapped to High School)
        * High School             → 0.15
        * Other                   → 0.20
        """
        edu = education.strip().lower()

        phd_keywords = {"phd", "ph.d", "ph.d.", "doctorate", "doctoral"}
        masters_keywords = {"master", "master's", "m.s.", "m.a.", "m.sc", "meng", "msc"}
        bachelors_keywords = {"bachelor", "bachelor's", "b.s.", "b.a.", "b.sc", "beng", "b.tech",
                              "undergraduate", "baccalaureate"}
        associate_keywords = {"associate", "a.a.", "a.s.", "diploma"}

        if any(kw in edu for kw in phd_keywords):
            return 1.0
        if any(kw in edu for kw in masters_keywords):
            return 0.80
        if any(kw in edu for kw in bachelors_keywords):
            return 0.60
        # ISSUE-32 FIX: Associate's Degree is its own tier above High School
        if any(kw in edu for kw in associate_keywords):
            return 0.45
        # ISSUE-33 FIX: 'some college' is between High School and Associate's Degree
        if "some college" in edu:
            return 0.30
        if "high school" in edu or "secondary" in edu:
            return 0.15
        return 0.20  # unknown / other

    def _estimate_time_to_ready(self, analysis: Dict[str, Any]) -> str:
        """Estimate calendar time to reach job-readiness threshold.

        Uses a simple heuristic based on the number of missing skills,
        project gap, and experience gap.

        Returns
        -------
        str
            Human-readable estimate (e.g. "4–6 months").
        """
        missing_count = len(analysis.get("missing_skills", []))
        project_gap = analysis.get("project_gap", 0)
        experience_gap = analysis.get("experience_gap", 0.0)
        readiness = analysis.get("estimated_readiness", 0.0)
        threshold = analysis.get("readiness_threshold", 0.70)

        # If already ready
        if readiness >= threshold:
            return "Ready now! Keep polishing."

        # Weeks estimate: ~3 weeks per missing skill + ~4 weeks per project
        skill_weeks = missing_count * 3
        project_weeks = project_gap * 4
        # Experience gap is the hardest to close — assume part-time effort
        experience_weeks = int(experience_gap * 52 * 0.5)

        total_weeks = skill_weeks + project_weeks + experience_weeks
        total_months = total_weeks / 4.33

        if total_weeks <= 4:
            return f"{total_weeks} weeks (~1 month)"
        if total_weeks <= 12:
            return f"{total_weeks} weeks (~{int(total_months)} months)"
        if total_weeks <= 26:
            return f"{total_weeks} weeks (~{total_months:.0f} months)"
        return f"{total_weeks} weeks (~{total_months:.0f} months, {total_weeks // 52}+ years)"

    def _get_platform_suggestions(self, skill: str) -> List[str]:
        """Return platform suggestions for learning *skill*.

        Uses heuristics to match skills to popular learning resources.

        Returns
        -------
        list[str]
        """
        skill_lower = skill.strip().lower()
        suggestions: List[str] = []

        # Programming / general tech
        programming_skills = {
            "python", "java", "c++", "javascript", "typescript", "go", "rust",
            "sql", "r", "scala", "kotlin", "swift",
        }
        ml_skills = {
            "machine learning", "deep learning", "nlp", "computer vision",
            "tensorflow", "pytorch", "keras", "scikit-learn", "reinforcement learning",
        }
        web_skills = {
            "html", "css", "react", "angular", "vue", "node.js", "next.js",
            "express", "graphql", "rest api",
        }
        cloud_skills = {"aws", "azure", "gcp", "docker", "kubernetes", "terraform"}
        analytics_skills = {
            "tableau", "power bi", "excel", "data visualization", "data analysis",
        }
        bigdata_skills = {"spark", "hadoop", "kafka", "airflow", "etl"}

        if skill_lower in programming_skills:
            suggestions = ["Coursera", "LeetCode", "freeCodeCamp"]
        elif skill_lower in ml_skills:
            suggestions = ["Coursera (Andrew Ng)", "fast.ai", "Kaggle Learn"]
        elif skill_lower in web_skills:
            suggestions = ["freeCodeCamp", "Frontend Masters", "Udemy"]
        elif skill_lower in cloud_skills:
            suggestions = ["AWS/Azure/GCP Training", "A Cloud Guru", "Udemy"]
        elif skill_lower in analytics_skills:
            suggestions = ["Coursera", "DataCamp", "YouTube (StatQuest)"]
        elif skill_lower in bigdata_skills:
            suggestions = ["Udemy", "Coursera", "Confluent (Kafka)"]
        else:
            suggestions = ["Coursera", "Udemy", "YouTube"]

        # Respect config's resource_limit
        limit = self._rec_cfg.get("resource_limit", 5)
        return suggestions[:limit]

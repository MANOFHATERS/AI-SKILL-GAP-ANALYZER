"""
Utility module for the AI Career & Skill Gap Analyzer.

Provides helpers for logging, model persistence, result serialisation,
formatted console output, and execution timing.
"""

from __future__ import annotations

import functools
import json
import os
import pickle
import time
from datetime import datetime
from typing import Any

import joblib


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def setup_logging(log_name: str = "run") -> str:
    """Create the logs directory (if needed) and return a log-file path.

    Parameters
    ----------
    log_name : str
        Base name used to build the filename (e.g. ``"run"`` →
        ``"run_20250101_120000.log"``).

    Returns
    -------
    str
        Absolute path to the created log file.
    """
    logs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(logs_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(logs_dir, f"{log_name}_{timestamp}.log")

    # Write an initial header so the file is not empty
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(f"{'=' * 72}\n")
        fh.write(f"  Log started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write(f"  Log file    : {log_path}\n")
        fh.write(f"{'=' * 72}\n\n")

    return log_path


def log(log_path: str, message: str) -> None:
    """Append a timestamped *message* to the log file **and** print it.

    Parameters
    ----------
    log_path : str
        Path to the log file (typically returned by :func:`setup_logging`).
    message : str
        Free-form message string.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}]  {message}"

    # Write to file
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # Also echo to stdout
    print(line)


# ---------------------------------------------------------------------------
# Model persistence (joblib)
# ---------------------------------------------------------------------------

def save_model(model: Any, model_name: str, model_dir: str = "models") -> str:
    """Persist a trained model to disk with ``joblib``.

    Parameters
    ----------
    model : Any
        A scikit-learn / XGBoost / picklable model object.
    model_name : str
        Filename **without** extension (``.joblib`` is appended).
    model_dir : str
        Directory to save into (created if missing).

    Returns
    -------
    str
        Absolute path of the saved file.
    """
    os.makedirs(model_dir, exist_ok=True)
    filepath = os.path.join(model_dir, f"{model_name}.joblib")
    joblib.dump(model, filepath)
    return filepath


def load_model(model_name: str, model_dir: str = "models") -> Any:
    """Load a previously saved model from disk.

    Parameters
    ----------
    model_name : str
        Filename **without** extension (``.joblib`` is appended).
    model_dir : str
        Directory containing the model file.

    Returns
    -------
    Any
        The deserialized model object.
    """
    filepath = os.path.join(model_dir, f"{model_name}.joblib")
    return joblib.load(filepath)


# ---------------------------------------------------------------------------
# Results persistence (JSON + pickle)
# ---------------------------------------------------------------------------

def save_results(results: Any, filename: str, results_dir: str = "results") -> str:
    """Save results to disk in **both** JSON and pickle formats.

    If *results* is not JSON-serialisable the JSON write is skipped
    silently.

    Parameters
    ----------
    results : Any
        Data structure to persist (dict, list, numpy array, etc.).
    filename : str
        Base name **without** extension.
    results_dir : str
        Directory to save into (created if missing).

    Returns
    -------
    str
        Path to the pickle file (primary artefact).
    """
    os.makedirs(results_dir, exist_ok=True)

    # Pickle (always works for Python objects)
    pkl_path = os.path.join(results_dir, f"{filename}.pkl")
    with open(pkl_path, "wb") as fh:
        # FIX LOW-1: Specify protocol so pickles are reproducible across
        # Python versions (default protocol varies by interpreter version).
        pickle.dump(results, fh, protocol=pickle.HIGHEST_PROTOCOL)

    # JSON (best-effort)
    json_path = os.path.join(results_dir, f"{filename}.json")
    try:
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=str)
    except (TypeError, ValueError):
        pass  # non-serialisable — that's fine

    return pkl_path


def load_results(filename: str, results_dir: str = "results") -> Any:
    """Load results from a pickle file.

    Parameters
    ----------
    filename : str
        Base name **without** extension (``.pkl`` is appended).
    results_dir : str
        Directory containing the results file.

    Returns
    -------
    Any
        The deserialised results object.
    """
    filepath = os.path.join(results_dir, f"{filename}.pkl")
    with open(filepath, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# Console formatting
# ---------------------------------------------------------------------------

def print_section_header(title: str, char: str = "=", width: int = 72) -> None:
    """Print a centred section header to stdout.

    Example::

        >>> print_section_header("Model Training")
        ====================================================================
                                Model Training
        ====================================================================

    Parameters
    ----------
    title : str
        Header text.
    char : str
        Repeated border character.
    width : int
        Total width of each border line.
    """
    border = char * width
    print(f"\n{border}")
    print(f"{title:^{width}}")
    print(f"{border}")


def print_metrics(metrics: dict[str, float], model_name: str = "") -> None:
    """Pretty-print a dictionary of evaluation metrics.

    Handles both **classification** keys (e.g. ``accuracy``,
    ``precision``, ``recall``, ``f1``) and **regression** keys (e.g.
    ``mse``, ``rmse``, ``mae``, ``r2``).

    Parameters
    ----------
    metrics : dict
        Mapping of metric name → value.
    model_name : str
        Optional label printed above the table.
    """
    if model_name:
        print(f"\n  Model: {model_name}")
    print(f"  {'Metric':<28} {'Value':>12}")
    print(f"  {'-' * 42}")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"  {name:<28} {value:>12.4f}")
        else:
            print(f"  {name:<28} {str(value):>12}")

    print()


def print_skill_ranking(
    skill_importance: dict[str, float],
    top_n: int = 15,
) -> None:
    """Pretty-print ranked skills with a simple bar visualisation.

    Parameters
    ----------
    skill_importance : dict
        Mapping ``skill_name → importance_score``.
    top_n : int
        Number of top skills to display.
    """
    sorted_skills = sorted(skill_importance.items(), key=lambda x: x[1], reverse=True)
    max_bar_len = 30

    # Determine the widest skill name for alignment
    max_name_len = max((len(name) for name, _ in sorted_skills[:top_n]), default=0)

    print(f"\n  {'Rank':<5} {'Skill':<{max_name_len + 2}} {'Importance':>10}  Bar")
    print(f"  {'-' * (max_name_len + max_bar_len + 30)}")

    for rank, (skill, score) in enumerate(sorted_skills[:top_n], start=1):
        max_score = sorted_skills[0][1] if sorted_skills else 1
        bar_len = int(round(score / max_score * max_bar_len)) if max_score > 0 else 0
        bar = "#" * bar_len  # ASCII bar (safe on all terminals)
        print(
            f"  {rank:<5} {skill:<{max_name_len + 2}} "
            f"{score:>10.4f}  {bar}"
        )

    print()


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------

def timer(func):
    """Decorator that logs a function's wall-clock execution time.

    Prints elapsed time on completion and returns the original return
    value unchanged.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"  [timer]  {func.__name__} completed in {elapsed:.4f} s")
        return result

    return wrapper

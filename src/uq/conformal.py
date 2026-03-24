"""
uq/conformal.py — Conformal prediction wrappers for simulation uncertainty.

Uses MAPIE (Model-Agnostic Prediction Interval Estimation) to wrap
arbitrary regression models with coverage-guaranteed prediction intervals.

Key references:
  - CUQDyn1/CUQDyn2: Pitt et al., PLOS CB 2025 (for dynamical systems)
  - MAPIE: Taquet et al. 2022; scikit-learn-contrib/MAPIE
  - Conformal time series: Angelopoulos et al. 2023
"""

import warnings
import numpy as np
import pandas as pd
from typing import Optional, Union

try:
    from mapie.regression import MapieRegressor
    from mapie.metrics import regression_coverage_score
    MAPIE_AVAILABLE = True
except ImportError:
    MAPIE_AVAILABLE = False
    warnings.warn("MAPIE not installed. Conformal prediction unavailable. pip install mapie")

from sklearn.ensemble import RandomForestRegressor
from sklearn.base import BaseEstimator


def fit_conformal_regressor(
    model: BaseEstimator,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    alpha: float = 0.1,
    method: str = "plus",
    cv: Union[int, str] = 5,
) -> "MapieRegressor | None":
    """
    Fit a conformal prediction regressor using MAPIE.

    Args:
        model: fitted sklearn-compatible regressor
        X_cal: calibration features (n_cal, n_features)
        y_cal: calibration targets (n_cal,)
        alpha: miscoverage rate (0.1 = 90% prediction intervals)
        method: MAPIE method ('plus', 'base', 'minmax', 'quantile')
        cv: cross-validation strategy

    Returns:
        Fitted MapieRegressor, or None if MAPIE unavailable.
    """
    if not MAPIE_AVAILABLE:
        warnings.warn("MAPIE not available. Returning None.")
        return None

    try:
        mapie = MapieRegressor(
            estimator=model,
            method=method,
            cv=cv,
            random_state=42,
        )
        mapie.fit(X_cal, y_cal)
        return mapie

    except Exception as exc:
        warnings.warn(f"MAPIE fitting failed: {exc}")
        return None


def predict_with_intervals(
    fitted_model: "MapieRegressor",
    X_new: np.ndarray,
    alpha: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate predictions with conformal prediction intervals.

    Args:
        fitted_model: fitted MapieRegressor
        X_new: new input features (n_new, n_features)
        alpha: desired miscoverage rate

    Returns:
        (y_pred, y_lower, y_upper) — point predictions and interval bounds.
    """
    if fitted_model is None:
        n = len(X_new)
        zeros = np.zeros(n)
        return zeros, zeros - 1, zeros + 1

    try:
        y_pred, y_pis = fitted_model.predict(X_new, alpha=alpha)
        y_lower = y_pis[:, 0, 0]
        y_upper = y_pis[:, 1, 0]
        return y_pred, y_lower, y_upper
    except Exception as exc:
        warnings.warn(f"MAPIE prediction failed: {exc}")
        n = len(X_new)
        return np.zeros(n), np.zeros(n) - 1, np.zeros(n) + 1


def calibration_check(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    alpha: float = 0.1,
) -> dict:
    """
    Verify empirical coverage of prediction intervals.

    Args:
        y_true: true values
        y_lower: lower bounds of prediction intervals
        y_upper: upper bounds of prediction intervals
        alpha: nominal miscoverage rate (target coverage = 1 - alpha)

    Returns:
        dict with coverage statistics.
    """
    in_interval = (y_true >= y_lower) & (y_true <= y_upper)
    empirical_coverage = float(np.mean(in_interval))
    target_coverage = 1.0 - alpha

    return {
        "empirical_coverage": empirical_coverage,
        "target_coverage": target_coverage,
        "coverage_gap": empirical_coverage - target_coverage,
        "is_valid": empirical_coverage >= target_coverage - 0.02,  # 2% tolerance
        "n_samples": len(y_true),
    }


def interval_width_score(
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> dict:
    """
    Compute interval width statistics as an exploration signal.

    Wide intervals = high uncertainty = high value for next simulation.

    Args:
        y_lower, y_upper: prediction interval bounds

    Returns:
        dict with width statistics.
    """
    widths = y_upper - y_lower
    return {
        "mean_width": float(np.mean(widths)),
        "max_width": float(np.max(widths)),
        "std_width": float(np.std(widths)),
        "exploration_score": float(np.mean(widths)),  # use as active learning signal
    }


def build_simulation_conformal_predictor(
    sim_results_history: list[dict],
    target_species: str,
    feature_params: list[str],
    alpha: float = 0.1,
) -> "MapieRegressor | None":
    """
    Build a conformal predictor for simulation outcomes from history.

    Args:
        sim_results_history: list of (params_dict, sim_output_dict) tuples
        target_species: name of output species to predict
        feature_params: list of parameter names to use as features
        alpha: miscoverage rate

    Returns:
        Fitted MapieRegressor for the target species endpoint.
    """
    if len(sim_results_history) < 20:
        warnings.warn(
            f"Only {len(sim_results_history)} simulations available. "
            "Need ≥20 for conformal calibration. Returning None."
        )
        return None

    rows = []
    for params, outputs in sim_results_history:
        feature_row = [params.get(p, 0.0) for p in feature_params]
        if target_species in outputs and isinstance(outputs[target_species], np.ndarray):
            # Use steady-state endpoint as target
            endpoint = float(np.mean(outputs[target_species][-10:]))
            rows.append(feature_row + [endpoint])

    if len(rows) < 20:
        return None

    data = np.array(rows)
    X = data[:, :-1]
    y = data[:, -1]

    base_model = RandomForestRegressor(n_estimators=50, random_state=42)
    base_model.fit(X, y)

    return fit_conformal_regressor(base_model, X, y, alpha=alpha)

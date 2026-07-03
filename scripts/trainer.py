"""Train one regressor per output property with K-fold CV metrics.

Supported model types:
    - ``"catboost"`` : CatBoostRegressor
    - ``"gp"``       : sklearn GaussianProcessRegressor with a fixed Matern kernel
                       (same shape of kernel as the legacy ``tal_v2.py`` script)
    - ``"ensemble"`` : simple mean of the CatBoost and GP predictions (default)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler


DEFAULT_CATBOOST_PARAMS: dict[str, Any] = {
    "iterations": 300,
    "learning_rate": 0.08,
    "depth": 4,
    "loss_function": "RMSE",
    "bagging_temperature": 0.3,
    "od_type": "Iter",
    "od_wait": 50,
    "verbose": False,
}


DEFAULT_GP_PARAMS: dict[str, Any] = {
    "length_scale": 2.0,
    "nu": 1.5,
    "constant": 0.5,
    "alpha": 0.002,
    "n_restarts_optimizer": 10,
    "normalize_y": True,
}


@dataclass
class ModelResult:
    """Per-property training result."""

    name: str
    model: Any
    model_type: str
    y_true: np.ndarray
    y_pred_cv: np.ndarray
    r2: float
    mae: float
    feature_names: list[str] = field(default_factory=list)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(X, dtype=float))

    def feature_importance(self) -> Optional[pd.Series]:
        """Return CatBoost feature importance when available, else ``None``."""

        fi = _get_catboost_importance(self.model)
        if fi is None:
            return None
        return pd.Series(fi, index=self.feature_names, name=self.name)


def _make_catboost(params: Optional[dict[str, Any]] = None, random_state: int = 21):
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "catboost is required. Install with `pip install catboost`."
        ) from exc

    merged = {**DEFAULT_CATBOOST_PARAMS, **(params or {})}
    merged.setdefault("random_seed", random_state)
    return CatBoostRegressor(**merged)


def _make_gp(params: Optional[dict[str, Any]] = None, random_state: int = 21):
    p = {**DEFAULT_GP_PARAMS, **(params or {})}
    kernel = ConstantKernel(p["constant"], constant_value_bounds="fixed") * Matern(
        length_scale=p["length_scale"],
        length_scale_bounds="fixed",
        nu=p["nu"],
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=p["alpha"],
        n_restarts_optimizer=p["n_restarts_optimizer"],
        normalize_y=p["normalize_y"],
        random_state=random_state,
    )


def _get_catboost_importance(model: Any) -> Optional[np.ndarray]:
    """Return feature importance for a CatBoost model or an EnsembleModel wrapping one."""

    if hasattr(model, "catboost_importance"):
        return model.catboost_importance()
    if hasattr(model, "get_feature_importance"):
        try:
            return np.asarray(model.get_feature_importance())
        except Exception:  # pragma: no cover
            return None
    return None


class EnsembleModel:
    """Simple average of a CatBoost regressor and a Gaussian process regressor.

    Both sub-models are fitted on the same (X, y) pair. The GP is fitted on
    min-max-scaled inputs — consistent with the legacy ``tal_v2.py`` workflow
    where GP kernels were tuned against scaled features — while CatBoost is
    fitted on the raw inputs.
    """

    def __init__(
        self,
        catboost_params: Optional[dict[str, Any]] = None,
        gp_params: Optional[dict[str, Any]] = None,
        random_state: int = 21,
    ):
        self.catboost = _make_catboost(catboost_params, random_state=random_state)
        self.gp = _make_gp(gp_params, random_state=random_state)
        self._scaler = MinMaxScaler()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsembleModel":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.catboost.fit(X, y)
        self.gp.fit(self._scaler.fit_transform(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        p_cb = np.asarray(self.catboost.predict(X)).ravel()
        p_gp = np.asarray(self.gp.predict(self._scaler.transform(X))).ravel()
        return 0.5 * (p_cb + p_gp)

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        X = np.asarray(X, dtype=float)
        return {
            "catboost": np.asarray(self.catboost.predict(X)).ravel(),
            "gp": np.asarray(self.gp.predict(self._scaler.transform(X))).ravel(),
        }

    def catboost_importance(self) -> np.ndarray:
        return np.asarray(self.catboost.get_feature_importance())


class GPModel:
    """Thin wrapper that scales inputs before fitting / predicting with a GP."""

    def __init__(
        self,
        gp_params: Optional[dict[str, Any]] = None,
        random_state: int = 21,
    ):
        self.gp = _make_gp(gp_params, random_state=random_state)
        self._scaler = MinMaxScaler()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPModel":
        X = np.asarray(X, dtype=float)
        self.gp.fit(self._scaler.fit_transform(X), np.asarray(y, dtype=float))
        return self

    def predict(self, X: np.ndarray, return_std: bool = False):
        Xs = self._scaler.transform(np.asarray(X, dtype=float))
        if return_std:
            mean, std = self.gp.predict(Xs, return_std=True)
            return np.asarray(mean).ravel(), np.asarray(std).ravel()
        return np.asarray(self.gp.predict(Xs)).ravel()


def _build_model(
    model_type: str,
    catboost_params: Optional[dict[str, Any]],
    gp_params: Optional[dict[str, Any]],
    random_state: int,
):
    mt = model_type.lower()
    if mt == "catboost":
        return _make_catboost(catboost_params, random_state=random_state)
    if mt == "gp":
        return GPModel(gp_params, random_state=random_state)
    if mt == "ensemble":
        return EnsembleModel(catboost_params, gp_params, random_state=random_state)
    raise ValueError(
        f"Unknown model_type {model_type!r}. "
        "Use 'catboost', 'gp', or 'ensemble'."
    )


def train_models(
    X: np.ndarray,
    y: np.ndarray,
    output_names: list[str],
    feature_names: Optional[list[str]] = None,
    n_splits: int = 5,
    random_state: int = 21,
    model_type: str = "ensemble",
    catboost_params: Optional[dict[str, Any]] = None,
    gp_params: Optional[dict[str, Any]] = None,
) -> dict[str, ModelResult]:
    """Train one regressor per output column with K-fold CV.

    Args:
        X: ``(n_samples, n_features)`` input array.
        y: ``(n_samples, n_outputs)`` output array.
        output_names: Column names for ``y``.
        feature_names: Column names for ``X`` (used for feature importance).
        n_splits: K for KFold CV.
        random_state: Seed for KFold shuffle, CatBoost, and GP.
        model_type: ``"catboost"``, ``"gp"``, or ``"ensemble"`` (default).
        catboost_params: Overrides for the default CatBoost parameters.
        gp_params: Overrides for the default GP parameters
            (``length_scale``, ``nu``, ``constant``, ``alpha``,
            ``n_restarts_optimizer``, ``normalize_y``).

    Returns:
        ``{property_name: ModelResult}``.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if len(output_names) != y.shape[1]:
        raise ValueError(
            f"Expected {y.shape[1]} output names, got {len(output_names)}."
        )

    n_feats = X.shape[1]
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(n_feats)]

    n_splits = max(2, min(n_splits, len(X)))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results: dict[str, ModelResult] = {}
    for j, name in enumerate(output_names):
        y_col = y[:, j]
        y_pred_cv = np.empty_like(y_col)

        for train_idx, test_idx in kf.split(X):
            fold_model = _build_model(model_type, catboost_params, gp_params, random_state)
            fold_model.fit(X[train_idx], y_col[train_idx])
            y_pred_cv[test_idx] = np.asarray(fold_model.predict(X[test_idx])).ravel()

        final_model = _build_model(model_type, catboost_params, gp_params, random_state)
        final_model.fit(X, y_col)

        results[name] = ModelResult(
            name=name,
            model=final_model,
            model_type=model_type,
            y_true=y_col,
            y_pred_cv=y_pred_cv,
            r2=float(r2_score(y_col, y_pred_cv)),
            mae=float(mean_absolute_error(y_col, y_pred_cv)),
            feature_names=list(feature_names),
        )

    return results


def cv_metrics_frame(results: dict[str, ModelResult]) -> pd.DataFrame:
    """Return a tidy DataFrame of per-property CV metrics."""

    rows = [
        {
            "property": r.name,
            "model_type": r.model_type,
            "r2": r.r2,
            "mae": r.mae,
            "n": len(r.y_true),
        }
        for r in results.values()
    ]
    return pd.DataFrame(rows)

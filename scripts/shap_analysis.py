"""SHAP analysis for the trained surrogate models.

Mirrors the analysis performed in the legacy ``tal_v2.py`` script:

    import shap
    explainer = shap.Explainer(model.predict, background_df)
    SHAP_values = explainer(background_df)
    shap.plots.bar(SHAP_values, max_display=20)
    shap.plots.beeswarm(SHAP_values, max_display=20)

Works for any model type used in this skill (CatBoost, GP, or the ensemble)
because ``shap.Explainer`` accepts a plain ``predict`` callable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trainer import ModelResult


@dataclass
class ShapResult:
    """Per-property SHAP analysis result."""

    name: str
    values: "np.ndarray"
    feature_names: list[str]
    bar_path: Optional[Path] = None
    beeswarm_path: Optional[Path] = None

    def mean_abs(self) -> pd.Series:
        return pd.Series(
            np.abs(np.asarray(self.values)).mean(axis=0),
            index=self.feature_names,
            name=self.name,
        ).sort_values(ascending=False)


def _import_shap():
    try:
        import shap  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "SHAP is required for this step. Install with `pip install shap`."
        ) from exc
    import shap

    return shap


def _predict_callable(result: ModelResult):
    """Return a plain ``f(X) -> 1-D array`` callable for any model type."""

    def _f(X):
        return np.asarray(result.predict(np.asarray(X))).ravel()

    return _f


def explain_model(
    result: ModelResult,
    background: pd.DataFrame,
    max_display: int = 20,
    save_dir: Optional[Union[str, Path]] = None,
) -> ShapResult:
    """Compute SHAP values for a single property model and save bar + beeswarm plots.

    Args:
        result: A trained ``ModelResult``.
        background: DataFrame of background samples (typically the training set).
        max_display: Number of features to show in plots.
        save_dir: Directory to save plots (``None`` = don't save).
    """

    shap = _import_shap()

    explainer = shap.Explainer(_predict_callable(result), background)
    shap_values = explainer(background)

    bar_path: Optional[Path] = None
    beeswarm_path: Optional[Path] = None

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        slug = _slug(result.name)

        fig = plt.figure(figsize=(8, max(4, 0.35 * max_display)))
        shap.plots.bar(shap_values, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.tight_layout()
        bar_path = out / f"shap_bar_{slug}.png"
        fig.savefig(bar_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        fig = plt.figure(figsize=(8, max(4, 0.35 * max_display)))
        shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.tight_layout()
        beeswarm_path = out / f"shap_beeswarm_{slug}.png"
        fig.savefig(beeswarm_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    return ShapResult(
        name=result.name,
        values=np.asarray(shap_values.values),
        feature_names=list(background.columns),
        bar_path=bar_path,
        beeswarm_path=beeswarm_path,
    )


def explain_all(
    results: dict[str, ModelResult],
    background: pd.DataFrame,
    max_display: int = 20,
    save_dir: Optional[Union[str, Path]] = None,
) -> dict[str, ShapResult]:
    """Run :func:`explain_model` for every property."""

    out: dict[str, ShapResult] = {}
    for name, result in results.items():
        print(f"[puda-optimization] SHAP analysis: {name}")
        out[name] = explain_model(result, background, max_display=max_display, save_dir=save_dir)
    return out


def shap_summary_frame(shap_results: dict[str, ShapResult]) -> pd.DataFrame:
    """Return a wide DataFrame of mean(|SHAP|) per (feature, property)."""

    series = [r.mean_abs() for r in shap_results.values()]
    df = pd.concat(series, axis=1)
    df.columns = list(shap_results.keys())
    df = df.fillna(0.0)
    df["mean"] = df.mean(axis=1)
    return df.sort_values("mean", ascending=False)


def _slug(text: str) -> str:
    keep = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in text)
    return keep.strip("_").lower() or "property"

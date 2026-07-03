"""Plots for the optimization pipeline: parity, feature importance, top candidates."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trainer import ModelResult


def _grid(n: int, ncols: int = 3) -> tuple[int, int]:
    ncols = min(ncols, max(1, n))
    nrows = ceil(n / ncols)
    return nrows, ncols


def _save(fig: plt.Figure, save_path: Optional[Union[str, Path]]) -> Optional[Path]:
    if save_path is None:
        return None
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return save_path


def plot_all_parity(
    results: dict[str, ModelResult],
    save_path: Optional[Union[str, Path]] = None,
    ncols: int = 3,
) -> plt.Figure:
    """Grid of predicted-vs-actual parity plots for every property."""

    names = list(results.keys())
    nrows, ncols = _grid(len(names), ncols=ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.2 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, name in zip(axes, names):
        r = results[name]
        ax.scatter(r.y_true, r.y_pred_cv, alpha=0.7, edgecolor="k", linewidth=0.4)
        lo = float(min(r.y_true.min(), r.y_pred_cv.min()))
        hi = float(max(r.y_true.max(), r.y_pred_cv.max()))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.5)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{name}\nR²={r.r2:.2f}  MAE={r.mae:.3g}")
        ax.grid(alpha=0.3)

    for ax in axes[len(names):]:
        ax.axis("off")

    fig.suptitle("Cross-validated predicted vs actual", y=1.02, fontsize=14)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_feature_importance(
    results: dict[str, ModelResult],
    feature_names: list[str],
    save_path: Optional[Union[str, Path]] = None,
    ncols: int = 3,
    top_k: Optional[int] = None,
) -> plt.Figure:
    """Horizontal bar chart of CatBoost feature importance per property."""

    names_with_fi = [n for n in results if results[n].feature_importance() is not None]
    if not names_with_fi:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(
            0.5,
            0.5,
            "No tree-based feature importance available for model_type='gp'.\n"
            "Run SHAP analysis instead.",
            ha="center",
            va="center",
            wrap=True,
        )
        ax.axis("off")
        _save(fig, save_path)
        return fig

    nrows, ncols = _grid(len(names_with_fi), ncols=ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.0 * ncols, 0.35 * len(feature_names) * nrows + 1.5),
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, name in zip(axes, names_with_fi):
        importances = results[name].feature_importance().sort_values(ascending=True)
        if top_k is not None:
            importances = importances.tail(top_k)
        ax.barh(importances.index, importances.values, color="#4C72B0")
        ax.set_title(name)
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.3)

    for ax in axes[len(names_with_fi):]:
        ax.axis("off")

    fig.suptitle("CatBoost feature importance", y=1.02, fontsize=14)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_top_candidates(
    ranked: pd.DataFrame,
    top_n: int = 20,
    save_path: Optional[Union[str, Path]] = None,
    score_col: str = "score",
) -> plt.Figure:
    """Bar chart of the composite score for the top-N candidates."""

    head = ranked.head(top_n).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(head))))
    ax.barh(range(len(head)), head[score_col].values, color="#55A868")
    ax.set_yticks(range(len(head)))
    ax.set_yticklabels([f"#{i + 1}" for i in range(len(head))])
    ax.invert_yaxis()
    ax.set_xlabel("Composite score")
    ax.set_title(f"Top {len(head)} candidate points")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_property_vs_property(
    predictions: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Scatter of two predicted properties across the candidate pool."""

    fig, ax = plt.subplots(figsize=(6, 5))
    if hue and hue in predictions.columns:
        sc = ax.scatter(
            predictions[x], predictions[y], c=predictions[hue], cmap="viridis", s=12
        )
        fig.colorbar(sc, ax=ax, label=hue)
    else:
        ax.scatter(predictions[x], predictions[y], s=12, alpha=0.6)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{y} vs {x}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, save_path)
    return fig

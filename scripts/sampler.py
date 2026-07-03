"""Latin hypercube sampling of the input parameter space.

Primary backend: scikit-optimize (``skopt.sampler.Lhs``) with ``maximin`` criterion,
matching the workflow in the legacy ``tal_v2.py`` script.

Fallback backend: ``scipy.stats.qmc.LatinHypercube`` — used automatically when
skopt is unavailable (e.g. on Python 3.14+).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _infer_bounds(
    input_df: pd.DataFrame,
    bounds: Optional[dict[str, tuple[float, float]]] = None,
) -> list[tuple[float, float]]:
    resolved: list[tuple[float, float]] = []
    for col in input_df.columns:
        if bounds and col in bounds:
            lo, hi = bounds[col]
        else:
            series = pd.to_numeric(input_df[col], errors="coerce").dropna()
            if series.empty:
                raise ValueError(f"Column {col!r} has no numeric values.")
            lo = float(series.min())
            hi = float(series.max())
            if hi <= lo:
                hi = lo + max(abs(lo), 1.0) * 1e-6
        resolved.append((float(lo), float(hi)))
    return resolved


def _sample_skopt(
    bounds: list[tuple[float, float]],
    n_points: int,
    random_state: int,
) -> np.ndarray:
    from skopt.sampler import Lhs
    from skopt.space import Real, Space

    space = Space([Real(lo, hi) for lo, hi in bounds])
    lhs = Lhs(lhs_type="centered", criterion="maximin", iterations=100)
    points = lhs.generate(space.dimensions, n_points, random_state=random_state)
    return np.asarray(points, dtype=float)


def _sample_scipy(
    bounds: list[tuple[float, float]],
    n_points: int,
    random_state: int,
) -> np.ndarray:
    from scipy.stats import qmc

    engine = qmc.LatinHypercube(d=len(bounds), seed=random_state)
    unit = engine.random(n=n_points)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return qmc.scale(unit, lo, hi)


def sample_latin_hypercube(
    input_df: pd.DataFrame,
    n_points: int = 500,
    bounds: Optional[dict[str, tuple[float, float]]] = None,
    random_state: int = 21,
    round_decimals: Optional[int] = None,
    backend: str = "auto",
) -> pd.DataFrame:
    """Generate an LHS design over the input parameter space.

    Args:
        input_df: Training-set inputs; used to infer per-column bounds when
            ``bounds`` is not provided.
        n_points: Number of candidate points to generate.
        bounds: Optional per-column ``(low, high)`` overrides.
        random_state: RNG seed.
        round_decimals: If set, round each column to this many decimals
            (useful to match a practical formulation grid).
        backend: ``"auto"`` (skopt if available), ``"skopt"``, or ``"scipy"``.

    Returns:
        DataFrame with the same columns as ``input_df``.
    """

    bounds_list = _infer_bounds(input_df, bounds)

    chosen = backend
    if chosen == "auto":
        try:
            import skopt  # noqa: F401

            chosen = "skopt"
        except ImportError:
            chosen = "scipy"

    if chosen == "skopt":
        points = _sample_skopt(bounds_list, n_points, random_state)
    elif chosen == "scipy":
        points = _sample_scipy(bounds_list, n_points, random_state)
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    df = pd.DataFrame(points, columns=list(input_df.columns))
    if round_decimals is not None:
        df = df.round(round_decimals)
    return df.drop_duplicates().reset_index(drop=True)

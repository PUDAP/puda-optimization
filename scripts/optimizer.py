"""Predict properties for candidate points and rank by user objectives."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from trainer import ModelResult


def predict_candidates(
    models: dict[str, ModelResult],
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    """Predict every property for every candidate row.

    Returns a DataFrame with one column per property.
    """

    X = candidates.values.astype(float)
    preds = {name: result.model.predict(X) for name, result in models.items()}
    return pd.DataFrame(preds, index=candidates.index)


def _validate_objectives(
    objectives: dict[str, str],
    available: list[str],
) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for key, direction in objectives.items():
        if key not in available:
            raise KeyError(
                f"Objective {key!r} is not a predicted property. "
                f"Available: {available}"
            )
        d = direction.lower().strip()
        if d not in {"max", "min", "maximize", "minimize"}:
            raise ValueError(
                f"Objective direction for {key!r} must be 'max' or 'min', "
                f"got {direction!r}."
            )
        normalized[key] = "max" if d.startswith("max") else "min"
    return normalized


def _normalize(col: pd.Series) -> pd.Series:
    lo = col.min()
    hi = col.max()
    if hi == lo:
        return pd.Series(np.zeros(len(col)), index=col.index)
    return (col - lo) / (hi - lo)


def rank_candidates(
    candidates: pd.DataFrame,
    predictions: pd.DataFrame,
    objectives: dict[str, str],
    weights: Optional[dict[str, float]] = None,
    diversity: Optional[str] = None,
    top_n: int = 50,
) -> pd.DataFrame:
    """Rank candidates by a weighted composite of normalized objective values.

    Args:
        candidates: Candidate parameter rows (inputs).
        predictions: Predicted property values (one column per property).
        objectives: ``{property_name: "max" | "min"}``.
        weights: Optional per-objective weights (default: equal). Need not sum to 1.
        diversity: ``None`` or ``"cosine_min"``. If set, reorder the top-N by
            cosine-dissimilarity to the best candidate to avoid near-duplicates.
        top_n: How many rows to consider for diversity reordering.

    Returns:
        Combined DataFrame (candidates + predictions + ``score``), sorted
        descending by ``score``.
    """

    if len(candidates) != len(predictions):
        raise ValueError(
            f"candidates and predictions row counts differ: "
            f"{len(candidates)} vs {len(predictions)}."
        )

    objectives = _validate_objectives(objectives, list(predictions.columns))
    w = weights or {name: 1.0 for name in objectives}

    normalized = pd.DataFrame(index=predictions.index)
    for name, direction in objectives.items():
        col = _normalize(predictions[name])
        if direction == "min":
            col = 1.0 - col
        normalized[name] = col * float(w.get(name, 1.0))

    score = normalized.sum(axis=1) / sum(float(w.get(n, 1.0)) for n in objectives)

    combined = pd.concat(
        [candidates.reset_index(drop=True), predictions.reset_index(drop=True)],
        axis=1,
    )
    combined["score"] = score.values
    combined = combined.sort_values("score", ascending=False).reset_index(drop=True)

    if diversity == "cosine_min":
        combined = _reorder_by_cosine_dissimilarity(
            combined, input_cols=list(candidates.columns), top_n=top_n
        )
    elif diversity is not None:
        raise ValueError(f"Unknown diversity strategy {diversity!r}")

    return combined


def _reorder_by_cosine_dissimilarity(
    df: pd.DataFrame,
    input_cols: list[str],
    top_n: int,
) -> pd.DataFrame:
    """Greedy farthest-point reordering of the top-N by cosine dissimilarity."""

    from sklearn.metrics.pairwise import cosine_similarity

    head = df.head(top_n).copy().reset_index(drop=True)
    tail = df.iloc[top_n:].copy()

    if len(head) <= 1:
        return df

    X = head[input_cols].values.astype(float)
    X = np.where(np.linalg.norm(X, axis=1, keepdims=True) == 0, 1e-12, X)

    selected = [0]
    remaining = list(range(1, len(head)))

    while remaining:
        sims = cosine_similarity(X[remaining], X[selected])
        max_sims = sims.max(axis=1)
        next_idx = remaining[int(np.argmin(max_sims))]
        selected.append(next_idx)
        remaining.remove(next_idx)

    head_reordered = head.iloc[selected].reset_index(drop=True)
    return pd.concat([head_reordered, tail], axis=0, ignore_index=True)

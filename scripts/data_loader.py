"""Load aligned input/output tabular data (CSV or XLSX) into a Dataset object."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    """Aligned input / output dataset for surrogate modelling."""

    input_df: pd.DataFrame
    output_df: pd.DataFrame

    @property
    def X(self) -> np.ndarray:
        return self.input_df.values.astype(float)

    @property
    def y(self) -> np.ndarray:
        return self.output_df.values.astype(float)

    @property
    def input_names(self) -> list[str]:
        return list(self.input_df.columns)

    @property
    def output_names(self) -> list[str]:
        return list(self.output_df.columns)

    def __repr__(self) -> str:
        return (
            f"Dataset(n={len(self.input_df)}, "
            f"inputs={len(self.input_names)}, "
            f"outputs={len(self.output_names)})"
        )


def _read_table(path: Union[str, Path], index_col: Optional[int] = None) -> pd.DataFrame:
    """Read CSV or XLSX into a DataFrame."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep, index_col=index_col)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, index_col=index_col)
    else:
        raise ValueError(
            f"Unsupported file extension {suffix!r}. Use CSV, TSV, or XLSX."
        )

    return _auto_drop_index(df)


def _auto_drop_index(df: pd.DataFrame) -> pd.DataFrame:
    """If the first column looks like a non-numeric row label, promote it to the index."""

    if df.shape[1] == 0:
        return df

    first_col = df.iloc[:, 0]
    if first_col.dtype == object and not pd.api.types.is_numeric_dtype(first_col):
        return df.set_index(df.columns[0])
    return df


def load_dataset(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    index_col: Optional[int] = None,
    drop_na: bool = True,
) -> Dataset:
    """Load aligned input/output tables.

    Args:
        input_path: CSV/XLSX of input features (one row per experiment).
        output_path: CSV/XLSX of measured properties (one row per experiment).
        index_col: Optional explicit index column; auto-detected if ``None``.
        drop_na: Drop rows where any input or output is NaN.
    """

    input_df = _read_table(input_path, index_col=index_col)
    output_df = _read_table(output_path, index_col=index_col)

    if len(input_df) != len(output_df):
        raise ValueError(
            f"Input and output row counts differ: "
            f"{len(input_df)} vs {len(output_df)}."
        )

    input_df = input_df.apply(pd.to_numeric, errors="coerce")
    output_df = output_df.apply(pd.to_numeric, errors="coerce")

    if drop_na:
        mask = input_df.notna().all(axis=1) & output_df.notna().all(axis=1)
        if (~mask).any():
            n_dropped = (~mask).sum()
            print(f"[puda-optimization] dropping {n_dropped} rows with NaN values")
        input_df = input_df.loc[mask].reset_index(drop=True)
        output_df = output_df.loc[mask].reset_index(drop=True)

    return Dataset(input_df=input_df, output_df=output_df)


def load_single_file(
    path: Union[str, Path],
    n_inputs: int,
    index_col: Optional[int] = None,
) -> Dataset:
    """Load a single file where the first ``n_inputs`` columns are inputs
    and the remaining columns are outputs."""

    df = _read_table(path, index_col=index_col)
    if n_inputs <= 0 or n_inputs >= df.shape[1]:
        raise ValueError(
            f"n_inputs={n_inputs} is out of range for a table with "
            f"{df.shape[1]} columns."
        )
    return Dataset(
        input_df=df.iloc[:, :n_inputs].reset_index(drop=True),
        output_df=df.iloc[:, n_inputs:].reset_index(drop=True),
    )

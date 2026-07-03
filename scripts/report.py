"""Markdown report generator for the PUDA optimization pipeline.

A report bundles together:
    - dataset summary
    - CV metrics (R² + MAE per property)
    - parity plot
    - feature importance plot
    - SHAP bar + beeswarm plots per property
    - top-N candidate conditions with predicted values
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from shap_analysis import ShapResult, shap_summary_frame
from trainer import ModelResult


@dataclass
class ReportSection:
    title: str
    body: str
    level: int = 2


@dataclass
class OptimizationReport:
    """Assemble a markdown report for an optimization run."""

    title: str
    output_dir: Path
    sections: list[ReportSection] = field(default_factory=list)

    def __post_init__(self):
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def add(self, title: str, body: str, level: int = 2) -> None:
        self.sections.append(ReportSection(title=title, body=body, level=level))

    def add_markdown(self, body: str) -> None:
        self.sections.append(ReportSection(title="", body=body, level=0))

    def add_image(self, title: str, image_path: Union[str, Path], caption: str = "") -> None:
        rel = _relative(Path(image_path), self.output_dir)
        body = f"![{title}]({rel})"
        if caption:
            body += f"\n\n*{caption}*"
        self.add(title, body)

    def add_table(self, title: str, df: pd.DataFrame, max_rows: Optional[int] = None) -> None:
        if max_rows is not None:
            df = df.head(max_rows)
        self.add(title, _df_to_markdown(df))

    def render(self) -> str:
        lines = [f"# {self.title}", ""]
        lines.append(
            f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}_"
        )
        lines.append("")
        for s in self.sections:
            if s.title:
                lines.append(f"{'#' * max(1, s.level)} {s.title}")
                lines.append("")
            lines.append(s.body)
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def save(self, filename: str = "report.md") -> Path:
        path = self.output_dir / filename
        path.write_text(self.render(), encoding="utf-8")
        return path


def _relative(target: Path, base: Path) -> str:
    try:
        return str(target.resolve().relative_to(base.resolve())).replace("\\", "/")
    except ValueError:
        return str(target).replace("\\", "/")


def _fmt_cell(v) -> str:
    if isinstance(v, float):
        if v != v:  # NaN
            return ""
        return f"{v:.4g}"
    return str(v)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored markdown table without tabulate."""

    try:
        return df.to_markdown(index=False, floatfmt=".4g")
    except ImportError:
        pass

    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt_cell(v) for v in row.values) + " |")
    return "\n".join(lines)


def generate_report(
    *,
    output_dir: Union[str, Path],
    title: str,
    dataset,
    models: dict[str, ModelResult],
    metrics: pd.DataFrame,
    objectives: dict[str, str],
    ranked: pd.DataFrame,
    top_n: int,
    parity_plot: Optional[Union[str, Path]] = None,
    importance_plot: Optional[Union[str, Path]] = None,
    top_plot: Optional[Union[str, Path]] = None,
    shap_results: Optional[dict[str, ShapResult]] = None,
    filename: str = "report.md",
) -> Path:
    """Produce a single Markdown file summarizing the full optimization run."""

    report = OptimizationReport(title=title, output_dir=Path(output_dir))

    report.add(
        "Overview",
        _overview_markdown(dataset, models, objectives, top_n),
    )

    report.add_table("Cross-validation metrics", metrics)

    if parity_plot is not None:
        report.add_image(
            "Predicted vs actual (cross-validated)",
            parity_plot,
            caption="One subplot per property. Dashed line is y = x.",
        )

    if importance_plot is not None:
        report.add_image("Feature importance", importance_plot)

    if shap_results:
        report.add("SHAP analysis", _shap_overview_markdown(shap_results))
        report.add_table(
            "Mean |SHAP| per feature",
            shap_summary_frame(shap_results).reset_index(names="feature"),
        )
        for name, shap_res in shap_results.items():
            report.add(f"SHAP — {name}", _shap_images_markdown(shap_res, Path(output_dir)))

    if top_plot is not None:
        report.add_image("Top candidates — composite score", top_plot)

    report.add_table(
        f"Top {top_n} candidate conditions with predicted values",
        ranked.head(top_n),
    )

    report.add(
        "Objectives",
        "\n".join(f"- **{k}** → {v}" for k, v in objectives.items()),
    )

    return report.save(filename=filename)


def _overview_markdown(dataset, models, objectives, top_n) -> str:
    sample_model = next(iter(models.values())) if models else None
    model_type = sample_model.model_type if sample_model is not None else "?"
    lines = [
        f"- **Rows:** {len(dataset.input_df)}",
        f"- **Inputs ({len(dataset.input_names)}):** {', '.join(dataset.input_names)}",
        f"- **Outputs ({len(dataset.output_names)}):** {', '.join(dataset.output_names)}",
        f"- **Model type:** `{model_type}`",
        f"- **Objectives:** " + ", ".join(f"`{k}`→{v}" for k, v in objectives.items()),
        f"- **Top N reported:** {top_n}",
    ]
    return "\n".join(lines)


def _shap_overview_markdown(shap_results: dict[str, ShapResult]) -> str:
    return (
        "SHAP values were computed on the training set using a permutation "
        "explainer (`shap.Explainer(model.predict, X)`). "
        f"{len(shap_results)} property models were analysed. "
        "The bar plots show mean absolute SHAP per feature; "
        "the beeswarm plots show per-sample SHAP coloured by feature value."
    )


def _shap_images_markdown(shap_res: ShapResult, base: Path) -> str:
    lines = []
    if shap_res.bar_path is not None:
        lines.append(f"![bar]({_relative(shap_res.bar_path, base)})")
    if shap_res.beeswarm_path is not None:
        lines.append(f"![beeswarm]({_relative(shap_res.beeswarm_path, base)})")
    if not lines:
        return "_(no SHAP plots were saved)_"
    return "\n\n".join(lines)

"""End-to-end PUDA optimization pipeline.

Loads input/output tables, trains one regressor per property (CatBoost, GP, or
an ensemble) with K-fold CV, samples candidate points via Latin hypercube,
ranks them by user-specified maximize/minimize objectives, runs SHAP analysis,
and writes a full markdown report.

Run as a module (``python pipeline.py --help``) or import ``run_pipeline``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional, Union

import matplotlib
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import Dataset, load_dataset, load_single_file
from optimizer import predict_candidates, rank_candidates
from plots import plot_all_parity, plot_feature_importance, plot_top_candidates
from sampler import sample_latin_hypercube
from trainer import cv_metrics_frame, train_models


def run_pipeline(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    objectives: Optional[dict[str, str]] = None,
    n_candidates: int = 500,
    top_n: int = 20,
    output_dir: Optional[Union[str, Path]] = None,
    n_splits: int = 5,
    random_state: int = 21,
    model_type: str = "ensemble",
    bounds: Optional[dict[str, tuple[float, float]]] = None,
    round_decimals: Optional[int] = None,
    catboost_params: Optional[dict[str, Any]] = None,
    gp_params: Optional[dict[str, Any]] = None,
    diversity: Optional[str] = None,
    n_inputs: Optional[int] = None,
    save_plots: bool = True,
    run_shap: bool = True,
    shap_max_display: int = 20,
    build_report: bool = True,
    report_title: str = "PUDA Optimization Report",
) -> dict[str, Any]:
    """Run the full optimization pipeline.

    Args:
        input_path: Path to input CSV/XLSX (features).
        output_path: Path to output CSV/XLSX (properties). If ``None``, the
            single ``input_path`` is split at column ``n_inputs``.
        objectives: ``{property_name: "max" | "min"}``. If ``None``, every
            property is maximized.
        n_candidates: Number of LHS candidate points.
        top_n: How many of the best candidates to highlight / plot / report.
        output_dir: Directory to write artifacts. If ``None``, nothing is saved
            and ``run_shap`` / ``build_report`` are forced to ``False``.
        n_splits: KFold splits for CV.
        random_state: Seed.
        model_type: ``"catboost"``, ``"gp"``, or ``"ensemble"`` (default).
        bounds: Per-column LHS bound overrides.
        round_decimals: Optional rounding for LHS points.
        catboost_params / gp_params: Per-model overrides.
        diversity: ``None`` or ``"cosine_min"``; see ``rank_candidates``.
        n_inputs: Required when ``output_path`` is ``None``.
        save_plots: Write parity / importance / top plots.
        run_shap: Compute SHAP values + plots (requires ``shap`` installed).
        shap_max_display: Features per SHAP plot.
        build_report: Render a ``report.md`` combining all artifacts.
        report_title: Markdown report title.

    Returns:
        ``{"dataset", "models", "metrics", "candidates", "predictions",
           "ranked", "shap", "report_path", "output_dir"}``.
    """

    if output_path is None:
        if n_inputs is None:
            raise ValueError(
                "Provide either output_path, or n_inputs to split a single file."
            )
        ds: Dataset = load_single_file(input_path, n_inputs=n_inputs)
    else:
        ds = load_dataset(input_path, output_path)

    print(f"[puda-optimization] {ds}  (model_type={model_type})")

    if objectives is None:
        objectives = {name: "max" for name in ds.output_names}

    models = train_models(
        ds.X,
        ds.y,
        output_names=ds.output_names,
        feature_names=ds.input_names,
        n_splits=n_splits,
        random_state=random_state,
        model_type=model_type,
        catboost_params=catboost_params,
        gp_params=gp_params,
    )
    metrics = cv_metrics_frame(models)
    print("[puda-optimization] CV metrics:")
    print(metrics.to_string(index=False))

    candidates = sample_latin_hypercube(
        ds.input_df,
        n_points=n_candidates,
        bounds=bounds,
        random_state=random_state,
        round_decimals=round_decimals,
    )
    print(f"[puda-optimization] sampled {len(candidates)} LHS candidates")

    predictions = predict_candidates(models, candidates)
    ranked = rank_candidates(
        candidates,
        predictions,
        objectives=objectives,
        diversity=diversity,
        top_n=top_n,
    )

    out_dir: Optional[Path] = Path(output_dir) if output_dir is not None else None
    shap_results = None
    report_path: Optional[Path] = None
    parity_path = importance_path = top_path = None

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(out_dir / "cv_metrics.csv", index=False)
        ranked.to_csv(out_dir / "ranked_candidates.csv", index=False)
        ranked.head(top_n).to_csv(out_dir / "top_candidates.csv", index=False)

        if save_plots:
            matplotlib.use("Agg", force=True)
            parity_path = out_dir / "parity_plots.png"
            plot_all_parity(models, save_path=parity_path)
            importance_path = out_dir / "feature_importance.png"
            plot_feature_importance(models, ds.input_names, save_path=importance_path)
            top_path = out_dir / "top_candidates.png"
            plot_top_candidates(ranked, top_n=top_n, save_path=top_path)

        if run_shap:
            try:
                from shap_analysis import explain_all

                matplotlib.use("Agg", force=True)
                shap_dir = out_dir / "shap"
                shap_results = explain_all(
                    models,
                    ds.input_df,
                    max_display=shap_max_display,
                    save_dir=shap_dir,
                )
            except ImportError as e:
                print(f"[puda-optimization] skipping SHAP ({e})")

        if build_report:
            from report import generate_report

            report_path = generate_report(
                output_dir=out_dir,
                title=report_title,
                dataset=ds,
                models=models,
                metrics=metrics,
                objectives=objectives,
                ranked=ranked,
                top_n=top_n,
                parity_plot=parity_path,
                importance_plot=importance_path,
                top_plot=top_path,
                shap_results=shap_results,
            )
            print(f"[puda-optimization] report: {report_path}")

        print(f"[puda-optimization] artifacts written to {out_dir}")

    return {
        "dataset": ds,
        "models": models,
        "metrics": metrics,
        "candidates": candidates,
        "predictions": predictions,
        "ranked": ranked,
        "shap": shap_results,
        "report_path": report_path,
        "output_dir": out_dir,
    }


def _parse_objective(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            f"Expected 'name=max' or 'name=min', got {value!r}"
        )
    name, direction = value.rsplit("=", 1)
    return name.strip(), direction.strip()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "PUDA optimization pipeline: train surrogate models (CatBoost / GP / "
            "ensemble), LHS-sample the parameter space, rank candidate next "
            "experiments, run SHAP analysis, and build a markdown report."
        )
    )
    p.add_argument("--input", required=True, help="Input CSV/XLSX (features).")
    p.add_argument("--output", help="Output CSV/XLSX (properties).")
    p.add_argument(
        "--n-inputs",
        type=int,
        help="If --output is omitted, split --input at this column index.",
    )
    p.add_argument(
        "--objective",
        dest="objectives",
        action="append",
        default=[],
        type=_parse_objective,
        help="Repeatable. Format: 'Property name=max' or '=min'.",
    )
    p.add_argument("--n-candidates", type=int, default=500)
    p.add_argument("--top-n", type=int, default=20)
    p.add_argument("--out", default="optimization_run", help="Output directory.")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--random-state", type=int, default=21)
    p.add_argument(
        "--model-type",
        choices=["catboost", "gp", "ensemble"],
        default="ensemble",
    )
    p.add_argument("--round-decimals", type=int, default=None)
    p.add_argument(
        "--diversity",
        choices=["none", "cosine_min"],
        default="none",
        help="Diversity reordering for the top-N candidates.",
    )
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-shap", action="store_true")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--shap-max-display", type=int, default=20)
    p.add_argument("--report-title", default="PUDA Optimization Report")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    objectives = dict(args.objectives) if args.objectives else None
    run_pipeline(
        input_path=args.input,
        output_path=args.output,
        objectives=objectives,
        n_candidates=args.n_candidates,
        top_n=args.top_n,
        output_dir=args.out,
        n_splits=args.n_splits,
        random_state=args.random_state,
        model_type=args.model_type,
        round_decimals=args.round_decimals,
        diversity=None if args.diversity == "none" else args.diversity,
        n_inputs=args.n_inputs,
        save_plots=not args.no_plots,
        run_shap=not args.no_shap,
        shap_max_display=args.shap_max_display,
        build_report=not args.no_report,
        report_title=args.report_title,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

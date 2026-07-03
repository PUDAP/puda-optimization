---
name: puda-optimization
description: Train regression models (CatBoost, Gaussian process, or an ensemble) on experimental input/output data (CSV or XLSX), run SHAP analysis, and propose the next best experimental conditions via Latin hypercube sampling over the parameter space — packaged as a single markdown report. Use when the user wants surrogate modelling, Bayesian-flavored design of experiments, feature attribution, or "what formulation should I try next?" workflows. Triggers: optimization, next experiment, formulation, LHS, latin hypercube, catboost, gaussian process, skopt, shap, maximize, minimize, parity plot, surrogate model, expected maximization, markdown report.
---

# PUDA Optimization

## Goal

Given a tabular dataset of past experiments — inputs (formulation / process parameters) and outputs (measured properties) — train surrogate regression models, validate them with cross-validation, run SHAP attribution, sample new candidate points via **Latin hypercube sampling (LHS)**, rank them by the user's objectives (maximize / minimize each property), and wrap everything in a single **Markdown report**.

Modern, reusable replacement for ad-hoc scripts like `tal_v2.py`.

## When to Use

Load this skill when the user wants to:

- Train regression models on experimental input/output tables (CSV / XLSX)
- Get **predicted vs actual** parity plots with R² / MAE via K-fold CV
- Compare **CatBoost**, **Gaussian process**, or an **ensemble** of both
- Run **SHAP analysis** (bar + beeswarm plots) to understand feature influence
- Run **expected maximization** / DOE: sample the parameter space and rank candidates
- Generate a "next experiments to run" CSV and a Markdown report from historical data

## Inputs

Two tabular files (CSV or XLSX), aligned row-wise:

- **Input file** — columns are input features (e.g. `Chemicals 1…N`)
- **Output file** — columns are measured properties (e.g. `Property 1…M`)

Row `i` of input corresponds to row `i` of output. An optional index column is tolerated (auto-detected).

## Workflow

### 1. Ensure Python environment

```bash
pip install pandas numpy scikit-learn catboost shap matplotlib scikit-optimize openpyxl
```

- `catboost` is required for CatBoost / ensemble models.
- `shap` is required for SHAP analysis (skip with `--no-shap` or `run_shap=False`).
- `scikit-optimize` (skopt) is the preferred LHS backend; `scipy.stats.qmc` is used as a fallback automatically.
- `openpyxl` is only needed for `.xlsx` files.

### 2. Quick start (Python)

```python
import sys
sys.path.append(r"C:\Users\Admin\Desktop\PUDA\.claude\skills\puda-optimization\scripts")

from pipeline import run_pipeline

results = run_pipeline(
    input_path=r"C:\path\to\demo_input_2.csv",
    output_path=r"C:\path\to\demo_output_2.csv",
    objectives={
        "Property 1": "min",
        "Property 2": "max",
        "Property 3": "max",
        "Property 4": "max",
        "Property 5": "max",
    },
    n_candidates=500,
    top_n=20,
    output_dir="optimization_run",
    model_type="ensemble",   # "catboost" | "gp" | "ensemble"
    run_shap=True,
    build_report=True,
)

print(results["report_path"])
print(results["ranked"].head())
```

Artifacts written to `output_dir/`:

- `report.md` — **full Markdown report** (overview, CV metrics, parity plot, SHAP, top candidates, objectives)
- `parity_plots.png` — predicted-vs-actual for every property (with R² + MAE)
- `feature_importance.png` — CatBoost feature importance per property
- `shap/shap_bar_<property>.png` and `shap/shap_beeswarm_<property>.png` — SHAP plots per property
- `ranked_candidates.csv` — all LHS candidates with predicted properties + composite score, sorted best-first
- `top_candidates.csv` — top-N rows to run next
- `top_candidates.png` — bar plot of composite score for the top-N
- `cv_metrics.csv` — per-property R² and MAE

### 3. Quick start (CLI)

```powershell
python .\.claude\skills\puda-optimization\scripts\pipeline.py `
  --input  demo_input_2.csv `
  --output demo_output_2.csv `
  --objective "Property 1=min" `
  --objective "Property 2=max" `
  --objective "Property 3=max" `
  --objective "Property 4=max" `
  --objective "Property 5=max" `
  --model-type ensemble `
  --n-candidates 500 `
  --top-n 20 `
  --out optimization_run
```

Flags:

- `--model-type {catboost,gp,ensemble}` — pick the surrogate model (default: `ensemble`)
- `--no-shap` — skip SHAP analysis
- `--no-report` — skip the Markdown report
- `--diversity cosine_min` — reorder the top-N for batch-diverse next experiments
- `--n-inputs <k>` — use a single file where the first `k` columns are inputs

### 4. Piece-by-piece usage

```python
from data_loader import load_dataset
from trainer import train_models
from sampler import sample_latin_hypercube
from optimizer import predict_candidates, rank_candidates
from shap_analysis import explain_all
from report import generate_report
from plots import plot_all_parity, plot_feature_importance, plot_top_candidates

ds = load_dataset("demo_input_2.csv", "demo_output_2.csv")

models = train_models(
    ds.X, ds.y, ds.output_names,
    feature_names=ds.input_names,
    n_splits=5, random_state=21,
    model_type="ensemble",
)

candidates = sample_latin_hypercube(ds.input_df, n_points=500, random_state=21)
preds = predict_candidates(models, candidates)

ranked = rank_candidates(
    candidates, preds,
    objectives={"Property 1": "min", "Property 2": "max"},
)

plot_all_parity(models, save_path="out/parity.png")
plot_feature_importance(models, ds.input_names, save_path="out/importance.png")
plot_top_candidates(ranked, top_n=20, save_path="out/top.png")

shap_results = explain_all(models, ds.input_df, save_dir="out/shap")

generate_report(
    output_dir="out",
    title="TAL optimization",
    dataset=ds, models=models, metrics=...,
    objectives={"Property 1": "min", "Property 2": "max"},
    ranked=ranked, top_n=20,
    parity_plot="out/parity.png",
    importance_plot="out/importance.png",
    top_plot="out/top.png",
    shap_results=shap_results,
)
```

## Design Notes

- **One model per property.** Every output column gets its own regressor.
- **Model choice.**
  - `catboost` — fast, robust, gives native feature importance.
  - `gp` — Gaussian process with a fixed Matern kernel (scaled inputs), mirrors the tal_v2.py style and provides smooth interpolation with low-bias uncertainty.
  - `ensemble` *(default)* — arithmetic mean of CatBoost and GP predictions; generally most robust on small datasets.
- **Cross-validation.** `KFold(n_splits, shuffle=True, random_state)` produces out-of-fold predictions used for parity plots and reported metrics.
- **Parameter space.** Default LHS bounds are each input column's min/max in the training data. Override with `bounds={"col": (lo, hi)}`.
- **Ranking.** Each predicted property is min-max normalized across candidates; `min` properties are inverted; a composite `score = mean(normalized)` is produced. Candidates are sorted by `score` descending.
- **Diversity (optional).** `rank_candidates(..., diversity="cosine_min")` greedy-reorders the top pool by cosine-dissimilarity to the best point.
- **SHAP.** Uses `shap.Explainer(model.predict, background=training_inputs)` which works for any of the three model types. Saves bar + beeswarm plots per property.
- **Report.** `report.md` stitches together the dataset overview, CV metrics table, parity plot, feature importance, per-property SHAP bar/beeswarm, top-N ranked conditions with predictions, and the list of objectives.
- **No leakage.** Final models used for candidate prediction are refit on all rows after CV metrics are collected.

## Defaults

**CatBoost:**

```python
CatBoostRegressor(
    iterations=300, learning_rate=0.08, depth=4,
    loss_function="RMSE", bagging_temperature=0.3,
    od_type="Iter", od_wait=50, verbose=False,
)
```

**Gaussian process (Matern):**

```python
ConstantKernel(0.5, "fixed") * Matern(length_scale=2.0, nu=1.5, "fixed")
GaussianProcessRegressor(alpha=0.002, n_restarts_optimizer=10, normalize_y=True)
```

Override by passing `catboost_params={...}` or `gp_params={...}` to `train_models` / `run_pipeline`.

## Files

```
puda-optimization/
├── SKILL.md
└── scripts/
    ├── data_loader.py     # load CSV/XLSX → Dataset
    ├── trainer.py         # CatBoost / GP / EnsembleModel + KFold CV
    ├── sampler.py         # skopt LHS (scipy fallback)
    ├── optimizer.py       # predict + rank candidates
    ├── shap_analysis.py   # SHAP bar + beeswarm per property
    ├── plots.py           # parity, feature importance, top-N
    ├── report.py          # OptimizationReport + generate_report()
    └── pipeline.py        # end-to-end orchestrator + CLI
```

## Troubleshooting

- **`No module named shap`** — install with `pip install shap`, or pass `--no-shap`.
- **`No module named skopt`** — the sampler falls back to scipy automatically; install with `pip install scikit-optimize` if preferred.
- **`openpyxl` missing** when loading `.xlsx` → `pip install openpyxl`.
- **Feature importance panel is empty** with `model_type="gp"` — GP has no native feature importance; use the SHAP outputs instead.
- **Report has no tables** — `tabulate` is optional; the report falls back to a plain-GFM markdown renderer if it's not installed.

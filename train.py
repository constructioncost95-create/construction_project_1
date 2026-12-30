"""MLOps training, validation, MLflow tracking, and quality-gate script for StockOptim."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

ROOT_DIR = Path(__file__).resolve().parent
MEDIA_DIR = ROOT_DIR / "media"
HF_SPACE_DIR = ROOT_DIR / "hf_space"

FEATURE_COLUMNS: List[str] = [
    "Month",
    "Year",
    "Market_Growth_Percentage",
    "Cement_Variability",
    "Aggregates_Variability",
    "Number_of_Clients",
    "Total_Projects",
    "Average_Project_Size",
    "Delivery_Time",
    "Average_Price",
    "Early_Delivery_Percentage",
    "Delayed_Delivery_Percentage",
    "Weather_Condition",
    "Fuel_Price",
    "Supplier_Delay_Days",
    "Labor_Availability",
    "Inventory_Level",
    "Concrete_Production",
]

TARGET_COLUMN = "Material_Demand"

MONITORED_DRIFT_FEATURES: List[str] = [
    "Concrete_Production",
    "Average_Project_Size",
    "Inventory_Level",
    "Total_Projects",
    "Number_of_Clients",
    "Market_Growth_Percentage",
    "Supplier_Delay_Days",
    "Fuel_Price",
    "Labor_Availability",
    "Weather_Condition",
]


def resolve_dataset_path(explicit_path: str | None = None) -> Path:
    """Locate training dataset, preferring full processed dataset then tracked 200-row sample."""
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path

    candidates = [
        MEDIA_DIR / "processed_dataset.csv",
        MEDIA_DIR / "advanced_construction_stock_dataset.csv",
        HF_SPACE_DIR / "background_200.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No dataset found in media/processed_dataset.csv or hf_space/background_200.csv."
    )


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for dataset lineage tracking."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate required schema, nulls, types, and domain constraints."""
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    if len(df) < 50:
        raise ValueError(f"Dataset too small ({len(df)} rows); expected at least 50 rows.")

    null_counts = df[required_cols].isna().sum()
    cols_with_nulls = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    if cols_with_nulls:
        raise ValueError(f"Dataset contains null values: {cols_with_nulls}")

    range_checks: List[Tuple[str, bool, str]] = [
        ("Month", bool(((df["Month"] >= 1) & (df["Month"] <= 12)).all()), "Month must be 1..12"),
        ("Year", bool(((df["Year"] >= 2000) & (df["Year"] <= 2100)).all()), "Year must be 2000..2100"),
        (
            "Weather_Condition",
            bool(df["Weather_Condition"].isin([0, 1, 2]).all()),
            "Weather_Condition must be encoded as 0, 1, or 2",
        ),
        (
            "Inventory_Level",
            bool((df["Inventory_Level"] >= 0).all()),
            "Inventory_Level must be non-negative",
        ),
        (
            "Concrete_Production",
            bool((df["Concrete_Production"] >= 0).all()),
            "Concrete_Production must be non-negative",
        ),
        (
            "Supplier_Delay_Days",
            bool((df["Supplier_Delay_Days"] >= 0).all()),
            "Supplier_Delay_Days must be non-negative",
        ),
        (
            "Labor_Availability",
            bool(((df["Labor_Availability"] >= 0) & (df["Labor_Availability"] <= 100)).all()),
            "Labor_Availability must be 0..100",
        ),
        (
            TARGET_COLUMN,
            bool((df[TARGET_COLUMN] >= 0).all()),
            f"{TARGET_COLUMN} must be non-negative",
        ),
    ]

    failures = [msg for _, ok, msg in range_checks if not ok]
    if failures:
        raise ValueError("Domain validation failed: " + "; ".join(failures))


def compute_feature_baselines(df: pd.DataFrame, bins: int = 10) -> Dict[str, Any]:
    """Compute summary statistics and reference histograms for pure-Python PSI drift detection."""
    stats: Dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        series = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
        values = series.to_numpy()
        col_min = float(np.min(values))
        col_max = float(np.max(values))
        if col_max <= col_min:
            edges = [col_min - 0.5, col_min + 0.5]
            proportions = [1.0]
        else:
            counts, bin_edges = np.histogram(values, bins=bins)
            total = float(counts.sum()) or 1.0
            edges = [round(float(e), 6) for e in bin_edges]
            proportions = [round(float(c / total), 6) for c in counts]

        stats[col] = {
            "mean": round(float(np.mean(values)), 6),
            "std": round(float(np.std(values, ddof=0)), 6),
            "min": round(col_min, 6),
            "p25": round(float(np.percentile(values, 25)), 6),
            "median": round(float(np.percentile(values, 50)), 6),
            "p75": round(float(np.percentile(values, 75)), 6),
            "max": round(col_max, 6),
            "histogram": {
                "edges": edges,
                "proportions": proportions,
            },
        }
    return stats


def _build_candidate_models() -> Dict[str, Any]:
    models: Dict[str, Any] = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=14, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=100, max_depth=14, random_state=42, n_jobs=-1
        ),
    }
    if LGBMRegressor is not None:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=200, learning_rate=0.08, random_state=42, verbose=-1
        )
    return models


def train_and_evaluate(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[Any, str, Dict[str, Any], List[Dict[str, Any]]]:
    """Train baseline and proposed models, returning the best estimator and metrics."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    candidates = _build_candidate_models()
    results: List[Dict[str, Any]] = []
    fitted: Dict[str, Any] = {}

    for name, est in candidates.items():
        est.fit(X_train, y_train)
        preds = est.predict(X_test)
        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(math.sqrt(mean_squared_error(y_test, preds)))
        fitted[name] = est
        results.append(
            {
                "Model": name,
                "R2_Score": round(r2, 6),
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
            }
        )

    results.sort(key=lambda item: item["R2_Score"], reverse=True)
    best_row = results[0]
    best_name = best_row["Model"]
    best_model = fitted[best_name]
    # Re-fit winning estimator on full validated dataset for production artifact
    best_model.fit(X, y)

    metrics = {
        "best_model": best_name,
        "r2_score": best_row["R2_Score"],
        "mae": best_row["MAE"],
        "rmse": best_row["RMSE"],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    return best_model, best_name, metrics, results


def log_to_mlflow(
    *,
    tracking_uri: str,
    experiment_name: str,
    version: str,
    dataset_path: Path,
    dataset_sha256: str,
    best_model: Any,
    best_name: str,
    metrics: Dict[str, Any],
    metadata_path: Path,
) -> str | None:
    """Log run, metrics, metadata, and model artifact to MLflow SQLite backend."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    trusted_types = [
        f"{best_model.__class__.__module__}.{best_model.__class__.__name__}",
        "numpy.dtype",
    ]

    with mlflow.start_run(run_name=f"stockoptim-{version}") as run:
        mlflow.set_tags(
            {
                "model_version": version,
                "best_model": best_name,
                "dataset_file": dataset_path.name,
                "dataset_sha256": dataset_sha256,
            }
        )
        mlflow.log_params(
            {
                "model_name": best_name,
                "feature_count": len(FEATURE_COLUMNS),
                "train_rows": metrics["train_rows"],
                "test_rows": metrics["test_rows"],
            }
        )
        mlflow.log_metrics(
            {
                "r2_score": metrics["r2_score"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
            }
        )
        mlflow.log_artifact(str(metadata_path), artifact_path="metadata")

        log_kwargs: Dict[str, Any] = {"sk_model": best_model}
        sig = inspect.signature(mlflow.sklearn.log_model)
        if "name" in sig.parameters:
            log_kwargs["name"] = "model"
        else:
            log_kwargs["artifact_path"] = "model"
        if "skops_trusted_types" in sig.parameters:
            log_kwargs["skops_trusted_types"] = trusted_types
        if "registered_model_name" in sig.parameters:
            log_kwargs["registered_model_name"] = "StockOptimDemandModel"

        mlflow.sklearn.log_model(**log_kwargs)
        return run.info.run_id


def write_metadata_files(metadata: Dict[str, Any]) -> Tuple[Path, Path]:
    """Write metadata.json to both media/ and hf_space/ for Django & HF consumption."""
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    HF_SPACE_DIR.mkdir(parents=True, exist_ok=True)

    media_meta = MEDIA_DIR / "metadata.json"
    hf_meta = HF_SPACE_DIR / "metadata.json"
    serialized = json.dumps(metadata, indent=2) + "\n"
    media_meta.write_text(serialized, encoding="utf-8")
    hf_meta.write_text(serialized, encoding="utf-8")
    return media_meta, hf_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, validate, and gate StockOptim ML model.")
    parser.add_argument("--data", default=None, help="Path to CSV dataset")
    parser.add_argument("--version", default="v1.0.0", help="Semantic model version tag")
    parser.add_argument("--min-r2", type=float, default=0.90, help="Minimum validation R2 quality gate")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test fraction")
    parser.add_argument(
        "--tracking-uri",
        default="sqlite:///mlflow.db",
        help="MLflow tracking URI (SQLite recommended for MLflow 3)",
    )
    parser.add_argument("--experiment", default="StockOptim-MLOps", help="MLflow experiment name")
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Skip MLflow logging when running in minimal local environments",
    )
    args = parser.parse_args()

    dataset_path = resolve_dataset_path(args.data)
    dataset_sha256 = compute_sha256(dataset_path)
    df = pd.read_csv(dataset_path)
    validate_dataset(df)

    best_model, best_name, metrics, benchmark_rows = train_and_evaluate(df, test_size=args.test_size)
    print(
        f"[TRAIN] Dataset={dataset_path.name} ({len(df)} rows) | "
        f"Best={best_name} | R2={metrics['r2_score']:.6f} | "
        f"MAE={metrics['mae']:.2f} | RMSE={metrics['rmse']:.2f}"
    )

    if metrics["r2_score"] < args.min_r2:
        raise SystemExit(
            f"QUALITY GATE FAILED: R2={metrics['r2_score']:.6f} is below --min-r2={args.min_r2:.4f}"
        )

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MEDIA_DIR / "best_material_stock_model.pkl"
    joblib.dump(best_model, model_path)

    feature_baselines = compute_feature_baselines(df)
    target_mean = round(float(df[TARGET_COLUMN].mean()), 4)
    target_std = round(float(df[TARGET_COLUMN].std(ddof=0)), 4)

    metadata: Dict[str, Any] = {
        "project": "StockOptim",
        "model_version": args.version,
        "best_model": best_name,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {
            "source_file": dataset_path.name,
            "rows": int(len(df)),
            "feature_count": len(FEATURE_COLUMNS),
            "sha256": dataset_sha256,
            "target_column": TARGET_COLUMN,
            "target_mean": target_mean,
            "target_std": target_std,
        },
        "quality_gate": {
            "metric": "r2_score",
            "threshold": args.min_r2,
            "passed": True,
        },
        "metrics": metrics,
        "benchmarks": benchmark_rows,
        "monitored_features": MONITORED_DRIFT_FEATURES,
        "feature_columns": FEATURE_COLUMNS,
        "feature_baselines": feature_baselines,
        "mlflow_run_id": None,
    }

    media_meta, _ = write_metadata_files(metadata)

    if not args.skip_mlflow:
        run_id = log_to_mlflow(
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment,
            version=args.version,
            dataset_path=dataset_path,
            dataset_sha256=dataset_sha256,
            best_model=best_model,
            best_name=best_name,
            metrics=metrics,
            metadata_path=media_meta,
        )
        metadata["mlflow_run_id"] = run_id
        write_metadata_files(metadata)
        print(f"[MLFLOW] Logged run_id={run_id} to {args.tracking_uri}")
    else:
        print("[MLFLOW] Skipped (--skip-mlflow)")

    print(f"[OK] Saved model to {model_path} and metadata to media/metadata.json & hf_space/metadata.json")


if __name__ == "__main__":
    main()

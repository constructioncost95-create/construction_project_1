import base64
import io
import json
import os
import tempfile
import time
from typing import Any, Dict, List, Optional

os.environ.setdefault("GRADIO_SSR_MODE", "False")

import gradio as gr
try:
    import spaces
except ImportError:
    spaces = None
import joblib
import lime.lime_tabular
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from lightgbm import LGBMRegressor
from pydantic import BaseModel, Field
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

try:
    from catboost import CatBoostRegressor
except Exception:
    CatBoostRegressor = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURE_COLUMNS = [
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

WEATHER_MAP = {
    "Cloudy": 0,
    "Rainy": 1,
    "Sunny": 2,
    "0": 0,
    "1": 1,
    "2": 2,
}

WEATHER_LABELS = {0: "Cloudy", 1: "Rainy", 2: "Sunny"}


def _resolve_path(filename: str) -> Optional[str]:
    """Locate artifact in hf_space/ or fallback ../media/ for local testing."""
    candidates = [
        os.path.join(BASE_DIR, filename),
        os.path.join(os.path.dirname(BASE_DIR), "media", filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _fig_to_data_uri(fig: plt.Figure) -> str:
    """Serialize a Matplotlib figure to a base64 PNG data URI."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _style_dark_ax(ax: plt.Axes, fig: plt.Figure) -> None:
    fig.patch.set_facecolor("#0a0f1d")
    ax.set_facecolor("#12182b")
    ax.tick_params(colors="#e5e7eb", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#f8fafc")


def load_dataset() -> pd.DataFrame:
    """Load full processed dataset or fallback to 200-row background dataset."""
    path = _resolve_path("processed_dataset.csv") or _resolve_path("background_200.csv")
    if path:
        return pd.read_csv(path)
    raise FileNotFoundError("No dataset found (processed_dataset.csv or background_200.csv).")


def load_background() -> pd.DataFrame:
    bg_path = _resolve_path("background_200.csv")
    if bg_path:
        return pd.read_csv(bg_path)
    df = load_dataset()
    return df.sample(n=min(200, len(df)), random_state=42)


def load_or_train_model(df_full: pd.DataFrame):
    """Load pre-trained LightGBM model or train a fresh fallback if incompatible."""
    model_path = _resolve_path("best_material_stock_model.pkl")
    if model_path:
        try:
            loaded = joblib.load(model_path)
            _ = loaded.predict(df_full[FEATURE_COLUMNS].iloc[:1])
            return loaded, "LightGBM Regressor (Pre-trained)"
        except Exception as exc:
            print(f"[WARN] Could not load {model_path}: {exc}. Training fallback LGBMRegressor...")

    X = df_full[FEATURE_COLUMNS]
    y = df_full[TARGET_COLUMN]
    fallback = LGBMRegressor(n_estimators=200, learning_rate=0.08, random_state=42, verbose=-1)
    fallback.fit(X, y)
    return fallback, "LightGBM Regressor (Live Fitted)"


def load_metadata() -> Dict[str, Any]:
    meta_path = _resolve_path("metadata.json")
    if meta_path:
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception as exc:
            print(f"[WARN] Could not read {meta_path}: {exc}")
    return {}


metadata_info = load_metadata()
model_version = str(metadata_info.get("model_version", "v1.0.0"))
df_dataset = load_dataset()
df_background = load_background()
X_background = df_background[FEATURE_COLUMNS].copy()
model, model_label = load_or_train_model(df_dataset)

# Initialize SHAP & LIME explainers once at startup
try:
    shap_explainer = shap.TreeExplainer(model)
    shap_mode = "TreeExplainer"
except Exception:
    shap_explainer = shap.Explainer(model.predict, X_background.iloc[:50])
    shap_mode = "Kernel/Permutation"

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_background.values,
    feature_names=FEATURE_COLUMNS,
    mode="regression",
    random_state=42,
)

# Cache global analytics charts so GET /analytics responds rapidly
_ANALYTICS_CACHE: Optional[Dict[str, Any]] = None


class PredictRequest(BaseModel):
    month: int = Field(5, ge=1, le=12)
    year: int = Field(2026, ge=2000, le=2100)
    market_growth: float = Field(4.5)
    clients: int = Field(45, ge=1)
    projects: int = Field(24, ge=1)
    project_size: float = Field(2750.0, gt=0)
    production: float = Field(5300.0, ge=0)
    inventory: float = Field(2750.0, ge=0)
    cement_variability: float = Field(40.0, ge=0)
    aggregates_variability: float = Field(30.0, ge=0)
    delivery_time: float = Field(5.0, ge=0)
    average_price: float = Field(6500.0, ge=0)
    early_delivery: float = Field(75.0, ge=0, le=100)
    delayed_delivery: float = Field(15.0, ge=0, le=100)
    weather_condition: str | int = Field("Sunny")
    fuel_price: float = Field(100.0, ge=0)
    supplier_delay: int = Field(2, ge=0)
    labor_availability: float = Field(85.0, ge=0, le=100)


class TrainRequest(BaseModel):
    sample_size: int = Field(3000, ge=500, le=15000)
    test_size: float = Field(0.2, ge=0.1, le=0.4)


class DriftReportRequest(BaseModel):
    rows: List[Dict[str, Any]] = Field(..., min_length=2)
    include_html: bool = Field(True)
    drift_share: float = Field(0.5, gt=0.0, le=1.0)


def _encode_weather(val: str | int) -> int:
    if isinstance(val, int) and val in (0, 1, 2):
        return val
    s = str(val).strip().title()
    return WEATHER_MAP.get(s, WEATHER_MAP.get(str(val).strip(), 2))


def _build_feature_df(payload: PredictRequest) -> pd.DataFrame:
    weather_code = _encode_weather(payload.weather_condition)
    row = {
        "Month": float(payload.month),
        "Year": float(payload.year),
        "Market_Growth_Percentage": float(payload.market_growth),
        "Cement_Variability": float(payload.cement_variability),
        "Aggregates_Variability": float(payload.aggregates_variability),
        "Number_of_Clients": float(payload.clients),
        "Total_Projects": float(payload.projects),
        "Average_Project_Size": float(payload.project_size),
        "Delivery_Time": float(payload.delivery_time),
        "Average_Price": float(payload.average_price),
        "Early_Delivery_Percentage": float(payload.early_delivery),
        "Delayed_Delivery_Percentage": float(payload.delayed_delivery),
        "Weather_Condition": float(weather_code),
        "Fuel_Price": float(payload.fuel_price),
        "Supplier_Delay_Days": float(payload.supplier_delay),
        "Labor_Availability": float(payload.labor_availability),
        "Inventory_Level": float(payload.inventory),
        "Concrete_Production": float(payload.production),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def _compute_stock_recommendation(
    predicted_demand: float,
    inventory_level: float,
    supplier_delay_days: int,
    weather_code: int,
) -> Dict[str, Any]:
    """Translate demand forecast into actionable construction procurement metrics."""
    risk_pct = 0.10 + (min(supplier_delay_days, 10) * 0.015) + (0.04 if weather_code == 1 else 0.0)
    safety_stock_buffer = round(predicted_demand * risk_pct, 2)
    target_stock_level = round(predicted_demand + safety_stock_buffer, 2)
    net_reorder_qty = round(max(0.0, target_stock_level - inventory_level), 2)
    coverage_ratio = round((inventory_level / predicted_demand) * 100.0, 1) if predicted_demand > 0 else 100.0

    if inventory_level < predicted_demand * 0.75:
        status = "Critical Deficit"
    elif inventory_level < target_stock_level:
        status = "Reorder Recommended"
    elif inventory_level <= target_stock_level * 1.25:
        status = "Optimal Stock"
    else:
        status = "Surplus Buffer"

    return {
        "predicted_demand": round(predicted_demand, 2),
        "current_inventory": round(inventory_level, 2),
        "safety_stock_buffer": safety_stock_buffer,
        "target_stock_level": target_stock_level,
        "recommended_order_qty": net_reorder_qty,
        "inventory_coverage_pct": coverage_ratio,
        "risk_buffer_pct": round(risk_pct * 100.0, 1),
        "stock_status": status,
    }


def _compute_shap_explanation(input_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute local SHAP feature attributions and render horizontal impact chart."""
    sv_raw = shap_explainer.shap_values(input_df)
    if hasattr(sv_raw, "values"):
        sv = np.asarray(sv_raw.values[0], dtype=float)
        base_val = float(np.asarray(sv_raw.base_values).ravel()[0])
    else:
        sv = np.asarray(sv_raw[0], dtype=float)
        ev = getattr(shap_explainer, "expected_value", 0.0)
        base_val = float(np.asarray(ev).ravel()[0])

    contributions = []
    for feat, impact in zip(FEATURE_COLUMNS, sv):
        contributions.append(
            {
                "feature": feat,
                "value": round(float(input_df[feat].iloc[0]), 2),
                "shap_impact": round(float(impact), 2),
                "abs_impact": abs(float(impact)),
            }
        )

    contributions.sort(key=lambda x: x["abs_impact"], reverse=True)
    top_factors = contributions[:8]

    plot_items = list(reversed(top_factors))
    labels = [f"{item['feature']} ({item['value']})" for item in plot_items]
    values = [item["shap_impact"] for item in plot_items]
    colors = ["#ff6b00" if v >= 0 else "#00f2fe" for v in values]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    _style_dark_ax(ax, fig)
    bars = ax.barh(labels, values, color=colors, edgecolor="#1e293b", height=0.62)
    ax.axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.set_title(
        f"SHAP Local Feature Impact (Base Forecast: {base_val:,.1f} Tons)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("SHAP Contribution to Material Demand (Tons)")
    for bar, val in zip(bars, values):
        offset = max(abs(max(values, default=1)), abs(min(values, default=1)), 1) * 0.02
        ha = "left" if val >= 0 else "right"
        x_pos = val + offset if val >= 0 else val - offset
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.1f}",
            va="center",
            ha=ha,
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.margins(x=0.18)
    plt.tight_layout()

    return {
        "base_value": round(base_val, 2),
        "shap_mode": shap_mode,
        "top_factors": [
            {k: v for k, v in item.items() if k != "abs_impact"} for item in top_factors
        ],
        "chart": _fig_to_data_uri(fig),
    }


def _compute_lime_explanation(input_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute local LIME surrogate regression weights and render explanation chart."""
    exp = lime_explainer.explain_instance(
        data_row=input_df.iloc[0].values,
        predict_fn=lambda arr: model.predict(pd.DataFrame(arr, columns=FEATURE_COLUMNS)),
        num_features=8,
        num_samples=600,
    )
    lime_pairs = exp.as_list()
    factors = [
        {"rule": rule, "weight": round(float(weight), 2)}
        for rule, weight in lime_pairs
    ]

    plot_items = list(reversed(factors))
    labels = [item["rule"] for item in plot_items]
    values = [item["weight"] for item in plot_items]
    colors = ["#10b981" if v >= 0 else "#f43f5e" for v in values]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    _style_dark_ax(ax, fig)
    bars = ax.barh(labels, values, color=colors, edgecolor="#1e293b", height=0.62)
    ax.axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.set_title("LIME Local Surrogate Explanation (Top 8 Rules)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel("Local Linear Weight (Tons Impact)")
    for bar, val in zip(bars, values):
        offset = max(abs(max(values, default=1)), abs(min(values, default=1)), 1) * 0.02
        ha = "left" if val >= 0 else "right"
        x_pos = val + offset if val >= 0 else val - offset
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.1f}",
            va="center",
            ha=ha,
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.margins(x=0.18)
    plt.tight_layout()

    return {
        "local_prediction": round(float(exp.local_pred[0]), 2) if hasattr(exp, "local_pred") else None,
        "r2_local_fit": round(float(getattr(exp, "score", 0.0)), 4),
        "top_factors": factors,
        "chart": _fig_to_data_uri(fig),
    }


def _run_prediction_pipeline(payload: PredictRequest) -> Dict[str, Any]:
    input_df = _build_feature_df(payload)
    weather_code = int(input_df["Weather_Condition"].iloc[0])
    predicted_demand = float(model.predict(input_df)[0])
    stock_plan = _compute_stock_recommendation(
        predicted_demand=predicted_demand,
        inventory_level=payload.inventory,
        supplier_delay_days=payload.supplier_delay,
        weather_code=weather_code,
    )
    shap_res = _compute_shap_explanation(input_df)
    lime_res = _compute_lime_explanation(input_df)

    return {
        "status": "ok",
        "model_used": model_label,
        "model_version": model_version,
        "inputs": {
            **payload.model_dump(),
            "weather_label": WEATHER_LABELS.get(weather_code, "Sunny"),
        },
        "stock_plan": stock_plan,
        "xai": {
            "shap": shap_res,
            "lime": lime_res,
        },
    }


def _build_analytics_payload() -> Dict[str, Any]:
    global _ANALYTICS_CACHE
    if _ANALYTICS_CACHE is not None:
        return _ANALYTICS_CACHE

    # 1. Dataset KPIs
    summary = {
        "total_records": int(len(df_dataset)),
        "feature_count": len(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "demand_min": round(float(df_dataset[TARGET_COLUMN].min()), 2),
        "demand_mean": round(float(df_dataset[TARGET_COLUMN].mean()), 2),
        "demand_max": round(float(df_dataset[TARGET_COLUMN].max()), 2),
        "inventory_mean": round(float(df_dataset["Inventory_Level"].mean()), 2),
        "concrete_mean": round(float(df_dataset["Concrete_Production"].mean()), 2),
        "weather_distribution": {
            WEATHER_LABELS.get(int(k), str(k)): int(v)
            for k, v in df_dataset["Weather_Condition"].value_counts().to_dict().items()
        },
    }

    # 2. Training metrics CSV
    metrics_path = _resolve_path("training_metrics.csv")
    benchmarks: List[Dict[str, Any]] = []
    if metrics_path:
        mdf = pd.read_csv(metrics_path)
        benchmarks = mdf.to_dict(orient="records")

    # 3. Global SHAP Importance Chart across 200 background samples
    sv_global = shap_explainer.shap_values(X_background)
    if hasattr(sv_global, "values"):
        sv_arr = np.abs(np.asarray(sv_global.values, dtype=float))
    else:
        sv_arr = np.abs(np.asarray(sv_global, dtype=float))
    mean_abs_shap = sv_arr.mean(axis=0)
    global_imp = sorted(
        zip(FEATURE_COLUMNS, mean_abs_shap), key=lambda x: x[1], reverse=True
    )
    top12 = list(reversed(global_imp[:12]))

    fig1, ax1 = plt.subplots(figsize=(8.5, 4.8))
    _style_dark_ax(ax1, fig1)
    ax1.barh(
        [x[0] for x in top12],
        [x[1] for x in top12],
        color="#ff6b00",
        edgecolor="#1e293b",
        height=0.64,
    )
    ax1.set_title("Global SHAP Feature Importance (Mean |SHAP Value|)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Average Impact on Material Demand (Tons)")
    plt.tight_layout()
    global_shap_chart = _fig_to_data_uri(fig1)

    # 4. Monthly Demand vs Inventory Trend
    monthly = (
        df_dataset.groupby("Month")[["Material_Demand", "Inventory_Level", "Concrete_Production"]]
        .mean()
        .reset_index()
    )
    fig2, ax2 = plt.subplots(figsize=(8.5, 4.5))
    _style_dark_ax(ax2, fig2)
    ax2.plot(monthly["Month"], monthly["Material_Demand"], marker="o", color="#ff6b00", linewidth=2.5, label="Avg Material Demand")
    ax2.plot(monthly["Month"], monthly["Concrete_Production"], marker="s", color="#00f2fe", linewidth=2.2, label="Avg Concrete Production")
    ax2.plot(monthly["Month"], monthly["Inventory_Level"], marker="^", color="#10b981", linewidth=2.2, label="Avg Inventory Level")
    ax2.set_xticks(range(1, 13))
    ax2.set_title("Monthly Construction Material Demand vs Inventory Profile", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Quantity (Tons / m³)")
    ax2.grid(color="#1e293b", linestyle="--", alpha=0.7)
    ax2.legend(facecolor="#0a0f1d", edgecolor="#334155", labelcolor="#f8fafc")
    plt.tight_layout()
    monthly_trend_chart = _fig_to_data_uri(fig2)

    # 5. Correlation Heatmap (Top 10 features correlated with target)
    corr_cols = [
        "Concrete_Production",
        "Average_Project_Size",
        "Total_Projects",
        "Number_of_Clients",
        "Inventory_Level",
        "Market_Growth_Percentage",
        "Supplier_Delay_Days",
        "Fuel_Price",
        "Labor_Availability",
        "Material_Demand",
    ]
    corr_matrix = df_dataset[corr_cols].corr()
    fig3, ax3 = plt.subplots(figsize=(9.0, 6.2))
    _style_dark_ax(ax3, fig3)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        ax=ax3,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
    )
    ax3.set_title("Feature Correlation Matrix with Material Demand", fontsize=12, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    correlation_chart = _fig_to_data_uri(fig3)

    _ANALYTICS_CACHE = {
        "status": "ok",
        "model_used": model_label,
        "summary": summary,
        "global_importance": [
            {"feature": f, "mean_abs_shap": round(float(val), 2)} for f, val in global_imp
        ],
        "benchmarks": benchmarks,
        "charts": {
            "global_shap": global_shap_chart,
            "monthly_trend": monthly_trend_chart,
            "correlation_heatmap": correlation_chart,
        },
    }
    return _ANALYTICS_CACHE


def _run_benchmark_training(sample_size: int = 3000, test_size: float = 0.2) -> Dict[str, Any]:
    """Run live multi-model regression benchmark on a subset of the dataset."""
    sample_n = min(sample_size, len(df_dataset))
    df_sub = df_dataset.sample(n=sample_n, random_state=42)
    X = df_sub[FEATURE_COLUMNS]
    y = df_sub[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    candidates: Dict[str, Any] = {
        "Random Forest": RandomForestRegressor(n_estimators=60, max_depth=14, random_state=42, n_jobs=-1),
        "LightGBM": LGBMRegressor(n_estimators=150, learning_rate=0.08, random_state=42, verbose=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=120, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=60, max_depth=14, random_state=42, n_jobs=-1),
    }
    if XGBRegressor is not None:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=6, random_state=42, verbosity=0, n_jobs=-1
        )
    if CatBoostRegressor is not None:
        candidates["CatBoost"] = CatBoostRegressor(
            iterations=200, learning_rate=0.08, depth=6, random_seed=42, verbose=0
        )

    results = []
    for name, est in candidates.items():
        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        preds = est.predict(X_test)
        elapsed = time.perf_counter() - t0
        results.append(
            {
                "Model": name,
                "System": "Existing Baseline" if name == "Random Forest" else "Proposed Engine",
                "R2_Score": round(float(r2_score(y_test, preds)), 6),
                "MAE": round(float(mean_absolute_error(y_test, preds)), 2),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
                "Train_Time_Sec": round(elapsed, 2),
            }
        )

    results.sort(key=lambda r: r["R2_Score"], reverse=True)
    best = results[0]

    # Render live benchmark comparison chart (R2 & RMSE side-by-side)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    _style_dark_ax(ax1, fig)
    _style_dark_ax(ax2, fig)

    names = [r["Model"] for r in results]
    r2_vals = [r["R2_Score"] for r in results]
    rmse_vals = [r["RMSE"] for r in results]
    bar_colors = ["#ff6b00" if r["Model"] == best["Model"] else "#00f2fe" for r in results]

    ax1.barh(names[::-1], r2_vals[::-1], color=bar_colors[::-1], height=0.58)
    ax1.set_xlim(max(0.95, min(r2_vals) - 0.005), 1.001)
    ax1.set_title("R² Accuracy Score (Higher is Better)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("R² Score")

    ax2.barh(names[::-1], rmse_vals[::-1], color=bar_colors[::-1], height=0.58)
    ax2.set_title("Root Mean Squared Error - RMSE (Lower is Better)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("RMSE (Tons)")

    plt.tight_layout()
    chart_uri = _fig_to_data_uri(fig)

    return {
        "status": "ok",
        "sample_size": sample_n,
        "test_size": test_size,
        "best_model": best["Model"],
        "best_r2": best["R2_Score"],
        "results": results,
        "chart": chart_uri,
    }


def _extract_evidently_summary(report_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Parse Evidently 0.7+ or 0.4-0.6 report dictionary into a uniform drift summary."""
    dataset_drift = False
    drift_share = 0.0
    drifted_columns: List[str] = []
    total_columns = len(FEATURE_COLUMNS)
    feature_drifts: List[Dict[str, Any]] = []

    metrics_list = report_dict.get("metrics", [])
    for entry in metrics_list:
        metric_id = str(entry.get("metric_id") or entry.get("metric") or "")
        value = entry.get("value") if "value" in entry else entry.get("result", {})

        if "DriftedColumnsCount" in metric_id and isinstance(value, dict):
            drift_share = float(value.get("share", 0.0))
            count = int(value.get("count", 0))
            dataset_drift = drift_share >= 0.5 or count > (total_columns / 2)
        elif "ValueDrift" in metric_id and isinstance(value, dict):
            col_name = str(entry.get("config", {}).get("column") or value.get("column_name") or "")
            if col_name:
                drifted = bool(value.get("drift_detected", False))
                p_val = value.get("value")
                if drifted and col_name not in drifted_columns:
                    drifted_columns.append(col_name)
                feature_drifts.append(
                    {
                        "feature": col_name,
                        "drift_detected": drifted,
                        "stat_value": round(float(p_val), 6) if isinstance(p_val, (int, float)) else None,
                    }
                )
        elif isinstance(value, dict) and "drift_by_columns" in value:
            dataset_drift = bool(value.get("dataset_drift", dataset_drift))
            total_columns = int(value.get("number_of_columns", total_columns))
            drift_share = float(value.get("share_of_drifted_columns", drift_share))
            for col_name, col_info in value.get("drift_by_columns", {}).items():
                drifted = bool(col_info.get("drift_detected", False))
                if drifted and col_name not in drifted_columns:
                    drifted_columns.append(col_name)
                feature_drifts.append(
                    {
                        "feature": col_name,
                        "drift_detected": drifted,
                        "stat_value": round(float(col_info.get("drift_score", 0.0)), 6)
                        if isinstance(col_info.get("drift_score"), (int, float))
                        else None,
                    }
                )

    return {
        "dataset_drift": dataset_drift,
        "drift_share": round(drift_share, 4),
        "drifted_count": len(drifted_columns),
        "total_columns": total_columns,
        "drifted_columns": drifted_columns,
        "feature_drifts": feature_drifts,
    }


def _run_evidently_drift_report(
    rows: List[Dict[str, Any]],
    include_html: bool = True,
    drift_share: float = 0.5,
) -> Dict[str, Any]:
    """Run Evidently AI DataDriftPreset comparing live inference rows against baseline."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        from evidently.report import Report  # type: ignore
        from evidently.metric_preset import DataDriftPreset  # type: ignore

    cur_df = pd.DataFrame(rows)
    for col in FEATURE_COLUMNS:
        if col not in cur_df.columns:
            cur_df[col] = float(X_background[col].median())
        elif col == "Weather_Condition":
            cur_df[col] = cur_df[col].apply(_encode_weather).astype(float)
        else:
            cur_df[col] = pd.to_numeric(cur_df[col], errors="coerce").fillna(float(X_background[col].median()))

    cur_df = cur_df[FEATURE_COLUMNS].astype(float)
    ref_df = X_background[FEATURE_COLUMNS].astype(float)

    report = Report([DataDriftPreset(drift_share=drift_share)])
    snapshot = report.run(reference_data=ref_df, current_data=cur_df)
    target = snapshot if snapshot is not None else report

    if hasattr(target, "dict"):
        report_dict = target.dict()
    elif hasattr(target, "as_dict"):
        report_dict = target.as_dict()
    else:
        report_dict = json.loads(target.json())

    summary = _extract_evidently_summary(report_dict)

    html_report = None
    if include_html:
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            target.save_html(tmp_path)
            with open(tmp_path, "r", encoding="utf-8") as handle:
                html_report = handle.read()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return {
        "status": "ok",
        "model_version": model_version,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        **summary,
        "html_report": html_report,
    }


# ============================================================
# FASTAPI APP + CORS
# ============================================================

api = FastAPI(
    title="Construction Material Stock MLOps & XAI API",
    description="LightGBM forecasting with SHAP & LIME explainability, dataset analytics, and benchmarking.",
    version="1.0.0",
)

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@api.get("/health")
def health():
    return {
        "status": "ok",
        "service": "hf-space-mlops",
        "model_loaded": model is not None,
        "model_name": model_label,
        "model_version": model_version,
        "xai_engines": ["SHAP", "LIME"],
        "monitoring_engine": "Evidently AI",
        "shap_mode": shap_mode,
        "dataset_rows": int(len(df_dataset)),
        "feature_count": len(FEATURE_COLUMNS),
    }


@api.post("/predict")
def predict_endpoint(payload: PredictRequest):
    try:
        return _run_prediction_pipeline(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@api.get("/analytics")
def analytics_endpoint():
    try:
        return _build_analytics_payload()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@api.post("/train")
def train_endpoint(payload: Optional[TrainRequest] = None):
    req = payload or TrainRequest()
    try:
        return _run_benchmark_training(sample_size=req.sample_size, test_size=req.test_size)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@api.post("/drift_report")
def drift_report_endpoint(payload: DriftReportRequest):
    try:
        return _run_evidently_drift_report(
            rows=payload.rows,
            include_html=payload.include_html,
            drift_share=payload.drift_share,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================
# GRADIO INTERFACE MOUNTED AT /
# ============================================================

def _gpu_decorator(fn):
    if spaces is not None:
        return spaces.GPU(fn)
    return fn


@_gpu_decorator
def _gradio_predict(
    month, year, market_growth, clients, projects, project_size,
    production, inventory, weather_condition, supplier_delay, fuel_price, labor_availability
):
    req = PredictRequest(
        month=int(month),
        year=int(year),
        market_growth=float(market_growth),
        clients=int(clients),
        projects=int(projects),
        project_size=float(project_size),
        production=float(production),
        inventory=float(inventory),
        weather_condition=weather_condition,
        supplier_delay=int(supplier_delay),
        fuel_price=float(fuel_price),
        labor_availability=float(labor_availability),
    )
    res = _run_prediction_pipeline(req)
    sp = res["stock_plan"]
    summary_md = (
        f"### Forecast: **{sp['predicted_demand']:,.2f} Tons**\n"
        f"- **Stock Status:** `{sp['stock_status']}`\n"
        f"- **Safety Stock Buffer ({sp['risk_buffer_pct']}%):** `{sp['safety_stock_buffer']:,.2f} Tons`\n"
        f"- **Recommended Order Quantity:** `{sp['recommended_order_qty']:,.2f} Tons`\n"
        f"- **Inventory Coverage:** `{sp['inventory_coverage_pct']}%`"
    )

    # Decode base64 charts back to PIL/numpy or serve via HTML img
    shap_html = f'<img src="{res["xai"]["shap"]["chart"]}" style="width:100%;border-radius:10px;" />'
    lime_html = f'<img src="{res["xai"]["lime"]["chart"]}" style="width:100%;border-radius:10px;" />'
    return summary_md, shap_html, lime_html


with gr.Blocks(title="StockOptim MLOps & Explainable AI") as demo:
    gr.Markdown(
        "# 🏗️ StockOptim — Construction Material Stock MLOps & XAI\n"
        "Powered by **LightGBM Regressor**, **SHAP**, and **LIME**. "
        "JSON API endpoints available at `/health`, `/predict`, `/analytics`, and `/train`."
    )
    with gr.Tab("Predict & Explain (SHAP + LIME)"):
        with gr.Row():
            with gr.Column():
                m_in = gr.Slider(1, 12, value=5, step=1, label="Forecast Month")
                y_in = gr.Number(value=2026, label="Forecast Year")
                mg_in = gr.Number(value=4.5, label="Market Growth %")
                cl_in = gr.Number(value=45, label="Number of Active Clients")
                pr_in = gr.Number(value=24, label="Total Active Projects")
                ps_in = gr.Number(value=3500, label="Average Project Size (m²)")
            with gr.Column():
                cp_in = gr.Number(value=8500, label="Concrete Production (m³)")
                inv_in = gr.Number(value=2500, label="Current Inventory Level (Tons)")
                w_in = gr.Dropdown(["Sunny", "Cloudy", "Rainy"], value="Sunny", label="Weather Condition")
                sd_in = gr.Slider(0, 7, value=2, step=1, label="Supplier Delay Days")
                fp_in = gr.Number(value=100, label="Fuel Price Index")
                la_in = gr.Slider(50, 100, value=85, step=1, label="Labor Availability (%)")
        btn = gr.Button("Run Demand Forecast & XAI", variant="primary")
        out_md = gr.Markdown()
        with gr.Row():
            out_shap = gr.HTML(label="SHAP Explanation")
            out_lime = gr.HTML(label="LIME Explanation")
        btn.click(
            _gradio_predict,
            inputs=[m_in, y_in, mg_in, cl_in, pr_in, ps_in, cp_in, inv_in, w_in, sd_in, fp_in, la_in],
            outputs=[out_md, out_shap, out_lime],
        )

    with gr.Tab("API Reference"):
        gr.Markdown(
            "- `GET /health` — Readiness & model version check\n"
            "- `POST /predict` — Returns demand forecast, reorder plan, SHAP chart & LIME chart\n"
            "- `GET /analytics` — Dataset summary, global SHAP importance, correlation & trend charts\n"
            "- `POST /train` — Live multi-model benchmark comparison\n"
            "- `POST /drift_report` — Evidently AI data drift report (HTML + JSON)"
        )

try:
    app = gr.mount_gradio_app(api, demo, path="/", ssr_mode=False)
except TypeError:
    app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)

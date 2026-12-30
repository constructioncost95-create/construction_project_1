---
title: Construction Material Stock Optimization XAI
emoji: 🏗️
colorFrom: yellow
colorTo: indigo
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
---

# Construction Material Stock Optimization with Explainable AI

FastAPI + Gradio inference, **SHAP & LIME Explainable AI (XAI)**, dataset analytics, and live model benchmarking backend for **StockOptim** (`Akhya/construction_cost`).

## API Endpoints

- `GET /health` — Health, model version & readiness status
- `POST /predict` — Material demand forecast, safety stock recommendation, and SHAP + LIME plots
- `GET /analytics` — Dataset summary, global SHAP importance, correlation heatmap, and benchmarks
- `POST /train` — Live multi-model benchmarking (LightGBM, XGBoost, CatBoost, Gradient Boosting, Extra Trees, Random Forest)
- `POST /drift_report` — Evidently AI data drift detection (JSON summary + interactive HTML dashboard)

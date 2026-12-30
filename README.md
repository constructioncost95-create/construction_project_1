# Construction Material Stock Optimization with Explainable AI (Production MLOps)

End-to-end MLOps construction inventory forecasting & procurement decision-support application built with **Django + Explainable AI (SHAP & LIME) + MLflow + GitHub Actions CI/CD + Hugging Face Spaces + Evidently AI Monitoring**:

- **Training, Validation & MLflow Pipeline (`train.py`)** — validates dataset schema/nulls/domain ranges, benchmarks models, enforces an R² quality gate (`--min-r2`), generates baseline histograms in [`hf_space/metadata.json`](hf_space/metadata.json) & [`media/metadata.json`](media/metadata.json), and logs runs + model registry artifacts to MLflow (`sqlite:///mlflow.db`).
- **Hugging Face Gradio + FastAPI Space (`hf_space/`)** — serves `/health`, `/predict` (LightGBM + SHAP + LIME), `/analytics`, `/train` (live 6-model benchmark), and `/drift_report` (**Evidently AI** HTML + JSON drift report) at `https://akhya-construction-cost.hf.space`.
- **Lightweight Django Web App on PythonAnywhere** — serves the StockOptim UI, engineer registration (`make_password()`), prediction history (`db.sqlite3`), PDF optimization & XAI reports (`reportlab`), `/health/`, `/pipeline/` (live 5-stage MLOps status), and `/monitoring/` (pure-Python PSI & Z-score drift + Evidently AI iframe) using only 3 lightweight packages (`Django`, `python-dotenv`, `reportlab`).

---

## Architecture Overview

```text
DATASET (media/processed_dataset.csv or hf_space/background_200.csv)
        │
        ▼
Data Validation & Training (train.py + baseline histograms + min-R2 gate)
        │
        ▼
MLflow Tracking & Registry (sqlite:///mlflow.db + metadata.json)
        │
        ▼
GitHub Actions CI/CD (.github/workflows/ci_cd.yml)
  ├── django-tests (manage.py check + migrate + test)
  ├── ml-quality-gate (train.py + MLflow + R2 gate)
  ├── deploy-huggingface (push hf_space/ + release tag)
  └── deploy-pythonanywhere (git pull + migrate + reload)
        │
        ├───────────────────────────────┐
        ▼                               ▼
PythonAnywhere (Lightweight Django)   Hugging Face Space (Gradio + FastAPI)
- Auth, History, PDF Reports          - /health, /predict, /analytics, /train
- /pipeline/ & /monitoring/           - SHAP & LIME XAI plots (base64 PNG)
- Pure-Python PSI & Z-shift Drift     - /drift_report (Evidently AI HTML + JSON)
```

---

## Step 1: Validate, Train & Version Locally

```bash
pip install mlflow numpy "pandas>=2.2.0,<3.0" scikit-learn lightgbm joblib
python train.py --version v1.0.0 --min-r2 0.90
```

Inspect MLflow runs locally:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Step 2: Push the Inference, XAI & Drift Space to Hugging Face (`Akhya/construction_cost`)

```bash
pip install huggingface_hub python-dotenv
python scripts/push_to_hf.py --repo-id Akhya/construction_cost --token hf_YOUR_WRITE_TOKEN
```

This uploads [`hf_space/README.md`](hf_space/README.md), [`hf_space/requirements.txt`](hf_space/requirements.txt), [`hf_space/app.py`](hf_space/app.py), [`hf_space/background_200.csv`](hf_space/background_200.csv), [`hf_space/metadata.json`](hf_space/metadata.json), `media/best_material_stock_model.pkl`, `media/processed_dataset.csv`, and `media/training_metrics.csv`, and tags the Space release (e.g. `v1.0.0`).

Wait ~2–3 minutes for the Space to build, then verify:
- `https://akhya-construction-cost.hf.space/health`
- `POST https://akhya-construction-cost.hf.space/predict`
- `POST https://akhya-construction-cost.hf.space/drift_report`

---

## Step 3: Push Code to GitHub & Configure CI/CD (`constructioncost95-create/construction_project_1`)

```bash
git init
git branch -M main
git remote add origin https://github.com/constructioncost95-create/construction_project_1.git
git status
git add .
git commit -m "Implement full MLOps pipeline with MLflow, /pipeline/, /monitoring/, and Evidently AI"
git push -u origin main
```

In GitHub **Settings -> Secrets and variables -> Actions**:
- **Secrets:**
  - `HF_TOKEN` = Hugging Face Write token
  - `PA_API_TOKEN` = PythonAnywhere API token
  - `PA_USERNAME` = `Construction1234` *(or set as Variable)*
- **Variables:**
  - `HF_REPO_ID` = `Akhya/construction_cost`
  - `PA_USERNAME` = `Construction1234`
  - `PA_DOMAIN` = `construction1234.pythonanywhere.com`
  - `PA_CONSOLE_ID` = PythonAnywhere Bash console ID *(optional, for auto `git pull` + `migrate`)*

---

## Step 4: Deploy Lightweight Django on PythonAnywhere (`Construction1234`)

1. Open a **$ Bash** console in PythonAnywhere and clone/pull your GitHub repo:
   ```bash
   git clone https://github.com/constructioncost95-create/construction_project_1.git
   cd construction_project_1
   ```
2. Create a clean virtual environment and install the 3 lightweight dependencies:
   ```bash
   mkvirtualenv stockoptim-env --python=/usr/bin/python3.10
   pip install --no-cache-dir -r requirements.txt
   ```
3. Create `.env` from [`.env.example`](.env.example):
   ```bash
   SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(50))")
   cat <<EOF > .env
   DJANGO_SECRET_KEY=$SECRET
   DJANGO_DEBUG=False
   DJANGO_ALLOWED_HOSTS=construction1234.pythonanywhere.com
   DJANGO_CSRF_TRUSTED_ORIGINS=https://construction1234.pythonanywhere.com
   HF_API_URL=https://akhya-construction-cost.hf.space
   GITHUB_REPO=constructioncost95-create/construction_project_1
   EOF
   ```
4. Initialize database, superuser, and static files:
   ```bash
   python manage.py migrate
   ADMIN_PASSWORD="YourStrongAdminPassword" python create_admin.py
   python manage.py collectstatic --noinput
   ```
5. Reload the **Web** app in PythonAnywhere and verify:
   - `https://construction1234.pythonanywhere.com/health/`
   - `https://construction1234.pythonanywhere.com/pipeline/`
   - `https://construction1234.pythonanywhere.com/monitoring/`

---

## Local Development

```bash
pip install -r requirements.txt
python manage.py migrate
ADMIN_PASSWORD="LocalAdminPassword123!" python create_admin.py
python manage.py runserver
```

Open `http://127.0.0.1:8000/`, `/pipeline/`, and `/monitoring/`.

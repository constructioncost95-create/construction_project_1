# `<PROJECT_NAME>` — Production MLOps Template README

Reusable blueprint for deploying **Django + Explainable AI + MLflow + GitHub Actions CI/CD + Hugging Face Spaces + Evidently AI Monitoring** on free tiers (**PythonAnywhere** + **Hugging Face**).

Replace every `<PLACEHOLDER>` with your new project's values.

---

## 1. End-to-End Architecture

```text
DATASET (media/<dataset>.csv)
        │
        ▼
Data Validation (schema, nulls, clinical/domain ranges)
        │
        ▼
ML Model Training & Evaluation (train.py + baseline stats + min-F1 gate)
        │
        ▼
MLflow Tracking & Model Registry (SQLite backend + skops_trusted_types)
        │
        ▼
Model Artifacts + metadata.json ──► Hugging Face Space Tag (v1.0.0)
        │
        ▼
GitHub Repository ──► GitHub Actions CI/CD
                      ├── django-tests (manage.py check + test)
                      ├── ml-quality-gate (validate + sample train + MLflow + F1 gate)
                      ├── deploy-huggingface (push hf_space/ + release tag)
                      └── deploy-pythonanywhere (git pull + migrate + reload)
        │
        ├───────────────────────────────┐
        ▼                               ▼
PythonAnywhere (Lightweight Django)   Hugging Face Space (Gradio + FastAPI)
- Auth, UI, History, PDF Reports      - /health, /predict, /analytics, /train
- /pipeline/ & /monitoring/           - SHAP / LIME XAI plots (base64 PNG)
- Pure-Python PSI & Z-shift Drift     - /drift_report (Evidently AI HTML + JSON)
```

> **Why this split works on free tiers:** PythonAnywhere Free has a **512 MB disk quota** and an outbound domain allowlist. Keeping heavy ML/XAI/Evidently packages in Hugging Face Spaces and calling them from the **browser via `fetch()`** keeps PythonAnywhere under ~50 MB and avoids server proxy blocks.

---

## 2. Standard Project Structure

```text
<PROJECT_REPO>/
├── .env.example                       # DJANGO_SECRET_KEY, DJANGO_ALLOWED_HOSTS, HF_API_URL
├── .gitignore                         # Excludes .env, db.sqlite3, logs/, staticfiles/, media/*.pkl, mlruns/, mlflow.db
├── manage.py
├── create_admin.py                    # Creates/resets default admin with make_password()
├── train.py                           # Data validation, training/eval, metadata.json, MLflow logging, F1 gate
├── requirements.txt                   # Lightweight ONLY: Django, python-dotenv, reportlab
├── PROJECT_STRUCTURE.md
├── README.md
│
├── .github/workflows/ci_cd.yml        # django-tests, ml-quality-gate, deploy-huggingface, deploy-pythonanywhere
├── <django_project>/                  # settings.py (HF_API_URL), urls.py (/health/, /pipeline/, /monitoring/), views.py
├── admins/                            # Admin login, dashboard, user activation/blocking
├── users/
│   ├── forms.py                       # ModelForm with make_password() in save()
│   ├── models.py                      # UserRegistrationModel, PredictionHistoryModel (with model_version), InferenceLog
│   ├── monitoring.py                  # Pure-Python metrics + PSI & Z-score drift computation
│   ├── tests.py                       # Route, auth, save_prediction, PDF, and monitoring tests (Django-only deps)
│   └── views.py                       # Auth, prediction/training/analytics/monitoring views, /save_prediction/, PDF
│
├── hf_space/
│   ├── README.md                      # sdk: gradio, python_version: '3.12', app_file: app.py
│   ├── requirements.txt               # fastapi, uvicorn, numpy, pandas<3.0, scikit-learn, xgboost-cpu, shap, lime, evidently>=0.7.0
│   ├── app.py                         # FastAPI (/health, /predict, /analytics, /train, /drift_report) + Gradio mounted at /
│   ├── background_200.csv             # 200-row XAI & Evidently baseline sample (small enough for Git)
│   └── metadata.json                  # Version, dataset SHA-256, accuracy/F1, baseline feature histograms
│
├── assets/
│   ├── static/                        # CSS, JS, images
│   └── templates/
│       ├── index.html                 # Public landing page (links to /pipeline/, /monitoring/)
│       ├── pipeline.html              # Live MLOps pipeline status (/health + GitHub Actions API + /monitoring/api/)
│       ├── monitoring.html            # Baseline metrics, live traffic/latency, PSI table, Evidently AI iframe
│       ├── admins/                    # Admin UI
│       └── users/                     # User UI (prediction.html, training.html, analytics.html, history.html)
│
├── media/
│   ├── <dataset>.csv                  # Tracked dataset (or small sample if >50 MB)
│   ├── <model>.pkl                    # Gitignored (hosted on Hugging Face)
│   ├── <scaler>.pkl                   # Gitignored (hosted on Hugging Face)
│   └── metadata.json
│
└── scripts/
    └── push_to_hf.py                  # Uploads hf_space/ (+ optional artifacts), tags release (e.g. v1.0.0)
```

---

## 3. Critical Rules & Gotchas (Avoid Repeating Past Errors)

1. **Hugging Face Spaces (`hf_space/`):**
   - Create the Space in the Hugging Face web UI first (`sdk: gradio`, `python_version: '3.12'`); API `create_repo(..., space_sdk="docker")` requires HF PRO on newer/free accounts.
   - Set `os.environ.setdefault("GRADIO_SSR_MODE", "False")` and `ssr_mode=False` on `gr.mount_gradio_app(...)` to prevent Gradio 6 Node SSR from colliding with Uvicorn on port `7860`.
   - If the Space uses ZeroGPU, include a `@spaces.GPU` decorator (with a fallback `try/except ImportError`).
   - Use **`xgboost-cpu`** (not `xgboost`) and **`pandas>=2.2.0,<3.0`** + **`evidently>=0.7.0`** (Pandas 3.x removed `infer_dtype_from_object` used by Evidently).
2. **MLflow 3 in `train.py` & CI:**
   - Use SQLite tracking URI (`sqlite:///mlflow.db`) — MLflow 3 deprecates `file://mlruns`.
   - Use `name="model"` (with `artifact_path="model"` fallback) and pass explicit `skops_trusted_types=[...]` when logging sklearn/XGBoost pipelines.
   - Keep `users/tests.py` free of `mlflow`/`sklearn` imports so the lightweight `django-tests` CI job passes using only `requirements.txt`.
3. **PythonAnywhere Free Tier:**
   - Install with `pip install --no-cache-dir -r requirements.txt` (only `Django`, `python-dotenv`, `reportlab`).
   - Match the **Web** tab Python version (`3.10` or `3.12`) to the `mkvirtualenv` Python version and verify exact username capitalization (`/home/<PA_USER>/...`).
   - Pass `HF_API_URL` dynamically in Django views (never evaluate `settings.HF_API_URL` at `urls.py` import time) and render it with `{{ hf_api_url|json_script:"..." }}`.
4. **Security & Auth:**
   - Never store plaintext passwords: hash in `ModelForm.save()` with `make_password(...)`, and never commit `.env`, `db.sqlite3`, `mlruns/`, `mlflow.db`, or `hf_...` tokens.

---

## 4. Step-by-Step Deployment Checklist for a New Project

### Step 1: Validate, Train & Version Locally
```bash
pip install mlflow numpy "pandas>=2.2.0,<3.0" scikit-learn xgboost-cpu joblib
python train.py --version v1.0.0 --min-f1 0.90
```
- Creates `<model>.pkl`, `<scaler>.pkl`, `media/metadata.json`, `hf_space/metadata.json`, and logs the run to `mlflow.db`.
- Inspect runs anytime with:
  ```bash
  mlflow ui --backend-store-uri sqlite:///mlflow.db
  ```

### Step 2: Create & Push the Hugging Face Space
1. On **https://huggingface.co/spaces**, create a new **Gradio** Space (`<HF_USER>/<SPACE_NAME>`, Python `3.12`).
2. Update defaults in `settings.py`, `.env.example`, `scripts/push_to_hf.py`, and `views.py` (`repo`: `<GITHUB_USER>/<REPO>`).
3. Upload code, artifacts, and tag `v1.0.0`:
   ```bash
   python scripts/push_to_hf.py --repo-id <HF_USER>/<SPACE_NAME> --token <HF_WRITE_TOKEN>
   ```
4. Wait ~2–3 minutes for the Space to show **Running**, then verify:
   - `https://<hf-user>-<space-name>.hf.space/health`
   - `POST https://<hf-user>-<space-name>.hf.space/predict`
   - `POST https://<hf-user>-<space-name>.hf.space/drift_report`

### Step 3: Push to GitHub & Configure CI/CD
```bash
git init
git branch -M main
git remote add origin https://github.com/<GITHUB_USER>/<REPO>.git
git add .
git commit -m "Initial MLOps setup"
git push -u origin main
```
In GitHub **Settings -> Secrets and variables -> Actions**:
- **Secrets:**
  - `HF_TOKEN` = Hugging Face Write token
  - `PA_API_TOKEN` = PythonAnywhere API token (Account -> API token)
- **Variables:**
  - `HF_REPO_ID` = `<HF_USER>/<SPACE_NAME>`
  - `PA_USERNAME` = `<PA_USER>`
  - `PA_DOMAIN` = `<pa_user>.pythonanywhere.com`
  - `PA_CONSOLE_ID` = PythonAnywhere Bash console ID *(optional, for auto `git pull` + `migrate`)*

### Step 4: Deploy Lightweight Django on PythonAnywhere (`$ Bash` console)
```bash
git clone https://github.com/<GITHUB_USER>/<REPO>.git
cd <REPO>
mkvirtualenv <env-name> --python=/usr/bin/python3.10
pip install --no-cache-dir -r requirements.txt

SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(50))")
cat <<EOF > .env
DJANGO_SECRET_KEY=$SECRET
DJANGO_DEBUG=False
DJANGO_ALLOWED_HOSTS=<pa_user>.pythonanywhere.com
DJANGO_CSRF_TRUSTED_ORIGINS=https://<pa_user>.pythonanywhere.com
HF_API_URL=https://<hf-user>-<space-name>.hf.space
EOF

python manage.py migrate
ADMIN_PASSWORD="<STRONG_PASSWORD>" python create_admin.py
python manage.py collectstatic --noinput
```
Configure the PythonAnywhere **Web** tab:
- **Source code:** `/home/<PA_USER>/<REPO>`
- **Working directory:** `/home/<PA_USER>/<REPO>`
- **Python version:** `3.10` *(match virtualenv)*
- **Virtualenv:** `/home/<PA_USER>/.virtualenvs/<env-name>`
- **Static files:** `/static/` -> `/home/<PA_USER>/<REPO>/staticfiles` and `/media/` -> `/home/<PA_USER>/<REPO>/media`
- **WSGI file:** point `sys.path` to `/home/<PA_USER>/<REPO>` and `DJANGO_SETTINGS_MODULE` to `<django_project>.settings`, then click **Reload**.

### Step 5: Verify Live & Set Up Monitoring
1. Check `https://<pa_user>.pythonanywhere.com/health/` (`{"status": "ok"}`).
2. Check `https://<pa_user>.pythonanywhere.com/pipeline/` (all live stages green).
3. Run 2+ predictions via `/prediction/`, then open `/monitoring/` and click **Run Evidently AI Report**.
4. Add **UptimeRobot** HTTP(s) monitors (every 5 minutes) for:
   - `https://<pa_user>.pythonanywhere.com/health/`
   - `https://<hf-user>-<space-name>.hf.space/health`

---

## 5. Releasing a New Model Version (`v1.1.0`) & Rollback

```bash
# 1. Retrain, validate, log to MLflow, and bump metadata.json
python train.py --version v1.1.0 --min-f1 0.90

# 2. Push new .pkl + metadata.json and create tag v1.1.0 on Hugging Face
python scripts/push_to_hf.py --repo-id <HF_USER>/<SPACE_NAME> --token <HF_WRITE_TOKEN>

# 3. Commit updated metadata.json / dataset and push to GitHub
git add .
git commit -m "Release model v1.1.0"
git push origin main
```
- **Rollback:** In Hugging Face Space history/tags, revert to tag `v1.0.0` (or download artifacts with `revision="v1.0.0"`).

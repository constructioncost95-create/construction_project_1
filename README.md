# Construction Material Stock Optimization with Explainable AI (MLOps Ready)

Split-architecture construction inventory forecasting & procurement decision-support application:
- **Hugging Face Gradio + FastAPI Space (`hf_space/`)** — runs the **LightGBM Regressor** demand forecasting model, **SHAP** and **LIME** Explainable AI (XAI) plots, dataset analytics, and live 6-model benchmarking (`Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`, `Gradient Boosting`, `Extra Trees`).
- **Lightweight Django Web App on PythonAnywhere** — serves the StockOptim UI, engineer authentication & admin approval, prediction history (`db.sqlite3`), PDF optimization & XAI reports (`reportlab`), and `/health/` monitoring using only 3 lightweight packages (`Django`, `python-dotenv`, `reportlab`) well under PythonAnywhere's 512 MB free disk quota.

---

## Architecture Overview

1. **Hugging Face Space (`Akhya/construction_cost`)** — hosts [`hf_space/app.py`](hf_space/app.py), `best_material_stock_model.pkl`, `background_200.csv`, `processed_dataset.csv`, and `training_metrics.csv`. Exposes CORS-enabled JSON endpoints (`/health`, `/predict`, `/analytics`, `/train`) alongside a Gradio interface at `https://akhya-construction-cost.hf.space`.
2. **Browser `fetch()` + Django History** — on the Prediction, Analytics & XAI, and Training pages, the browser calls the Hugging Face Space API directly (bypassing PythonAnywhere's free-tier outbound allowlist and keeping heavy ML packages off PythonAnywhere), renders demand forecasts, safety stock buffers, and base64 **SHAP / LIME** charts, and POSTs the summary to Django (`/save_prediction/`) to store history and generate downloadable PDF reports (`/report/<id>/`).
3. **GitHub CI/CD ([`.github/workflows/ci_cd.yml`](.github/workflows/ci_cd.yml))** — runs Django system checks and tests on push/PR to `main` and optionally reloads PythonAnywhere via `PA_USERNAME` / `PA_API_TOKEN` secrets.

---

## Step 1: Push the Inference & XAI Space to Hugging Face (`Akhya/construction_cost`)

From your local machine (with `huggingface_hub` and `python-dotenv` installed):

```bash
pip install huggingface_hub python-dotenv
python scripts/push_to_hf.py --repo-id Akhya/construction_cost --token hf_YOUR_WRITE_TOKEN
```

This uploads [`hf_space/README.md`](hf_space/README.md) (`sdk: gradio`, `app_file: app.py`), [`hf_space/requirements.txt`](hf_space/requirements.txt), [`hf_space/app.py`](hf_space/app.py), [`hf_space/background_200.csv`](hf_space/background_200.csv), `media/best_material_stock_model.pkl`, `media/processed_dataset.csv`, and `media/training_metrics.csv`.

Wait ~2–3 minutes for the Space to build, then verify:
`https://akhya-construction-cost.hf.space/health`

---

## Step 2: Push Code to GitHub (`constructioncost95-create/construction_project_1`)

```bash
git init
git branch -M main
git remote add origin https://github.com/constructioncost95-create/construction_project_1.git
git status
git add .
git commit -m "Convert project to split MLOps architecture with SHAP and LIME XAI"
git push -u origin main
```

---

## Step 3: Deploy Lightweight Django on PythonAnywhere (`Construction1234`)

1. Open a **$ Bash** console in PythonAnywhere (account `Construction1234`) and clone/pull your GitHub repo:
   ```bash
   git clone https://github.com/constructioncost95-create/construction_project_1.git
   cd construction_project_1
   ```
   *(If already cloned, run `git pull origin main`.)*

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
   EOF
   ```

4. Initialize the database, admin user, and static files:
   ```bash
   python manage.py migrate
   ADMIN_PASSWORD="YourStrongAdminPassword" python create_admin.py
   python manage.py collectstatic --noinput
   ```

5. Configure the **Web** tab in PythonAnywhere:
   - **Source code**: `/home/Construction1234/construction_project_1`
   - **Python version**: `3.10`
   - **Virtualenv**: `/home/Construction1234/.virtualenvs/stockoptim-env`
   - **Static files**:
     - URL `/static/` -> `/home/Construction1234/construction_project_1/staticfiles`
     - URL `/media/` -> `/home/Construction1234/construction_project_1/media`
   - **WSGI configuration file** (`/var/www/construction1234_pythonanywhere_com_wsgi.py`):
     ```python
     import os
     import sys

     path = '/home/Construction1234/construction_project_1'
     if path not in sys.path:
         sys.path.insert(0, path)

     os.environ['DJANGO_SETTINGS_MODULE'] = 'Predictive_Model_to_Optimize_Material_Stock.settings'

     from django.core.wsgi import get_wsgi_application
     application = get_wsgi_application()
     ```
   - Click **Reload**.

6. **Configure UptimeRobot Monitoring**:
   - Monitor 1 (PythonAnywhere): `https://construction1234.pythonanywhere.com/health/` (every **5 minutes**).
   - Monitor 2 (Hugging Face Space): `https://akhya-construction-cost.hf.space/health` (every **5 minutes**, so the HF Space never goes to sleep).

---

## Local Development

```bash
pip install -r requirements.txt
python manage.py migrate
ADMIN_PASSWORD="LocalAdminPassword123!" python create_admin.py
python manage.py runserver
```

Open `http://127.0.0.1:8000/`.

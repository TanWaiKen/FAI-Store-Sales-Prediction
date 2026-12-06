# Store Sales Forecasting & MLOps Pipeline

This project forecasts daily grocery sales for 54 Favorita stores in Ecuador. It uses a CatBoost, XGBoost and LightGBM ensemble:

- **MLflow** tracks the experiments.
- **Optuna** tunes the hyperparameters.
- **AWS S3** stores the data and model artifacts.
- **AWS EC2** hosts the MLflow server and the model-serving endpoint.
- A **Streamlit** "what-if" dashboard lets you test promotion, oil-price and holiday scenarios.

**Team:** Tan Wai Ken, Samantha Tee Ker Xin, Lucius Wilbert Tjoa, Lim Jia Leong
**Timeline:** Dec 2025 – Feb 2026

---

## The problem

The data comes from the Kaggle competition [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting). It covers daily unit sales from 2013-01-01 to 2017-08-15 for every **store × product family** pair (54 stores × 33 families). It also includes promotions, the daily oil price, store metadata, transactions, and Ecuador's national, regional and local holidays. The goal is to predict sales for the next 16 days (2017-08-16 to 2017-08-31). The competition scores predictions with **RMSLE** (root mean squared logarithmic error).

Three things make it harder than a plain regression:

- Ecuador's economy depends on oil.
- Public-sector paydays fall on the 15th and the last day of each month.
- Holidays can be moved to another date ("transferred"), or offset by extra working days ("bridge" days).

## Approach

```
Kaggle CSVs ──► S3 raw/ ──► 01 preprocessing ──► S3 processed/ (pickles)
                                                  │
                         02 feature experiments ◄─┤   every run logged to
                         03 ensemble baseline   ◄─┤   MLflow (server on EC2,
                         04 Optuna-tuned models ◄─┘   artifacts on S3)
                                   │
                  MLflow model ──► mlflow models serve (EC2 :8080) ──► Streamlit dashboard
```

1. **Preprocessing** (`notebooks/01_data_preprocessing.ipynb`)
   - Drops each store/family's run of zero-sales days before its first sale, so the model doesn't learn store openings as real zero demand.
   - Builds calendar features with sin/cos encodings, a weekend flag and a public-payday flag.
   - Adds the daily oil price.
   - Adds store metadata.
   - Maps holidays by area: national holidays by date, regional ones by state, local ones by city. Transferred holidays and bridge days get their own labels.
   - Uses a time-based split. The first 80% of dates (up to 2016-10-27) is for training and the rest for validation.
   - Uses `log1p(sales)` as the target.
2. **Feature experiments** (`02_feature_experiments.ipynb`)
   - Eight LightGBM runs, each logged to MLflow, test one feature idea at a time (results below).
   - The forward-filled oil price, rolling oil averages and "days since store or family first sold" features made the score worse, so they were dropped.
   - The final models use 31 features.
3. **Models**
   - CatBoost, XGBoost and LightGBM, with GPU training enabled in each library.
   - Each model is first trained with hand-picked settings (`03_ensemble_baseline.ipynb`).
   - Then **Optuna** runs 20 trials per model (`04_final_tuned_ensemble.ipynb`). Each trial is logged as a nested MLflow run.
4. **Ensemble.** The final prediction is the plain average of the three tuned models, converted back to sales units.
5. **Serving and dashboard.** The logged model runs behind MLflow's `/invocations` REST API. The Streamlit app sends it the features for the scenario you choose.

## Results

These scores come from the notebook outputs and use the validation split above (2016-10-28 to 2017-08-15). Lower RMSLE is better.

**Model comparison** (`03`, `04`):

| Model | Val RMSLE | Val MAE |
|---|---|---|
| Ensemble baseline (average of 3 untuned models) | 0.597 | 103.6 |
| CatBoost, Optuna-tuned | **0.580** | 114.4 |
| XGBoost, Optuna-tuned | 0.604 | 100.4 |
| LightGBM, Optuna-tuned | 0.603 | **98.4** |
| **Final ensemble** (average of the 3 tuned models) | 0.587 | 99.7 |

No single model wins on both metrics. The tuned CatBoost model has the lowest RMSLE (the competition metric), and the tuned LightGBM model has the lowest MAE. The equal-weight ensemble comes second on both, so a weighted or stacked ensemble is the obvious next step.

**Feature experiments** (LightGBM, `02`):

| Run | Change | Val RMSLE |
|---|---|---|
| 01 | Raw sales target | 1.025 |
| 02 | `log1p` target | 0.612 |
| 03 | + sin/cos calendar encoding | 0.611 |
| 04 | + forward-filled oil price | 0.635 (dropped) |
| 05 | + rolling oil averages | 0.656 (dropped) |
| 06 | Revised holiday mapping | 0.612 |
| 07 | All holiday features | 0.605 |
| 08 | + days since store/family first sale | 0.675 (dropped) |

No Kaggle leaderboard score is recorded in this repository.

## Repository layout

```
notebooks/
  01_data_preprocessing.ipynb      cleaning, feature engineering, time split → S3
  02_feature_experiments.ipynb     LightGBM feature tests, each logged to MLflow
  03_ensemble_baseline.ipynb       CatBoost / XGBoost / LightGBM + average
  04_final_tuned_ensemble.ipynb    Optuna tuning (nested MLflow runs) + final ensemble
  archive/                         earlier versions (Kaggle-hosted and local-data runs)
src/training/
  train_lightgbm.py                command-line LightGBM training that logs to MLflow
  archive/                         earlier training script templates
app/                               Streamlit dashboard
  Home.py, utils.py, pages/        store profile · Forecaster · Analytics · Validation
  legacy_app.py                    first single-page version
models/catboost_tuned/             tuned CatBoost model in MLflow format (weights in Releases)
data/README.md                     how to get the Kaggle data
```

## How to run

You need Python 3.13. The project used 3.13.9. The pinned packages also install on Python 3.12, which is what the model-serving and dashboard steps below were last tested on.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then fill in your own values
```

### 1. Dashboard with the released model (no AWS needed)

1. Get `data/raw/stores.csv` from Kaggle (see [data/README.md](data/README.md)).
2. Download the model weights from the [`model-v1` release](https://github.com/TanWaiKen/FAI-Store-Sales-Prediction/releases/tag/model-v1):

   ```bash
   curl -L -o models/catboost_tuned/model.cb \
     https://github.com/TanWaiKen/FAI-Store-Sales-Prediction/releases/download/model-v1/model.cb
   ```

3. Serve the model:

   ```bash
   mlflow models serve -m models/catboost_tuned -p 8080 --env-manager local
   ```

4. In another terminal, start the dashboard:

   ```bash
   streamlit run app/Home.py
   ```

   The app calls `MODEL_API_URL`, which defaults to `http://localhost:8080/invocations`. The Validation page also needs `app/processed_data/X_val.pkl` and `y_val.pkl`. These are generated by notebook 01 and aren't committed (see [data/README.md](data/README.md)).

### 2. Full training pipeline

1. Upload the Kaggle CSVs to `s3://<your-bucket>/raw/`. Set `BUCKET` in each notebook's "S3 CONFIGURATION" cell, and put your AWS credentials in `.env`.
2. Start an MLflow tracking server that stores artifacts in S3, and set `MLFLOW_TRACKING_URI` in `.env`:

   ```bash
   mlflow server --host 0.0.0.0 --port 5000 --artifacts-destination s3://<your-bucket>/artifacts
   ```

3. Run the notebooks in order: `01` → `02` → `03` → `04`.
   - CatBoost, XGBoost and LightGBM are set to train on a GPU. On a CPU-only machine, remove `task_type="GPU"`, `device="cuda"` and `device="gpu"`.
   - Notebooks 03 and 04 load the logged models from fixed S3 artifact paths (`cb_s3_uri`, `xgb_s3_uri` and `lgb_s3_uri`). Change these to your own runs' model URIs.

## Services used and why

| Service | What it does in this project | Why this and not the obvious alternative |
|---|---|---|
| **MLflow** | Tracking server for the `FAI_Store_Sales` experiment. Logs parameters, RMSLE/MAE/sMAPE/MASE metrics, feature-importance plots and every model (runs 01–16, plus a nested run per Optuna trial). Its model format and `mlflow models serve` provide the REST endpoint the dashboard uses. | One open-source tool handles tracking, model packaging and serving, and the team can run it on its own server. Weights & Biases or Neptune would cover tracking, but they are hosted services with no built-in serving, so they'd need a separate model server. |
| **Optuna** | Tunes CatBoost, XGBoost and LightGBM with 20 trials each, minimising validation RMSE on `log1p(sales)`, which equals RMSLE. | It defines the search space in plain Python inside the objective function, and its default TPE sampler searches more efficiently than a grid or random search. Each trial easily becomes a nested MLflow run. scikit-learn's `GridSearchCV` doesn't fit, because the boosting libraries' own early stopping and data formats (CatBoost `Pool`) are needed. |
| **Streamlit** | Multi-page dashboard. **Forecaster** compares a promotion scenario with a zero-promotion baseline for up to 31 days, with oil-price and holiday controls. **Analytics** shows how inputs map to model features. **Validation** compares predicted and actual sales for any store and family. | It's pure Python, so the feature-building code from the notebooks can be reused directly. Flask with a JavaScript front end, or Dash, would need more front-end code for an internal what-if tool. |
| **AWS S3** (`ap-southeast-5`) | Holds the raw Kaggle CSVs (`raw/`) and the processed train/validation pickles (`processed/`), which pandas reads through `s3fs`. It is also MLflow's artifact store, where every logged model lives. | Every teammate and the EC2 server read the same copy of the data and models. Sharing files by hand or through Git doesn't work for pickles of hundreds of MB and a 157 MB model file. S3 is also the storage backend MLflow supports most directly. |
| **AWS EC2** | Hosts the MLflow tracking server (port 5000) and an MLflow model-serving endpoint (port 8080, `/invocations`) that the dashboard calls. | A single always-on virtual machine runs the open-source MLflow server and `mlflow models serve` exactly as they run locally. A managed option such as SageMaker endpoints or SageMaker's managed MLflow would add setup and per-endpoint cost for a student-scale project. |
| **Kaggle Notebooks** | Earlier versions of the experiment and ensemble notebooks ran on Kaggle's free GPUs (`notebooks/archive/*_kaggle.ipynb`). | Free GPU time for the first experiments, before the pipeline moved to S3 and MLflow. |

The AWS resources used during the project aren't part of this repository. All endpoints and credentials come from environment variables (see `.env.example`), so point them at your own resources.

## Acknowledgements

Data from Corporación Favorita via the Kaggle competition *Store Sales – Time Series Forecasting*.

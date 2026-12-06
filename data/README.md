# Data

The project uses the public Kaggle competition
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
(Corporación Favorita, Ecuador). Kaggle's competition rules don't allow
redistributing the data, so it isn't committed here.

## Download

1. Sign in to Kaggle and accept the competition rules on the competition page.
2. Set up the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) and run this from the repo root:

   ```bash
   kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
   unzip data/raw/store-sales-time-series-forecasting.zip -d data/raw
   ```

You should then have `train.csv`, `test.csv`, `stores.csv`, `oil.csv`,
`holidays_events.csv`, `transactions.csv` and `sample_submission.csv` in `data/raw/`.

## Where each part of the project reads data from

| Consumer | Location |
|---|---|
| `notebooks/01_data_preprocessing.ipynb` | reads `s3://<bucket>/raw/*.csv`, writes `s3://<bucket>/processed/{X_train,y_train,X_val,y_val,test}.pkl` |
| `notebooks/02`–`04` | read the processed pickles from `s3://<bucket>/processed/` |
| `notebooks/archive/data_preprocessing_local.ipynb` | an earlier version that reads the CSVs from a local folder (no AWS needed) |
| Streamlit dashboard | `data/raw/stores.csv` (or `STORES_CSV`), plus `app/processed_data/X_val.pkl` and `y_val.pkl` for the Validation page |

To use S3, upload the raw files to your own bucket and set `BUCKET` in each notebook's "S3 CONFIGURATION" cell:

```bash
aws s3 cp data/raw s3://<your-bucket>/raw --recursive --exclude "*.zip"
```

To rebuild the dashboard's validation files, run notebook 01 and copy them across:

```bash
aws s3 cp s3://<your-bucket>/processed/X_val.pkl app/processed_data/
aws s3 cp s3://<your-bucket>/processed/y_val.pkl app/processed_data/
```

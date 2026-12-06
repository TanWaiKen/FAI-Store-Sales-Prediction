# Models

`catboost_tuned/` is the tuned CatBoost regressor (MLflow run `13_CatBoost_Tuned`,
model id `m-005fa57fd1c0431ba8e9725f732c3be9`) in MLflow's model format. It
predicts `log1p(sales)` from the 31 features built in
`notebooks/01_data_preprocessing.ipynb`.

The weights file `model.cb` (about 97 MiB) is too large to keep in git, so it is
published as a GitHub Release asset. Download it into place:

```bash
curl -L -o models/catboost_tuned/model.cb \
  https://github.com/TanWaiKen/FAI-Store-Sales-Prediction/releases/download/model-v1/model.cb
```

Then serve it with the same REST API the dashboard calls:

```bash
mlflow models serve -m models/catboost_tuned -p 8080 --env-manager local
```

The XGBoost and LightGBM models in the final ensemble were logged to the
project's MLflow artifact store on S3 and aren't included here.

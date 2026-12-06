import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_log_error
import mlflow
import mlflow.lightgbm
import argparse

# --- CONFIGURATION ---
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("Store_Sales_LGBM_V1")

# S3 Bucket Location
BUCKET = "fai-store-sales-date" # Bucket name
DATA_PATH = f"s3://{BUCKET}/store-sales-data"

# Define Categorical Features
CATEGORICAL = [
    'store_nbr', 'family', 'month', 'day', 'day_of_week', 
    'quarter', 'store_city', 'store_state', 'store_type', 
    'store_cluster', 'holiday_type', 'holiday_locale'
]

def train(learning_rate, num_leaves, num_boost_round):
    print("Connecting to S3 to download data...")
    
    X_train = pd.read_pickle(f"{DATA_PATH}/X_train.pkl")
    y_train = pd.read_pickle(f"{DATA_PATH}/y_train.pkl")
    X_val = pd.read_pickle(f"{DATA_PATH}/X_val.pkl")
    y_val = pd.read_pickle(f"{DATA_PATH}/y_val.pkl")
    
    for col in CATEGORICAL:
        if col in X_train.columns:
            X_train[col] = X_train[col].astype('category')
            X_val[col] = X_val[col].astype('category')

    print("Applying Log1p Transformation...")
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)

    train_dataset = lgb.Dataset(X_train, label=y_train_log.values.ravel(), categorical_feature=CATEGORICAL)
    val_dataset = lgb.Dataset(X_val, label=y_val_log.values.ravel(), reference=train_dataset, categorical_feature=CATEGORICAL)

    # --- START MLFLOW RUN ---
    print("Starting Training...")
    with mlflow.start_run(run_name="LightGBM_Model"):

        # Define basic parameters (Regression + RMSE on Log Target = RMSLE)
        params = {
            'objective': 'regression',
            'metric': 'rmse',      # RMSE on log scale is RMSLE
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'seed': 42,
            'learning_rate': 0.05,
            'num_leaves': 31       # Standard default
        }

        # Train
        model = lgb.train(
            params,
            train_dataset,
            valid_sets=[val_dataset],
            valid_names=['valid'],
            num_boost_round=3000,
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(100)]
        )

        # Log Model
        print("Uploading model to S3...")  
        mlflow.lightgbm.log_model(model, "model")

        # 1. Validate the model
        y_pred_log = model.predict(X_val)
        y_pred = np.expm1(y_pred_log)
        y_pred = np.maximum(y_pred, 0) # Ensure no negative sales

        val_rmsle = np.sqrt(mean_squared_log_error(y_val, y_pred))
        print(f"Validation RMSLE: {val_rmsle:.5f}")

        mlflow.log_metric("rmsle", val_rmsle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--rounds", type=int, default=3000)
    
    args = parser.parse_args()
    
    train(args.lr, args.leaves, args.rounds)

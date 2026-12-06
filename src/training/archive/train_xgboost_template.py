import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_log_error
import mlflow
import mlflow.xgboost

# --- CONFIGURATION ---
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("Store_Sales_V1")

# Using pandas to read directly from S3
BUCKET = "fai-store-sales-date" 
DATA_PATH = f"s3://{BUCKET}/processed_data"

def train():
    print("⏳ Connecting to S3 to download data... (This might take a minute)")
    
    # Load data directly from S3
    X_train = pd.read_pickle(f"{DATA_PATH}/X_train.pkl")
    y_train = pd.read_pickle(f"{DATA_PATH}/y_train.pkl")
    X_val = pd.read_pickle(f"{DATA_PATH}/X_val.pkl")
    y_val = pd.read_pickle(f"{DATA_PATH}/y_val.pkl")
    
    print("✅ Data Loaded!")
    
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)

    # --- START MLFLOW RUN ---
    print("🚀 Starting Training...")
    with mlflow.start_run(run_name="My_First_Remote_Run"):
        
        # 1. Define Parameters
        params = {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "random_state": 42
        }
        
        mlflow.log_params(params)
        
        # 3. Train Model
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train_log)
        
        print("📤 Uploading model to S3...")
        mlflow.xgboost.log_model(model, "model")
        
        # 5. Evaluate & Log Metrics
        preds_log = model.predict(X_val)
        preds_real = np.expm1(preds_log) # Reverse log
        preds_real = np.maximum(preds_real, 0) # No negative sales
        
        rmsle = np.sqrt(mean_squared_log_error(y_val, preds_real))
        print(f"🎯 Validation RMSLE: {rmsle}")
        
        mlflow.log_metric("rmsle", rmsle)

if __name__ == "__main__":
    train()
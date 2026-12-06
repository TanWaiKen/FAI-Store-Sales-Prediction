import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_log_error
import mlflow
import mlflow.lightgbm
import argparse
import os
from dotenv import load_dotenv

# Load environment variables from .env file (folder-specific)
# This will override system environment variables if .env exists
load_dotenv()

# --- AWS CONFIGURATION ---
# Credentials are loaded from .env file or system environment variables
# Priority: .env file > system environment variables
AWS_ACCESS_KEY_ID = os.getenv('AWS_ACCESS_KEY_ID')
AWS_SECRET_ACCESS_KEY = os.getenv('AWS_SECRET_ACCESS_KEY')
AWS_REGION = os.getenv('AWS_REGION', 'ap-southeast-5')

if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
    print("Error: AWS credentials not found!")
    print("Please create a .env file with your AWS credentials")
    print("Create .env file with:")
    print("AWS_ACCESS_KEY_ID=your-team-access-key-id")
    print("AWS_SECRET_ACCESS_KEY=your-team-secret-access-key")
    print("AWS_REGION=ap-southeast-5")
    exit(1)

# Set environment variables for boto3/s3fs to use
os.environ['AWS_ACCESS_KEY_ID'] = AWS_ACCESS_KEY_ID
os.environ['AWS_SECRET_ACCESS_KEY'] = AWS_SECRET_ACCESS_KEY
os.environ['AWS_DEFAULT_REGION'] = AWS_REGION

# --- CONFIGURATION ---
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")  # MLflow server (hosted on EC2 during the project)
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("Store_Sales_LGBM_V1")

# S3 Bucket Location
BUCKET = "fai-store-sales-date" # Bucket name
DATA_PATH = os.getenv("S3_DATA_PATH", f"s3://{BUCKET}/store-sales-data")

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
    # Create descriptive run name based on hyperparameters
    run_name = f"LightGBM_lr{learning_rate}_leaves{num_leaves}_rounds{num_boost_round}"
    
    with mlflow.start_run(run_name=run_name):

        # Define basic parameters (Regression + RMSE on Log Target = RMSLE)
        params = {
            'objective': 'regression',
            'metric': 'rmse',      # RMSE on log scale is RMSLE
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'seed': 42,
            'learning_rate': learning_rate,
            'num_leaves': num_leaves
        }
        
        mlflow.log_params({
            'learning_rate': learning_rate,
            'num_leaves': num_leaves,
            'num_boost_round': num_boost_round
        })

        # Train
        model = lgb.train(
            params,
            train_dataset,
            valid_sets=[val_dataset],
            valid_names=['valid'],
            num_boost_round=num_boost_round,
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
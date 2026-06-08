# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — XGBoost Model Training
# MAGIC **Layer**: ML  
# MAGIC **Purpose**: Train XGBoost fraud classifier with MLflow tracking  
# MAGIC **Input**: `fraud_detection.silver.transactions_features`  
# MAGIC **Output**: MLflow experiment + registered model in Unity Catalog

# COMMAND ----------
import mlflow
import mlflow.xgboost
import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report
)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

catalog         = "fraud_detection"
silver_table    = f"{catalog}.silver.transactions_features"
model_name      = f"{catalog}.ml_results.fraud_detection_xgboost"
experiment_name = "/Shared/fraud_detection/xgboost_training"

mlflow.set_experiment(experiment_name)

# COMMAND ----------
# MAGIC %md ## 1. Load & Prepare Features

# COMMAND ----------
FEATURE_COLS = [
    "transaction_amount", "hour_of_day", "day_of_week",
    "is_weekend", "is_night", "txn_velocity_1h", "txn_velocity_24h",
    "amount_sum_1h", "amount_sum_24h", "amount_zscore",
    "geo_distance_km", "device_mismatch", "high_risk_merchant",
    # Encoded categoricals (added below)
    "transaction_type_enc", "merchant_category_enc", "device_type_enc",
]
TARGET = "is_fraud"

pdf = spark.table(silver_table).toPandas()
print(f"Loaded {len(pdf):,} rows  |  fraud: {pdf[TARGET].sum():,} ({pdf[TARGET].mean()*100:.2f}%)")

# COMMAND ----------
# MAGIC %md ## 2. Encode Categoricals

# COMMAND ----------
le_txn     = LabelEncoder()
le_merch   = LabelEncoder()
le_device  = LabelEncoder()

pdf["transaction_type_enc"]  = le_txn.fit_transform(pdf["transaction_type"])
pdf["merchant_category_enc"] = le_merch.fit_transform(pdf["merchant_category"])
pdf["device_type_enc"]       = le_device.fit_transform(pdf["device_type"])

X = pdf[FEATURE_COLS].fillna(0)
y = pdf[TARGET]

# COMMAND ----------
# MAGIC %md ## 3. Train / Test Split

# COMMAND ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"Train fraud: {y_train.sum():,}  |  Test fraud: {y_test.sum():,}")

# COMMAND ----------
# MAGIC %md ## 4. SMOTE Oversampling

# COMMAND ----------
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print(f"After SMOTE — train rows: {len(X_train_res):,}  |  fraud: {y_train_res.sum():,}")

# COMMAND ----------
# MAGIC %md ## 5. XGBoost Training with MLflow

# COMMAND ----------
params = {
    "n_estimators":       300,
    "max_depth":          6,
    "learning_rate":      0.05,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "scale_pos_weight":   1,            # SMOTE balanced, so weight = 1
    "eval_metric":        "aucpr",
    "use_label_encoder":  False,
    "random_state":       42,
    "n_jobs":             -1,
    "tree_method":        "hist",
}

with mlflow.start_run(run_name="xgboost_v1_smote") as run:
    mlflow.log_params(params)
    mlflow.log_param("smote_enabled", True)
    mlflow.log_param("feature_count", len(FEATURE_COLS))
    mlflow.log_param("train_size", len(X_train_res))
    mlflow.log_param("test_size",  len(X_test))

    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train_res, y_train_res,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    # --- Predictions ---
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    # --- Metrics ---
    precision  = precision_score(y_test, y_pred)
    recall     = recall_score(y_test, y_pred)
    f1         = f1_score(y_test, y_pred)
    roc_auc    = roc_auc_score(y_test, y_pred_prob)
    pr_auc     = average_precision_score(y_test, y_pred_prob)

    mlflow.log_metrics({
        "precision":   round(precision, 4),
        "recall":      round(recall,    4),
        "f1_score":    round(f1,        4),
        "roc_auc":     round(roc_auc,   4),
        "pr_auc":      round(pr_auc,    4),
    })

    print(f"\n{'='*50}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print(f"  PR-AUC    : {pr_auc:.4f}")
    print(f"{'='*50}\n")
    print(classification_report(y_test, y_pred, target_names=["Legit","Fraud"]))

    # --- Log model to UC registry ---
    mlflow.xgboost.log_model(
        model,
        artifact_path="model",
        registered_model_name=model_name,
        input_example=X_test.head(5),
    )

    RUN_ID = run.info.run_id
    print(f"✅ MLflow run_id: {RUN_ID}")
    print(f"✅ Model registered: {model_name}")

# COMMAND ----------
# Save run_id for downstream notebooks
dbutils.jobs.taskValues.set(key="run_id",    value=RUN_ID)
dbutils.jobs.taskValues.set(key="model_name", value=model_name)

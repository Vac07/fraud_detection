# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — SHAP Explainability
# MAGIC **Layer**: ML  
# MAGIC **Purpose**: Generate SHAP values per prediction; log summary plot to MLflow  
# MAGIC **Input**: Trained XGBoost model + silver features  
# MAGIC **Output**: `fraud_detection.ml_results.shap_values` Delta table

# COMMAND ----------
import mlflow
import mlflow.xgboost
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

catalog      = "fraud_detection"
model_name   = f"{catalog}.ml_results.fraud_detection_xgboost"
silver_table = f"{catalog}.silver.transactions_features"
output_table = f"{catalog}.ml_results.shap_values"

FEATURE_COLS = [
    "transaction_amount", "hour_of_day", "day_of_week",
    "is_weekend", "is_night", "txn_velocity_1h", "txn_velocity_24h",
    "amount_sum_1h", "amount_sum_24h", "amount_zscore",
    "geo_distance_km", "device_mismatch", "high_risk_merchant",
    "transaction_type_enc", "merchant_category_enc", "device_type_enc",
]

# COMMAND ----------
# MAGIC %md ## 1. Load Model from Registry

# COMMAND ----------
model_uri = f"models:/{model_name}/latest"
model     = mlflow.xgboost.load_model(model_uri)
print(f"✅ Loaded model: {model_uri}")

# COMMAND ----------
# MAGIC %md ## 2. Prepare Sample for SHAP (10k rows for performance)

# COMMAND ----------
pdf = spark.table(silver_table).toPandas()

le_txn   = LabelEncoder().fit(pdf["transaction_type"])
le_merch = LabelEncoder().fit(pdf["merchant_category"])
le_dev   = LabelEncoder().fit(pdf["device_type"])

pdf["transaction_type_enc"]  = le_txn.transform(pdf["transaction_type"])
pdf["merchant_category_enc"] = le_merch.transform(pdf["merchant_category"])
pdf["device_type_enc"]       = le_dev.transform(pdf["device_type"])

X = pdf[FEATURE_COLS].fillna(0)

# Sample 10k for SHAP computation (full dataset would be very slow)
sample_idx = pdf.sample(n=min(10_000, len(pdf)), random_state=42).index
X_sample   = X.loc[sample_idx]
txn_ids    = pdf.loc[sample_idx, "transaction_id"].values

print(f"SHAP sample: {len(X_sample):,} rows")

# COMMAND ----------
# MAGIC %md ## 3. Compute SHAP Values

# COMMAND ----------
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)   # shape: (n_samples, n_features)

print(f"SHAP values shape: {shap_values.shape}")

# COMMAND ----------
# MAGIC %md ## 4. SHAP Summary Plot → MLflow

# COMMAND ----------
with mlflow.start_run(run_name="shap_analysis", nested=True):
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values, X_sample, feature_names=FEATURE_COLS,
                      plot_type="bar", show=False)
    plt.title("SHAP Feature Importance — Fraud Detection")
    plt.tight_layout()
    mlflow.log_figure(fig, "shap_summary_bar.png")
    plt.show()

    fig2, ax2 = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=FEATURE_COLS, show=False)
    plt.title("SHAP Beeswarm — Fraud Detection")
    plt.tight_layout()
    mlflow.log_figure(fig2, "shap_beeswarm.png")
    plt.show()

    # Top-5 features by mean |SHAP|
    mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=FEATURE_COLS)
    top5 = mean_abs_shap.sort_values(ascending=False).head(5)
    print("\nTop 5 features by mean |SHAP|:")
    for feat, val in top5.items():
        print(f"  {feat:<35} {val:.4f}")
    mlflow.log_dict(top5.to_dict(), "top5_shap_features.json")

# COMMAND ----------
# MAGIC %md ## 5. Save SHAP Values as Delta Table

# COMMAND ----------
shap_df = pd.DataFrame(shap_values, columns=[f"shap_{c}" for c in FEATURE_COLS])
shap_df["transaction_id"]   = txn_ids
shap_df["shap_base_value"]  = explainer.expected_value
shap_df["shap_sum"]         = shap_values.sum(axis=1)

sdf = spark.createDataFrame(shap_df)
(sdf.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(output_table))

print(f"✅ SHAP values written → {output_table}")

# COMMAND ----------
display(spark.sql(f"""
    SELECT transaction_id,
           ROUND(shap_transaction_amount, 4)   AS shap_amount,
           ROUND(shap_txn_velocity_1h,    4)   AS shap_vel_1h,
           ROUND(shap_geo_distance_km,    4)   AS shap_geo_km,
           ROUND(shap_high_risk_merchant, 4)   AS shap_high_risk,
           ROUND(shap_sum,                4)   AS shap_total
    FROM {output_table}
    ORDER BY shap_sum DESC
    LIMIT 10
"""))

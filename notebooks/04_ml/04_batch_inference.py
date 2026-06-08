# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Batch Inference
# MAGIC **Layer**: ML  
# MAGIC **Purpose**: Score all silver transactions; write predictions to ml_results  
# MAGIC **Input**: `fraud_detection.silver.transactions_features` + registered model  
# MAGIC **Output**: `fraud_detection.ml_results.fraud_predictions`

# COMMAND ----------
import mlflow
import mlflow.pyfunc
import pandas as pd
import numpy as np
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from sklearn.preprocessing import LabelEncoder

catalog      = "fraud_detection"
model_name   = f"{catalog}.ml_results.fraud_detection_xgboost"
silver_table = f"{catalog}.silver.transactions_features"
output_table = f"{catalog}.ml_results.fraud_predictions"
SCORE_THRESHOLD = 0.5

FEATURE_COLS = [
    "transaction_amount", "hour_of_day", "day_of_week",
    "is_weekend", "is_night", "txn_velocity_1h", "txn_velocity_24h",
    "amount_sum_1h", "amount_sum_24h", "amount_zscore",
    "geo_distance_km", "device_mismatch", "high_risk_merchant",
    "transaction_type_enc", "merchant_category_enc", "device_type_enc",
]

# COMMAND ----------
# MAGIC %md ## 1. Load Model as Spark UDF

# COMMAND ----------
model_uri = f"models:/{model_name}/latest"
predict_udf = mlflow.pyfunc.spark_udf(
    spark, model_uri=model_uri, result_type=DoubleType()
)
print(f"✅ Model loaded as Spark UDF: {model_uri}")

# COMMAND ----------
# MAGIC %md ## 2. Encode Categoricals (broadcast encoders)

# COMMAND ----------
# Fit encoders on full dataset, then use in pandas UDF
pdf_all = spark.table(silver_table).toPandas()

le_txn   = LabelEncoder().fit(pdf_all["transaction_type"])
le_merch = LabelEncoder().fit(pdf_all["merchant_category"])
le_dev   = LabelEncoder().fit(pdf_all["device_type"])

# Encode and write back to a temp view
pdf_all["transaction_type_enc"]  = le_txn.transform(pdf_all["transaction_type"])
pdf_all["merchant_category_enc"] = le_merch.transform(pdf_all["merchant_category"])
pdf_all["device_type_enc"]       = le_dev.transform(pdf_all["device_type"])

sdf_encoded = spark.createDataFrame(pdf_all)
sdf_encoded.createOrReplaceTempView("silver_encoded")

# COMMAND ----------
# MAGIC %md ## 3. Score All Transactions

# COMMAND ----------
sdf_scored = (
    sdf_encoded
    .withColumn("fraud_score",
                predict_udf(*[F.col(c) for c in FEATURE_COLS]))
    .withColumn("fraud_predicted",
                (F.col("fraud_score") >= SCORE_THRESHOLD).cast("int"))
    .withColumn("risk_tier",
                F.when(F.col("fraud_score") >= 0.9,  "CRITICAL")
                 .when(F.col("fraud_score") >= 0.7,  "HIGH")
                 .when(F.col("fraud_score") >= 0.5,  "MEDIUM")
                 .otherwise("LOW"))
    .withColumn("scored_at", F.current_timestamp())
    .select(
        "transaction_id", "user_id", "transaction_amount",
        "transaction_type", "merchant_category",
        "transaction_timestamp", "is_fraud",
        "fraud_score", "fraud_predicted", "risk_tier", "scored_at"
    )
)

# COMMAND ----------
# MAGIC %md ## 4. Write Predictions

# COMMAND ----------
(sdf_scored.write
           .format("delta")
           .mode("overwrite")
           .option("overwriteSchema", "true")
           .saveAsTable(output_table))

total    = sdf_scored.count()
flagged  = sdf_scored.filter(F.col("fraud_predicted") == 1).count()
critical = sdf_scored.filter(F.col("risk_tier") == "CRITICAL").count()

print(f"✅ Predictions written → {output_table}")
print(f"   Total scored   : {total:,}")
print(f"   Fraud flagged  : {flagged:,}  ({flagged/total*100:.2f}%)")
print(f"   Critical alerts: {critical:,}")

# COMMAND ----------
display(spark.sql(f"""
    SELECT risk_tier,
           COUNT(*)                             AS count,
           ROUND(AVG(fraud_score), 4)           AS avg_score,
           SUM(CASE WHEN is_fraud=1 THEN 1 END) AS true_positives
    FROM {output_table}
    GROUP BY risk_tier
    ORDER BY avg_score DESC
"""))

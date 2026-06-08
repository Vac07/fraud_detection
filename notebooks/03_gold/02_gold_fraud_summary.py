# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Gold Fraud Summary (High-Risk Profiles)
# MAGIC **Layer**: Gold  
# MAGIC **Purpose**: Score users and merchants by risk; build high-risk watchlists  
# MAGIC **Input**: `fraud_detection.silver.transactions_features`  
# MAGIC **Output**: `gold.high_risk_users`, `gold.merchant_risk_scores`

# COMMAND ----------
from pyspark.sql import functions as F
from pyspark.sql.window import Window

catalog      = "fraud_detection"
silver_table = f"{catalog}.silver.transactions_features"

# COMMAND ----------
df = spark.table(silver_table)

# COMMAND ----------
# MAGIC %md ## 1. High-Risk Users (≥2 confirmed fraud transactions)

# COMMAND ----------
high_risk_users = (
    df.groupBy("user_id")
      .agg(
          F.count("transaction_id").alias("total_txns"),
          F.sum("is_fraud").alias("fraud_txn_count"),
          F.round(F.sum("is_fraud") * 100.0 / F.count("transaction_id"), 3).alias("user_fraud_rate_pct"),
          F.round(F.avg("transaction_amount"), 2).alias("avg_txn_amount"),
          F.max("transaction_timestamp").alias("last_txn_ts"),
          F.sum("high_risk_merchant").alias("high_risk_merchant_txns"),
          F.round(F.avg("geo_distance_km"), 2).alias("avg_geo_distance_km")
      )
      .filter(F.col("fraud_txn_count") >= 2)
      .withColumn("risk_tier",
          F.when(F.col("fraud_txn_count") >= 10, "CRITICAL")
           .when(F.col("fraud_txn_count") >= 5,  "HIGH")
           .otherwise("MEDIUM"))
      .orderBy(F.desc("fraud_txn_count"))
)

(high_risk_users.write
                .format("delta")
                .mode("overwrite")
                .option("overwriteSchema", "true")
                .saveAsTable(f"{catalog}.gold.high_risk_users"))

print(f"✅ gold.high_risk_users: {high_risk_users.count():,} users flagged")
display(high_risk_users.limit(10))

# COMMAND ----------
# MAGIC %md ## 2. Merchant Risk Scores

# COMMAND ----------
merchant_risk = (
    df.groupBy("merchant_id", "merchant_category")
      .agg(
          F.count("transaction_id").alias("total_txns"),
          F.sum("is_fraud").alias("fraud_count"),
          F.round(F.sum("is_fraud") * 100.0 / F.count("transaction_id"), 4).alias("fraud_rate_pct"),
          F.round(F.sum("transaction_amount"), 2).alias("total_volume"),
          F.countDistinct("user_id").alias("unique_users")
      )
      .withColumn("risk_score",
          F.round(
              F.col("fraud_rate_pct") * 0.6 +
              F.log1p(F.col("fraud_count")) * 0.4,
          3))
      .withColumn("risk_tier",
          F.when(F.col("fraud_rate_pct") >= 5.0,  "CRITICAL")
           .when(F.col("fraud_rate_pct") >= 2.0,  "HIGH")
           .when(F.col("fraud_rate_pct") >= 0.5,  "MEDIUM")
           .otherwise("LOW"))
      .orderBy(F.desc("risk_score"))
)

(merchant_risk.write
              .format("delta")
              .mode("overwrite")
              .option("overwriteSchema", "true")
              .saveAsTable(f"{catalog}.gold.merchant_risk_scores"))

print(f"✅ gold.merchant_risk_scores: {merchant_risk.count():,} merchants scored")
display(merchant_risk.filter(F.col("risk_tier").isin(["CRITICAL","HIGH"])).limit(10))

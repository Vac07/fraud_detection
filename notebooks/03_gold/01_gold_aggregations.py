# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Gold Aggregations
# MAGIC **Layer**: Gold  
# MAGIC **Purpose**: Build business-ready aggregation tables for dashboards  
# MAGIC **Input**: `fraud_detection.silver.transactions_features`  
# MAGIC **Output**: Multiple `fraud_detection.gold.*` tables

# COMMAND ----------
from pyspark.sql import functions as F

catalog      = "fraud_detection"
silver_table = f"{catalog}.silver.transactions_features"

# COMMAND ----------
df = spark.table(silver_table)
print(f"Silver rows: {df.count():,}")

# COMMAND ----------
# MAGIC %md ## 1. Fraud by Transaction Type

# COMMAND ----------
fraud_by_type = (
    df.groupBy("transaction_type")
      .agg(
          F.count("transaction_id").alias("total_txns"),
          F.sum("is_fraud").alias("fraud_count"),
          F.round(F.sum("is_fraud") * 100.0 / F.count("transaction_id"), 4).alias("fraud_rate_pct"),
          F.round(F.avg("transaction_amount"), 2).alias("avg_amount"),
          F.round(F.sum("transaction_amount"), 2).alias("total_volume")
      )
      .orderBy(F.desc("fraud_count"))
)

(fraud_by_type.write
              .format("delta")
              .mode("overwrite")
              .option("overwriteSchema", "true")
              .saveAsTable(f"{catalog}.gold.fraud_by_category"))
print(f"✅ gold.fraud_by_category written")
display(fraud_by_type)

# COMMAND ----------
# MAGIC %md ## 2. Fraud by Hour (24h Trend)

# COMMAND ----------
fraud_by_hour = (
    df.groupBy("hour_of_day")
      .agg(
          F.count("transaction_id").alias("total_txns"),
          F.sum("is_fraud").alias("fraud_count"),
          F.round(F.sum("is_fraud") * 100.0 / F.count("transaction_id"), 4).alias("fraud_rate_pct"),
          F.round(F.avg("transaction_amount"), 2).alias("avg_amount")
      )
      .orderBy("hour_of_day")
)

(fraud_by_hour.write
              .format("delta")
              .mode("overwrite")
              .option("overwriteSchema", "true")
              .saveAsTable(f"{catalog}.gold.fraud_by_hour"))
print(f"✅ gold.fraud_by_hour written")
display(fraud_by_hour)

# COMMAND ----------
# MAGIC %md ## 3. Fraud by Merchant Category

# COMMAND ----------
fraud_by_merchant_cat = (
    df.groupBy("merchant_category")
      .agg(
          F.count("transaction_id").alias("total_txns"),
          F.sum("is_fraud").alias("fraud_count"),
          F.round(F.sum("is_fraud") * 100.0 / F.count("transaction_id"), 4).alias("fraud_rate_pct"),
          F.round(F.sum("transaction_amount"), 2).alias("total_volume")
      )
      .orderBy(F.desc("fraud_rate_pct"))
)

(fraud_by_merchant_cat.write
                      .format("delta")
                      .mode("overwrite")
                      .option("overwriteSchema", "true")
                      .saveAsTable(f"{catalog}.gold.fraud_by_merchant_category"))
print(f"✅ gold.fraud_by_merchant_category written")

# COMMAND ----------
# MAGIC %md ## 4. Daily Summary (KPI feed)

# COMMAND ----------
daily_summary = (
    df.withColumn("txn_date", F.to_date("transaction_timestamp"))
      .groupBy("txn_date")
      .agg(
          F.count("transaction_id").alias("total_txns"),
          F.sum("is_fraud").alias("fraud_count"),
          F.round(F.sum("is_fraud") * 100.0 / F.count("transaction_id"), 4).alias("fraud_rate_pct"),
          F.round(F.sum("transaction_amount"), 2).alias("total_volume"),
          F.countDistinct("user_id").alias("unique_users"),
          F.countDistinct("merchant_id").alias("unique_merchants")
      )
      .orderBy(F.desc("txn_date"))
)

(daily_summary.write
              .format("delta")
              .mode("overwrite")
              .option("overwriteSchema", "true")
              .saveAsTable(f"{catalog}.gold.daily_summary"))
print(f"✅ gold.daily_summary written")
display(daily_summary.limit(7))

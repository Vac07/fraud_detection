# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Silver Cleaning
# MAGIC **Layer**: Silver  
# MAGIC **Purpose**: Deduplicate, cast types, handle nulls, validate business rules  
# MAGIC **Input**: `fraud_detection.bronze.raw_transactions`  
# MAGIC **Output**: `fraud_detection.silver.transactions_clean`

# COMMAND ----------
from pyspark.sql import functions as F
from pyspark.sql.window import Window

catalog       = "fraud_detection"
input_table   = f"{catalog}.bronze.raw_transactions"
output_table  = f"{catalog}.silver.transactions_clean"

# COMMAND ----------
# MAGIC %md ## 1. Load Bronze

# COMMAND ----------
df = spark.table(input_table)
raw_count = df.count()
print(f"Bronze records: {raw_count:,}")

# COMMAND ----------
# MAGIC %md ## 2. Deduplication

# COMMAND ----------
# Keep the latest ingestion of each transaction_id
w = Window.partitionBy("transaction_id").orderBy(F.desc("_ingestion_timestamp"))
df_dedup = (
    df.withColumn("_row_num", F.row_number().over(w))
      .filter(F.col("_row_num") == 1)
      .drop("_row_num")
)
dedup_count = df_dedup.count()
print(f"After dedup: {dedup_count:,}  (removed {raw_count - dedup_count:,} duplicates)")

# COMMAND ----------
# MAGIC %md ## 3. Null Handling

# COMMAND ----------
# Median imputation for transaction_amount
amount_median = df_dedup.approxQuantile("transaction_amount", [0.5], 0.001)[0]

# Mode for device_type
device_mode = (
    df_dedup.groupBy("device_type").count()
            .orderBy(F.desc("count"))
            .first()["device_type"]
)

df_clean = (
    df_dedup
        # Fill nulls
        .fillna({"transaction_amount": amount_median,
                 "device_type":        device_mode})
        # Drop rows with no geo at all (cannot be used in geo features)
        .filter(F.col("user_location_lat").isNotNull() &
                F.col("user_location_lon").isNotNull())
        # Clamp negative amounts
        .withColumn("transaction_amount",
                    F.when(F.col("transaction_amount") < 0, amount_median)
                     .otherwise(F.col("transaction_amount")))
)

# COMMAND ----------
# MAGIC %md ## 4. Type Casting & Standardisation

# COMMAND ----------
df_clean = (
    df_clean
        .withColumn("transaction_type",   F.lower(F.trim(F.col("transaction_type"))))
        .withColumn("merchant_category",  F.lower(F.trim(F.col("merchant_category"))))
        .withColumn("device_type",        F.lower(F.trim(F.col("device_type"))))
        .withColumn("transaction_amount", F.round("transaction_amount", 2))
        # Normalised timestamp to UTC
        .withColumn("transaction_timestamp",
                    F.to_utc_timestamp("transaction_timestamp", "UTC"))
)

# COMMAND ----------
# MAGIC %md ## 5. Business Rule Validation

# COMMAND ----------
VALID_TXN_TYPES  = {"card_not_present", "wire_transfer", "atm_withdrawal", "pos_terminal"}
VALID_DEVICES    = {"mobile", "web", "atm", "pos_device"}

df_valid = (
    df_clean
        .filter(F.col("transaction_type").isin(VALID_TXN_TYPES))
        .filter(F.col("device_type").isin(VALID_DEVICES))
        .filter(F.col("transaction_amount").between(1, 10_000_000))
)

valid_count = df_valid.count()
print(f"After validation: {valid_count:,}  (removed {dedup_count - valid_count:,} invalid rows)")

# COMMAND ----------
# MAGIC %md ## 6. Write Silver Clean Table

# COMMAND ----------
(df_valid.write
         .format("delta")
         .mode("overwrite")
         .option("overwriteSchema", "true")
         .saveAsTable(output_table))

print(f"✅ Wrote {valid_count:,} rows → {output_table}")

# COMMAND ----------
display(spark.sql(f"""
    SELECT
        transaction_type,
        COUNT(*)                              AS count,
        ROUND(AVG(transaction_amount), 2)     AS avg_amount,
        SUM(is_fraud)                         AS fraud_count
    FROM {output_table}
    GROUP BY transaction_type
    ORDER BY count DESC
"""))

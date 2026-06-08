# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Bronze Ingestion (Auto Loader)
# MAGIC **Layer**: Bronze  
# MAGIC **Purpose**: Ingest raw transaction files into Delta using Auto Loader (incremental)  
# MAGIC **Input**: `/Volumes/fraud_detection/bronze/raw_data/`  
# MAGIC **Output**: `fraud_detection.bronze.raw_transactions`

# COMMAND ----------
from pyspark.sql.functions import current_timestamp, input_file_name, lit, col
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, IntegerType, TimestampType
)

catalog       = "fraud_detection"
bronze_schema = "bronze"
raw_data_path = f"/Volumes/{catalog}/{bronze_schema}/raw_data/"
checkpoint_path = f"/Volumes/{catalog}/{bronze_schema}/checkpoints/raw_transactions/"
output_table  = f"{catalog}.{bronze_schema}.raw_transactions"

# COMMAND ----------
# MAGIC %md ## Schema Definition

# COMMAND ----------
raw_schema = StructType([
    StructField("transaction_id",        StringType(),    False),
    StructField("user_id",               StringType(),    False),
    StructField("transaction_amount",    DoubleType(),    True),
    StructField("transaction_type",      StringType(),    False),
    StructField("merchant_id",           StringType(),    False),
    StructField("merchant_category",     StringType(),    False),
    StructField("transaction_timestamp", TimestampType(), False),
    StructField("user_location_lat",     DoubleType(),    True),
    StructField("user_location_lon",     DoubleType(),    True),
    StructField("device_type",           StringType(),    False),
    StructField("ip_address",            StringType(),    True),
    StructField("is_fraud",              IntegerType(),   False),
])

# COMMAND ----------
# MAGIC %md ## Auto Loader Stream

# COMMAND ----------
df_stream = (
    spark.readStream
        .format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("cloudFiles.schemaLocation", checkpoint_path + "schema/")
        .option("cloudFiles.inferColumnTypes", "false")
        .option("header", "true")
        .schema(raw_schema)
        .load(raw_data_path)
        .withColumn("_ingestion_timestamp", current_timestamp())
        .withColumn("_source_file", input_file_name())
)

# COMMAND ----------
# MAGIC %md ## Write Stream to Delta

# COMMAND ----------
query = (
    df_stream.writeStream
        .format("delta")
        .outputMode("append")
        .option("checkpointLocation", checkpoint_path)
        .option("mergeSchema", "true")
        .trigger(availableNow=True)          # batch-style trigger for pipeline jobs
        .toTable(output_table)
)

query.awaitTermination()
print(f"✅ Auto Loader ingestion complete → {output_table}")

# COMMAND ----------
# MAGIC %md ## Validation

# COMMAND ----------
display(spark.sql(f"""
    SELECT
        DATE(transaction_timestamp)         AS txn_date,
        COUNT(*)                            AS records,
        SUM(is_fraud)                       AS fraud_count,
        COUNT(DISTINCT _source_file)        AS source_files
    FROM {output_table}
    GROUP BY txn_date
    ORDER BY txn_date DESC
    LIMIT 10
"""))

# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Generate Raw Fraud Transaction Dataset
# MAGIC **Layer**: Bronze  
# MAGIC **Purpose**: Synthesize 200,000 realistic fraud transaction records and write to Delta + CSV  
# MAGIC **Output**: `fraud_detection.bronze.raw_transactions`

# COMMAND ----------
# MAGIC %md ## 0. Setup — Catalog & Schema

# COMMAND ----------
catalog = "fraud_detection"
bronze_schema = "bronze"
silver_schema = "silver"
gold_schema = "gold"
ml_schema = "ml_results"

spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{bronze_schema}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{silver_schema}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{gold_schema}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{ml_schema}")
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {bronze_schema}")

print(f"✅ Catalog '{catalog}' and schemas ready.")

# COMMAND ----------
# MAGIC %md ## 1. Imports & Config

# COMMAND ----------
import random
import uuid
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    IntegerType, TimestampType
)

spark = SparkSession.builder.getOrCreate()

TOTAL_RECORDS   = 200_000
FRAUD_RATE      = 0.0064          # ~0.64% fraud
SEED            = 42
OUTPUT_TABLE    = f"{catalog}.{bronze_schema}.raw_transactions"
OUTPUT_CSV_PATH = f"/Volumes/{catalog}/{bronze_schema}/raw_data/transactions.csv"

random.seed(SEED)
np.random.seed(SEED)

print(f"Generating {TOTAL_RECORDS:,} records  |  fraud rate ≈ {FRAUD_RATE*100:.2f}%")

# COMMAND ----------
# MAGIC %md ## 2. Reference Data

# COMMAND ----------
TRANSACTION_TYPES   = ["card_not_present", "wire_transfer", "atm_withdrawal", "pos_terminal"]
TYPE_WEIGHTS        = [0.42, 0.28, 0.18, 0.12]
DEVICE_TYPES        = ["mobile", "web", "atm", "pos_device"]
MERCHANT_CATEGORIES = ["retail", "travel", "food_beverage", "electronics",
                        "gambling", "cryptocurrency", "luxury_goods", "utilities"]
HIGH_RISK_MCC       = {"gambling", "cryptocurrency", "luxury_goods"}

# India-centric geo bounding box
GEO_BOUNDS = {"lat_min": 8.4, "lat_max": 37.6,
               "lon_min": 68.7, "lon_max": 97.4}

NUM_USERS     = 15_000
NUM_MERCHANTS = 3_000

user_ids     = [f"USR_{str(uuid.uuid4())[:8].upper()}" for _ in range(NUM_USERS)]
merchant_ids = [f"MRC_{str(uuid.uuid4())[:8].upper()}" for _ in range(NUM_MERCHANTS)]

# Assign a "home" location per user (used later for geo_distance feature)
user_home_lat = {u: round(random.uniform(GEO_BOUNDS["lat_min"], GEO_BOUNDS["lat_max"]), 6) for u in user_ids}
user_home_lon = {u: round(random.uniform(GEO_BOUNDS["lon_min"], GEO_BOUNDS["lon_max"]), 6) for u in user_ids}

# COMMAND ----------
# MAGIC %md ## 3. Generation Logic

# COMMAND ----------
def generate_transaction(is_fraud: bool) -> dict:
    user_id        = random.choice(user_ids)
    txn_type       = random.choices(TRANSACTION_TYPES, weights=TYPE_WEIGHTS, k=1)[0]
    merchant_id    = random.choice(merchant_ids)
    merchant_cat   = random.choice(MERCHANT_CATEGORIES)
    device_type    = random.choice(DEVICE_TYPES)

    # Fraud transactions: larger amounts, unusual hours, geo-distant
    if is_fraud:
        amount      = round(random.uniform(5_000, 200_000), 2)
        hour        = random.choice([0, 1, 2, 3, 22, 23])     # unusual hours
        lat_offset  = random.uniform(5, 20)
        lon_offset  = random.uniform(5, 20)
        merchant_cat = random.choice(list(HIGH_RISK_MCC))
    else:
        amount      = round(np.random.lognormal(mean=7.5, sigma=1.2), 2)  # ₹1–50k typical
        hour        = random.choices(range(24), weights=[
            1,1,1,1,1,2,3,5,7,8,8,8,8,8,8,8,7,6,5,4,3,2,2,1], k=1)[0]
        lat_offset  = random.uniform(0, 1)
        lon_offset  = random.uniform(0, 1)

    days_ago = random.randint(0, 89)
    ts = datetime.utcnow() - timedelta(days=days_ago, hours=hour,
                                        minutes=random.randint(0, 59),
                                        seconds=random.randint(0, 59))
    lat = round(min(max(user_home_lat[user_id] + lat_offset, GEO_BOUNDS["lat_min"]),
                    GEO_BOUNDS["lat_max"]), 6)
    lon = round(min(max(user_home_lon[user_id] + lon_offset, GEO_BOUNDS["lon_min"]),
                    GEO_BOUNDS["lon_max"]), 6)

    # Introduce ~3% nulls on non-key fields (realistic data quality issues)
    return {
        "transaction_id":        str(uuid.uuid4()),
        "user_id":               user_id,
        "transaction_amount":    amount if random.random() > 0.01 else None,
        "transaction_type":      txn_type,
        "merchant_id":           merchant_id,
        "merchant_category":     merchant_cat,
        "transaction_timestamp": ts,
        "user_location_lat":     lat if random.random() > 0.02 else None,
        "user_location_lon":     lon if random.random() > 0.02 else None,
        "device_type":           device_type,
        "ip_address":            f"{random.randint(1,254)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}",
        "is_fraud":              int(is_fraud),
    }

# COMMAND ----------
n_fraud    = int(TOTAL_RECORDS * FRAUD_RATE)
n_legit    = TOTAL_RECORDS - n_fraud

print(f"Generating {n_legit:,} legitimate + {n_fraud:,} fraud records...")

records = (
    [generate_transaction(is_fraud=False) for _ in range(n_legit)]
    + [generate_transaction(is_fraud=True)  for _ in range(n_fraud)]
)
random.shuffle(records)

pdf = pd.DataFrame(records)
print(f"Generated DataFrame: {pdf.shape}")
print(pdf["is_fraud"].value_counts())

# COMMAND ----------
# MAGIC %md ## 4. Define Schema & Write to Delta

# COMMAND ----------
schema = StructType([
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

sdf = spark.createDataFrame(pdf, schema=schema)
sdf = sdf.withColumn("_ingestion_timestamp", current_timestamp()) \
         .withColumn("_source_file", lit("synthetic_generator_v1"))

(sdf.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(OUTPUT_TABLE))

print(f"✅ Wrote {sdf.count():,} rows → {OUTPUT_TABLE}")

# COMMAND ----------
# MAGIC %md ## 5. Quick Validation

# COMMAND ----------
display(spark.sql(f"""
    SELECT
        is_fraud,
        COUNT(*)                                    AS record_count,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 3) AS pct,
        ROUND(AVG(transaction_amount), 2)           AS avg_amount,
        ROUND(MIN(transaction_amount), 2)           AS min_amount,
        ROUND(MAX(transaction_amount), 2)           AS max_amount
    FROM {OUTPUT_TABLE}
    GROUP BY is_fraud
    ORDER BY is_fraud
"""))

# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Silver Feature Engineering
# MAGIC **Layer**: Silver  
# MAGIC **Purpose**: Create ML-ready features: velocity, geo-distance, time, device-mismatch  
# MAGIC **Input**: `fraud_detection.silver.transactions_clean`  
# MAGIC **Output**: `fraud_detection.silver.transactions_features`

# COMMAND ----------
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import math

catalog      = "fraud_detection"
input_table  = f"{catalog}.silver.transactions_clean"
output_table = f"{catalog}.silver.transactions_features"

HIGH_RISK_MCC = ["gambling", "cryptocurrency", "luxury_goods"]

# COMMAND ----------
df = spark.table(input_table)
print(f"Input rows: {df.count():,}")

# COMMAND ----------
# MAGIC %md ## 1. Time Features

# COMMAND ----------
df = (
    df
    .withColumn("hour_of_day",  F.hour("transaction_timestamp"))
    .withColumn("day_of_week",  F.dayofweek("transaction_timestamp"))
    .withColumn("is_weekend",   (F.dayofweek("transaction_timestamp").isin([1, 7])).cast("int"))
    .withColumn("is_night",     (F.hour("transaction_timestamp").between(0, 5)).cast("int"))
    .withColumn("txn_unix_ts",  F.unix_timestamp("transaction_timestamp"))
)

# COMMAND ----------
# MAGIC %md ## 2. Transaction Velocity (1h, 24h per user)

# COMMAND ----------
w_1h = (Window.partitionBy("user_id")
               .orderBy("txn_unix_ts")
               .rangeBetween(-3600, -1))           # 1 hour lookback

w_24h = (Window.partitionBy("user_id")
                .orderBy("txn_unix_ts")
                .rangeBetween(-86400, -1))          # 24 hour lookback

df = (
    df
    .withColumn("txn_velocity_1h",   F.count("transaction_id").over(w_1h))
    .withColumn("txn_velocity_24h",  F.count("transaction_id").over(w_24h))
    .withColumn("amount_sum_1h",     F.sum("transaction_amount").over(w_1h))
    .withColumn("amount_sum_24h",    F.sum("transaction_amount").over(w_24h))
)

# COMMAND ----------
# MAGIC %md ## 3. Amount Z-Score (30-day rolling per user)

# COMMAND ----------
w_30d = (Window.partitionBy("user_id")
                .orderBy("txn_unix_ts")
                .rangeBetween(-30 * 86400, -1))

df = (
    df
    .withColumn("_rolling_mean", F.avg("transaction_amount").over(w_30d))
    .withColumn("_rolling_std",  F.stddev("transaction_amount").over(w_30d))
    .withColumn("amount_zscore",
                F.when(F.col("_rolling_std") > 0,
                       (F.col("transaction_amount") - F.col("_rolling_mean")) / F.col("_rolling_std"))
                 .otherwise(F.lit(0.0)))
    .drop("_rolling_mean", "_rolling_std")
)

# COMMAND ----------
# MAGIC %md ## 4. Geo-Distance from User's Previous Transaction

# COMMAND ----------
# Lag previous coordinates per user (ordered by time)
w_user_time = Window.partitionBy("user_id").orderBy("txn_unix_ts")

df = (
    df
    .withColumn("_prev_lat", F.lag("user_location_lat").over(w_user_time))
    .withColumn("_prev_lon", F.lag("user_location_lon").over(w_user_time))
)

# Haversine formula (approximate km)
R = 6371.0
haversine_udf = F.udf(
    lambda lat1, lon1, lat2, lon2: (
        None if any(v is None for v in [lat1, lon1, lat2, lon2])
        else round(
            2 * R * math.asin(math.sqrt(
                math.sin(math.radians((lat2 - lat1) / 2)) ** 2 +
                math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
                math.sin(math.radians((lon2 - lon1) / 2)) ** 2
            )), 3)
    ), "double"
)

df = (
    df
    .withColumn("geo_distance_km",
                haversine_udf("user_location_lat", "user_location_lon",
                              "_prev_lat", "_prev_lon"))
    .fillna({"geo_distance_km": 0.0})
    .drop("_prev_lat", "_prev_lon")
)

# COMMAND ----------
# MAGIC %md ## 5. High-Risk Merchant & Device Mismatch Flags

# COMMAND ----------
# Most common device per user (mode via window)
device_mode_w = Window.partitionBy("user_id")
df = (
    df
    .withColumn("_device_rank",
                F.dense_rank().over(
                    Window.partitionBy("user_id", "device_type")
                          .orderBy(F.desc(F.count("device_type").over(device_mode_w)))))
    .withColumn("_usual_device",
                F.first("device_type").over(
                    Window.partitionBy("user_id")
                          .orderBy(F.count("device_type").over(device_mode_w).desc())))
    .withColumn("device_mismatch",
                (F.col("device_type") != F.col("_usual_device")).cast("int"))
    .drop("_device_rank", "_usual_device")
    .withColumn("high_risk_merchant",
                F.col("merchant_category").isin(HIGH_RISK_MCC).cast("int"))
)

# COMMAND ----------
# MAGIC %md ## 6. Write Silver Features Table

# COMMAND ----------
feature_cols = [
    "transaction_id", "user_id", "transaction_amount", "transaction_type",
    "merchant_id", "merchant_category", "transaction_timestamp",
    "user_location_lat", "user_location_lon", "device_type", "is_fraud",
    # Engineered
    "hour_of_day", "day_of_week", "is_weekend", "is_night",
    "txn_velocity_1h", "txn_velocity_24h",
    "amount_sum_1h", "amount_sum_24h",
    "amount_zscore", "geo_distance_km",
    "device_mismatch", "high_risk_merchant",
]

df_features = df.select(feature_cols)

(df_features.write
            .format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .saveAsTable(output_table))

out_count = df_features.count()
print(f"✅ Wrote {out_count:,} rows → {output_table}")

# COMMAND ----------
# MAGIC %md ## 7. Feature Correlation Preview

# COMMAND ----------
display(spark.sql(f"""
    SELECT
        ROUND(AVG(CASE WHEN is_fraud=1 THEN txn_velocity_1h  END), 2) AS fraud_avg_vel_1h,
        ROUND(AVG(CASE WHEN is_fraud=0 THEN txn_velocity_1h  END), 2) AS legit_avg_vel_1h,
        ROUND(AVG(CASE WHEN is_fraud=1 THEN geo_distance_km  END), 2) AS fraud_avg_geo_km,
        ROUND(AVG(CASE WHEN is_fraud=0 THEN geo_distance_km  END), 2) AS legit_avg_geo_km,
        ROUND(AVG(CASE WHEN is_fraud=1 THEN amount_zscore    END), 3) AS fraud_avg_zscore,
        ROUND(AVG(CASE WHEN is_fraud=0 THEN amount_zscore    END), 3) AS legit_avg_zscore
    FROM {output_table}
"""))

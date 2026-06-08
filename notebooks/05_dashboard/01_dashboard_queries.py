# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Dashboard SQL Views
# MAGIC **Layer**: Dashboard  
# MAGIC **Purpose**: Create/refresh SQL views that power all Databricks Dashboard widgets  
# MAGIC **Input**: Gold layer tables + ML predictions  
# MAGIC **Output**: Views in `fraud_detection.gold` schema

# COMMAND ----------
catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA gold")

# COMMAND ----------
# MAGIC %md ## View 1 — KPI Summary (Total Transactions, Fraud Count, Fraud Rate)

# COMMAND ----------
# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW gold.vw_kpi_summary AS
# MAGIC SELECT
# MAGIC     COUNT(*)                                        AS total_transactions,
# MAGIC     SUM(fraud_predicted)                            AS fraud_detected,
# MAGIC     ROUND(SUM(fraud_predicted) * 100.0 / COUNT(*), 4) AS fraud_rate_pct,
# MAGIC     ROUND(AVG(fraud_score), 4)                      AS avg_fraud_score,
# MAGIC     SUM(CASE WHEN risk_tier = 'CRITICAL' THEN 1 END) AS critical_alerts,
# MAGIC     SUM(CASE WHEN risk_tier = 'HIGH'     THEN 1 END) AS high_alerts
# MAGIC FROM ml_results.fraud_predictions;

# COMMAND ----------
# MAGIC %md ## View 2 — 24h Hourly Trend

# COMMAND ----------
# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW gold.vw_24h_trend AS
# MAGIC SELECT
# MAGIC     hour_of_day,
# MAGIC     COUNT(*)                                AS total_txns,
# MAGIC     SUM(fraud_predicted)                    AS fraud_count,
# MAGIC     ROUND(SUM(fraud_predicted) * 100.0 / COUNT(*), 4) AS fraud_rate_pct,
# MAGIC     ROUND(AVG(transaction_amount), 2)       AS avg_amount
# MAGIC FROM silver.transactions_features
# MAGIC GROUP BY hour_of_day
# MAGIC ORDER BY hour_of_day;

# COMMAND ----------
# MAGIC %md ## View 3 — Fraud by Category (Donut)

# COMMAND ----------
# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW gold.vw_fraud_by_category AS
# MAGIC SELECT
# MAGIC     transaction_type,
# MAGIC     COUNT(*)                                AS total_txns,
# MAGIC     SUM(fraud_predicted)                    AS fraud_count,
# MAGIC     ROUND(SUM(fraud_predicted) * 100.0 / SUM(SUM(fraud_predicted)) OVER (), 2) AS fraud_share_pct
# MAGIC FROM ml_results.fraud_predictions
# MAGIC GROUP BY transaction_type
# MAGIC ORDER BY fraud_count DESC;

# COMMAND ----------
# MAGIC %md ## View 4 — High-Risk Alerts Table

# COMMAND ----------
# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW gold.vw_high_risk_alerts AS
# MAGIC SELECT
# MAGIC     p.transaction_id,
# MAGIC     p.user_id,
# MAGIC     ROUND(p.transaction_amount, 2)      AS amount,
# MAGIC     p.transaction_type,
# MAGIC     p.merchant_category,
# MAGIC     p.transaction_timestamp,
# MAGIC     ROUND(p.fraud_score, 4)             AS fraud_score,
# MAGIC     p.risk_tier,
# MAGIC     p.is_fraud                          AS ground_truth,
# MAGIC     p.scored_at
# MAGIC FROM ml_results.fraud_predictions p
# MAGIC WHERE p.fraud_score >= 0.8
# MAGIC ORDER BY p.fraud_score DESC;

# COMMAND ----------
# MAGIC %md ## View 5 — SHAP Top Features per Alert

# COMMAND ----------
# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW gold.vw_shap_top_features AS
# MAGIC SELECT
# MAGIC     s.transaction_id,
# MAGIC     ROUND(s.shap_transaction_amount, 4)   AS shap_amount,
# MAGIC     ROUND(s.shap_txn_velocity_1h,    4)   AS shap_velocity_1h,
# MAGIC     ROUND(s.shap_geo_distance_km,    4)   AS shap_geo_km,
# MAGIC     ROUND(s.shap_high_risk_merchant, 4)   AS shap_high_risk,
# MAGIC     ROUND(s.shap_device_mismatch,    4)   AS shap_device,
# MAGIC     ROUND(s.shap_amount_zscore,      4)   AS shap_zscore,
# MAGIC     ROUND(s.shap_sum,                4)   AS shap_total_score
# MAGIC FROM ml_results.shap_values s
# MAGIC INNER JOIN gold.vw_high_risk_alerts a
# MAGIC     ON s.transaction_id = a.transaction_id
# MAGIC ORDER BY shap_total_score DESC;

# COMMAND ----------
print("✅ All dashboard views created:")
for view in ["vw_kpi_summary", "vw_24h_trend", "vw_fraud_by_category",
             "vw_high_risk_alerts", "vw_shap_top_features"]:
    count = spark.sql(f"SELECT COUNT(*) FROM gold.{view}").collect()[0][0]
    print(f"   {view:<30} → {count:,} rows")

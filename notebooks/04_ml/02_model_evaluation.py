# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Model Evaluation
# MAGIC **Layer**: ML  
# MAGIC **Purpose**: Evaluate trained model — confusion matrix, ROC, PR curve, threshold analysis  
# MAGIC **Input**: `fraud_detection.ml_results.fraud_predictions`

# COMMAND ----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve,
    classification_report, average_precision_score
)

catalog      = "fraud_detection"
pred_table   = f"{catalog}.ml_results.fraud_predictions"

# COMMAND ----------
pdf = spark.table(pred_table).toPandas()
y_true = pdf["is_fraud"]
y_pred = pdf["fraud_predicted"]
y_prob = pdf["fraud_score"]

print(f"Total predictions: {len(pdf):,}")
print(f"Fraud in ground truth: {y_true.sum():,}")
print(f"Fraud predicted:       {y_pred.sum():,}")

# COMMAND ----------
# MAGIC %md ## 1. Classification Report

# COMMAND ----------
print(classification_report(y_true, y_pred, target_names=["Legit", "Fraud"], digits=4))

# COMMAND ----------
# MAGIC %md ## 2. Confusion Matrix

# COMMAND ----------
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legit", "Fraud"])
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Confusion Matrix — Fraud Detection")
plt.tight_layout()
plt.show()

# COMMAND ----------
# MAGIC %md ## 3. ROC Curve

# COMMAND ----------
fpr, tpr, _ = roc_curve(y_true, y_prob)
roc_auc_val = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr, tpr, color="#378ADD", lw=2, label=f"ROC AUC = {roc_auc_val:.4f}")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# COMMAND ----------
# MAGIC %md ## 4. Precision-Recall Curve

# COMMAND ----------
precision_arr, recall_arr, thresholds = precision_recall_curve(y_true, y_prob)
pr_auc_val = average_precision_score(y_true, y_prob)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(recall_arr, precision_arr, color="#E24B4A", lw=2, label=f"PR AUC = {pr_auc_val:.4f}")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# COMMAND ----------
# MAGIC %md ## 5. Threshold Sensitivity Analysis

# COMMAND ----------
from sklearn.metrics import precision_score, recall_score, f1_score

rows = []
for t in np.arange(0.1, 1.0, 0.05):
    preds_t = (y_prob >= t).astype(int)
    rows.append({
        "threshold": round(t, 2),
        "precision": round(precision_score(y_true, preds_t, zero_division=0), 4),
        "recall":    round(recall_score(y_true, preds_t, zero_division=0), 4),
        "f1":        round(f1_score(y_true, preds_t, zero_division=0), 4),
        "flagged":   int(preds_t.sum()),
    })

threshold_df = pd.DataFrame(rows)
display(spark.createDataFrame(threshold_df))

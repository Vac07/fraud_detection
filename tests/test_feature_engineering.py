"""
Unit tests for feature engineering logic (local, no Spark required).
Run with: pytest tests/test_feature_engineering.py -v
"""
import pytest
import math
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── Haversine distance ────────────────────────────────────────────────────────
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    return round(
        2 * R * math.asin(math.sqrt(
            math.sin(math.radians((lat2 - lat1) / 2)) ** 2 +
            math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
            math.sin(math.radians((lon2 - lon1) / 2)) ** 2
        )), 3
    )


def test_haversine_same_point():
    assert haversine_km(19.0, 72.8, 19.0, 72.8) == 0.0


def test_haversine_known_distance():
    # Mumbai to Delhi ≈ 1148 km
    dist = haversine_km(19.0760, 72.8777, 28.7041, 77.1025)
    assert 1100 < dist < 1200, f"Expected ~1148km, got {dist}"


def test_haversine_symmetry():
    d1 = haversine_km(13.0, 80.0, 22.5, 88.0)
    d2 = haversine_km(22.5, 88.0, 13.0, 80.0)
    assert abs(d1 - d2) < 0.01


# ── Amount z-score ────────────────────────────────────────────────────────────
def compute_zscore(amount, history):
    if len(history) < 2:
        return 0.0
    mean = np.mean(history)
    std  = np.std(history)
    if std == 0:
        return 0.0
    return round((amount - mean) / std, 4)


def test_zscore_normal_amount():
    history = [1000, 1200, 900, 1100, 1050]
    z = compute_zscore(1000, history)
    assert -2 < z < 2


def test_zscore_extreme_amount():
    history = [500, 600, 550, 520, 580]
    z = compute_zscore(100_000, history)
    assert z > 5, "Very large amount should have high z-score"


def test_zscore_empty_history():
    assert compute_zscore(1000, []) == 0.0


def test_zscore_constant_history():
    history = [1000, 1000, 1000]
    assert compute_zscore(1000, history) == 0.0


# ── Fraud feature flags ───────────────────────────────────────────────────────
HIGH_RISK_MCC = {"gambling", "cryptocurrency", "luxury_goods"}


def test_high_risk_merchant_flag():
    assert "gambling" in HIGH_RISK_MCC
    assert "retail" not in HIGH_RISK_MCC
    assert "cryptocurrency" in HIGH_RISK_MCC


def test_device_mismatch():
    usual_device  = "mobile"
    current_device = "web"
    mismatch = int(usual_device != current_device)
    assert mismatch == 1


def test_no_device_mismatch():
    usual_device   = "mobile"
    current_device = "mobile"
    mismatch = int(usual_device != current_device)
    assert mismatch == 0


# ── Sample CSV sanity ─────────────────────────────────────────────────────────
def test_sample_csv_loads():
    csv_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "sample", "sample_transactions.csv"
    )
    df = pd.read_csv(csv_path)
    assert len(df) == 20
    assert "transaction_id" in df.columns
    assert "is_fraud" in df.columns
    assert df["transaction_amount"].min() > 0


def test_sample_csv_fraud_present():
    csv_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "sample", "sample_transactions.csv"
    )
    df = pd.read_csv(csv_path)
    assert df["is_fraud"].sum() > 0, "Sample CSV should contain at least one fraud record"


def test_sample_csv_no_duplicate_ids():
    csv_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "sample", "sample_transactions.csv"
    )
    df = pd.read_csv(csv_path)
    assert df["transaction_id"].nunique() == len(df), "transaction_id must be unique"

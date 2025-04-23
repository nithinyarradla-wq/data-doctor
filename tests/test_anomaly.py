"""Tests for the anomaly detection module."""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from data_doctor.anomaly import AnomalyDetector, AnomalySeverity
from data_doctor.config import (
    AnomalyConfig,
    DistributionCheck,
    FreshnessCheck,
    NullRateCheck,
    TableConfig,
    VolumeCheck,
)


@pytest.fixture
def sample_config():
    """Create a sample anomaly configuration for testing."""
    return TableConfig(
        columns=[],
        anomaly_checks=AnomalyConfig(
            volume=VolumeCheck(
                enabled=True,
                min_rows=10,
                max_rows=1000,
            ),
            freshness=FreshnessCheck(
                enabled=True,
                column="timestamp",
                max_age_hours=24,
            ),
            distribution=DistributionCheck(
                enabled=True,
                columns=["amount"],
            ),
            null_rate=NullRateCheck(
                enabled=True,
                columns=["customer_id"],
                max_null_pct=5.0,
            ),
        ),
    )


@pytest.fixture
def valid_dataframe():
    """Create a valid DataFrame for testing."""
    now = datetime.utcnow()
    return pd.DataFrame({
        "id": [f"id_{i}" for i in range(100)],
        "customer_id": [f"cust_{i}" for i in range(100)],
        "amount": [float(i * 10) for i in range(100)],
        "timestamp": [now - timedelta(hours=i % 24) for i in range(100)],
    })


class TestAnomalyDetector:
    """Tests for AnomalyDetector class."""

    def test_detect_no_anomalies(self, sample_config, valid_dataframe):
        """Test detection passes for valid data."""
        detector = AnomalyDetector(sample_config)
        result = detector.detect(valid_dataframe, table_name="test_table")

        assert result.passed is True
        # May have low-severity alerts (outliers, etc.)
        high_severity = [
            a for a in result.alerts
            if a.severity in (AnomalySeverity.CRITICAL, AnomalySeverity.HIGH)
        ]
        assert len(high_severity) == 0

    def test_detect_volume_below_minimum(self, sample_config):
        """Test detection fails when row count is below minimum."""
        df = pd.DataFrame({
            "id": ["a", "b"],  # Only 2 rows, min is 10
            "customer_id": ["c1", "c2"],
            "amount": [100.0, 200.0],
            "timestamp": [datetime.utcnow(), datetime.utcnow()],
        })

        detector = AnomalyDetector(sample_config)
        result = detector.detect(df, table_name="test_table")

        assert result.passed is False
        assert any(a.check_type == "volume_below_minimum" for a in result.alerts)

    def test_detect_volume_above_maximum(self, sample_config):
        """Test detection fails when row count exceeds maximum."""
        # Create more than 1000 rows
        n = 1500
        df = pd.DataFrame({
            "id": [f"id_{i}" for i in range(n)],
            "customer_id": [f"cust_{i}" for i in range(n)],
            "amount": [float(i) for i in range(n)],
            "timestamp": [datetime.utcnow() for _ in range(n)],
        })

        detector = AnomalyDetector(sample_config)
        result = detector.detect(df, table_name="test_table")

        assert result.passed is False
        assert any(a.check_type == "volume_above_maximum" for a in result.alerts)

    def test_detect_stale_data(self, sample_config):
        """Test detection fails when data is stale."""
        old_time = datetime.utcnow() - timedelta(hours=48)  # 48 hours old
        df = pd.DataFrame({
            "id": [f"id_{i}" for i in range(50)],
            "customer_id": [f"cust_{i}" for i in range(50)],
            "amount": [float(i) for i in range(50)],
            "timestamp": [old_time for _ in range(50)],
        })

        detector = AnomalyDetector(sample_config)
        result = detector.detect(df, table_name="test_table")

        assert result.passed is False
        assert any(a.check_type == "data_stale" for a in result.alerts)

    def test_detect_high_null_rate(self, sample_config):
        """Test detection fails when null rate is too high."""
        n = 100
        # 20% nulls when max is 5%
        customer_ids = [None if i < 20 else f"cust_{i}" for i in range(n)]

        df = pd.DataFrame({
            "id": [f"id_{i}" for i in range(n)],
            "customer_id": customer_ids,
            "amount": [float(i) for i in range(n)],
            "timestamp": [datetime.utcnow() for _ in range(n)],
        })

        detector = AnomalyDetector(sample_config)
        result = detector.detect(df, table_name="test_table")

        assert result.passed is False
        assert any(a.check_type == "null_rate_exceeded" for a in result.alerts)

    def test_detect_missing_freshness_column(self, sample_config):
        """Test detection handles missing freshness column."""
        df = pd.DataFrame({
            "id": [f"id_{i}" for i in range(50)],
            "customer_id": [f"cust_{i}" for i in range(50)],
            "amount": [float(i) for i in range(50)],
            # Missing 'timestamp' column
        })

        detector = AnomalyDetector(sample_config)
        result = detector.detect(df, table_name="test_table")

        assert any(a.check_type == "freshness_column_missing" for a in result.alerts)

    def test_standalone_volume_check(self):
        """Test standalone volume check method."""
        detector = AnomalyDetector()

        df = pd.DataFrame({"a": range(50)})
        passed, alerts = detector.check_volume(df, min_rows=100)

        assert passed is False
        assert len(alerts) == 1
        assert alerts[0].check_type == "volume_below_minimum"

    def test_standalone_freshness_check(self):
        """Test standalone freshness check method."""
        detector = AnomalyDetector()

        old_time = datetime.utcnow() - timedelta(hours=48)
        df = pd.DataFrame({
            "timestamp": [old_time, old_time],
        })

        passed, alerts = detector.check_freshness(
            df,
            column="timestamp",
            max_age_hours=24,
        )

        assert passed is False
        assert len(alerts) == 1
        assert alerts[0].check_type == "data_stale"

    def test_standalone_null_rate_check(self):
        """Test standalone null rate check method."""
        detector = AnomalyDetector()

        df = pd.DataFrame({
            "col": [None, None, None, "value", "value"],  # 60% null
        })

        passed, alerts = detector.check_null_rates(
            df,
            columns=["col"],
            max_null_pct=10.0,
        )

        assert passed is False
        assert any(a.check_type == "null_rate_exceeded" for a in alerts)

    def test_result_summary(self, sample_config, valid_dataframe):
        """Test result summary generation."""
        detector = AnomalyDetector(sample_config)
        result = detector.detect(valid_dataframe, table_name="orders")

        summary = result.summary()
        assert "orders" in summary

    def test_outlier_detection(self):
        """Test outlier detection using IQR method."""
        config = TableConfig(
            columns=[],
            anomaly_checks=AnomalyConfig(
                volume=VolumeCheck(enabled=False),
                freshness=FreshnessCheck(enabled=False),
                distribution=DistributionCheck(enabled=True, columns=["value"]),
                null_rate=NullRateCheck(enabled=False),
            ),
        )

        # Create data with obvious outliers
        values = [10.0] * 100 + [1000000.0] * 5  # 5% extreme outliers
        df = pd.DataFrame({"value": values})

        detector = AnomalyDetector(config)
        result = detector.detect(df, table_name="test_table")

        # Should detect outliers
        assert any(a.check_type == "outliers_detected" for a in result.alerts)

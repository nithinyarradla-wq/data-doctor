"""Tests for the metrics storage module."""

import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from data_doctor.metrics import CheckRecord, MetricsStore


@pytest.fixture
def metrics_store():
    """Create a temporary metrics store for testing."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    store = MetricsStore(backend="sqlite", db_path=db_path)
    yield store
    store.close()
    Path(db_path).unlink(missing_ok=True)


class TestMetricsStore:
    """Tests for MetricsStore class."""

    def test_log_check(self, metrics_store):
        """Test logging a check result."""
        record_id = metrics_store.log_check(
            table_name="orders",
            check_type="schema_validation",
            passed=True,
            message="All checks passed",
        )

        assert record_id > 0

    def test_log_check_with_details(self, metrics_store):
        """Test logging a check with all fields."""
        record_id = metrics_store.log_check(
            table_name="orders",
            check_type="null_rate",
            column_name="customer_id",
            passed=False,
            metric_value=15.5,
            threshold=10.0,
            message="Null rate exceeded threshold",
            details={"null_count": 155, "total_count": 1000},
        )

        assert record_id > 0

        # Retrieve and verify
        records = metrics_store.get_checks(
            table_name="orders",
            check_type="null_rate",
        )

        assert len(records) == 1
        assert records[0].column_name == "customer_id"
        assert records[0].passed is False
        assert records[0].metric_value == 15.5
        assert records[0].details["null_count"] == 155

    def test_get_checks_with_filters(self, metrics_store):
        """Test retrieving checks with various filters."""
        # Log multiple checks
        metrics_store.log_check(
            table_name="orders",
            check_type="validation",
            passed=True,
        )
        metrics_store.log_check(
            table_name="orders",
            check_type="anomaly",
            passed=False,
        )
        metrics_store.log_check(
            table_name="customers",
            check_type="validation",
            passed=True,
        )

        # Filter by table
        orders = metrics_store.get_checks(table_name="orders")
        assert len(orders) == 2

        # Filter by check type
        validation = metrics_store.get_checks(check_type="validation")
        assert len(validation) == 2

        # Filter by both
        orders_validation = metrics_store.get_checks(
            table_name="orders",
            check_type="validation",
        )
        assert len(orders_validation) == 1

    def test_get_checks_with_date_range(self, metrics_store):
        """Test retrieving checks within a date range."""
        now = datetime.utcnow()
        yesterday = now - timedelta(days=1)
        last_week = now - timedelta(days=7)

        # Log checks with different timestamps
        metrics_store.log_check(
            table_name="orders",
            check_type="validation",
            passed=True,
            timestamp=now,
        )
        metrics_store.log_check(
            table_name="orders",
            check_type="validation",
            passed=True,
            timestamp=last_week,
        )

        # Get only recent checks
        recent = metrics_store.get_checks(
            table_name="orders",
            start_date=yesterday,
        )
        assert len(recent) == 1

    def test_get_failure_rate(self, metrics_store):
        """Test calculating failure rate."""
        # Log 3 passed, 2 failed = 40% failure rate
        for _ in range(3):
            metrics_store.log_check(
                table_name="orders",
                check_type="validation",
                passed=True,
            )
        for _ in range(2):
            metrics_store.log_check(
                table_name="orders",
                check_type="validation",
                passed=False,
            )

        rate = metrics_store.get_failure_rate(table_name="orders")
        assert rate == 40.0

    def test_get_trend(self, metrics_store):
        """Test getting trend analysis."""
        # Log increasing metric values
        for i in range(10):
            metrics_store.log_check(
                table_name="orders",
                check_type="null_rate",
                passed=True,
                metric_value=float(i * 2),  # 0, 2, 4, 6, ...
                timestamp=datetime.utcnow() - timedelta(days=10 - i),
            )

        trend = metrics_store.get_trend(
            table_name="orders",
            check_type="null_rate",
            days=14,
        )

        assert trend["trend"] == "increasing"
        assert trend["data_points"] == 10

    def test_cleanup_old_records(self, metrics_store):
        """Test cleanup of old records."""
        old_time = datetime.utcnow() - timedelta(days=100)
        recent_time = datetime.utcnow()

        # Log old and recent checks
        metrics_store.log_check(
            table_name="orders",
            check_type="validation",
            passed=True,
            timestamp=old_time,
        )
        metrics_store.log_check(
            table_name="orders",
            check_type="validation",
            passed=True,
            timestamp=recent_time,
        )

        # Cleanup with 90 day retention
        deleted = metrics_store.cleanup()
        assert deleted == 1

        # Verify only recent remains
        records = metrics_store.get_checks()
        assert len(records) == 1

    def test_context_manager(self):
        """Test using MetricsStore as context manager."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        with MetricsStore(backend="sqlite", db_path=db_path) as store:
            store.log_check(
                table_name="orders",
                check_type="validation",
                passed=True,
            )

        Path(db_path).unlink(missing_ok=True)


class TestCheckRecord:
    """Tests for CheckRecord class."""

    def test_to_dict(self):
        """Test converting record to dictionary."""
        record = CheckRecord(
            id=1,
            table_name="orders",
            check_type="validation",
            column_name="amount",
            passed=True,
            metric_value=95.5,
            threshold=90.0,
            message="Check passed",
            details={"key": "value"},
            timestamp=datetime(2025, 4, 20, 10, 30, 0),
        )

        d = record.to_dict()

        assert d["id"] == 1
        assert d["table_name"] == "orders"
        assert d["passed"] is True
        assert d["details"] == {"key": "value"}
        assert "2025-04-20" in d["timestamp"]

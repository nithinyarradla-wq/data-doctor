"""Core integration module for Data Doctor.

Provides a unified interface for running data quality checks
that works across different orchestrators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from data_doctor.alerts import AlertManager
from data_doctor.anomaly import AnomalyDetector, AnomalyResult
from data_doctor.config import Config, TableConfig
from data_doctor.metrics import MetricsStore
from data_doctor.validator import SchemaValidator, ValidationResult


@dataclass
class CheckResult:
    """Combined result of all data quality checks."""

    table_name: str
    validation_result: ValidationResult
    anomaly_result: AnomalyResult
    passed: bool
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def summary(self) -> str:
        """Get a summary of all check results."""
        status = "PASSED" if self.passed else "FAILED"
        return (
            f"Data Quality Check {status} for '{self.table_name}': "
            f"Schema: {len(self.validation_result.errors)} errors, "
            f"Anomaly: {len(self.anomaly_result.alerts)} alerts"
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "table_name": self.table_name,
            "passed": self.passed,
            "timestamp": self.timestamp.isoformat(),
            "validation": {
                "passed": self.validation_result.passed,
                "row_count": self.validation_result.row_count,
                "error_count": len(self.validation_result.errors),
                "warning_count": len(self.validation_result.warnings),
            },
            "anomaly": {
                "passed": self.anomaly_result.passed,
                "checks_run": self.anomaly_result.checks_run,
                "alert_count": len(self.anomaly_result.alerts),
            },
        }


class DataQualityCheck:
    """Reusable data quality check that can be used in any orchestrator.

    Example usage in Airflow:
        ```python
        from data_doctor.integrations import DataQualityCheck

        dq_check = DataQualityCheck(
            config_path="checks.yaml",
            table_name="orders",
        )

        @task
        def check_orders_quality():
            df = load_orders_data()
            result = dq_check.run(df)
            if not result.passed:
                raise ValueError(f"Data quality check failed: {result.summary}")
        ```

    Example usage in Dagster:
        ```python
        from data_doctor.integrations import DataQualityCheck

        dq_check = DataQualityCheck(
            config_path="checks.yaml",
            table_name="orders",
        )

        @asset_check(asset=orders_asset)
        def orders_quality_check(orders: pd.DataFrame) -> AssetCheckResult:
            result = dq_check.run(orders)
            return AssetCheckResult(
                passed=result.passed,
                metadata=result.to_dict(),
            )
        ```
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        config: Config | None = None,
        table_name: str | None = None,
        table_config: TableConfig | None = None,
        store_metrics: bool = True,
        send_alerts: bool = True,
        fail_on_error: bool = True,
    ):
        """Initialize the data quality check.

        Args:
            config_path: Path to configuration file.
            config: Pre-loaded Config object (alternative to config_path).
            table_name: Table name to check (required if using config_path/config).
            table_config: Pre-loaded TableConfig (alternative to table_name).
            store_metrics: Whether to store metrics in the database.
            send_alerts: Whether to send alerts on failures.
            fail_on_error: Whether to raise exceptions on check failures.
        """
        if config_path:
            self.config = Config.from_file(config_path)
        elif config:
            self.config = config
        else:
            self.config = Config()

        if table_config:
            self.table_config = table_config
            self.table_name = table_name or "unknown"
        elif table_name:
            self.table_config = self.config.get_table_config(table_name)
            self.table_name = table_name
            if not self.table_config:
                raise ValueError(f"Table '{table_name}' not found in configuration")
        else:
            raise ValueError("Either table_name or table_config must be provided")

        self.store_metrics = store_metrics
        self.send_alerts = send_alerts
        self.fail_on_error = fail_on_error

        # Initialize components
        self._metrics_store: MetricsStore | None = None
        self._alert_manager: AlertManager | None = None

    @property
    def metrics_store(self) -> MetricsStore | None:
        """Lazy-load metrics store."""
        if self.store_metrics and self._metrics_store is None:
            self._metrics_store = MetricsStore(config=self.config.metrics)
        return self._metrics_store

    @property
    def alert_manager(self) -> AlertManager | None:
        """Lazy-load alert manager."""
        if self.send_alerts and self._alert_manager is None:
            self._alert_manager = AlertManager(config=self.config.alerts)
        return self._alert_manager

    def run(
        self,
        df: pd.DataFrame,
        reference_time: datetime | None = None,
    ) -> CheckResult:
        """Run data quality checks on a DataFrame.

        Args:
            df: The DataFrame to check.
            reference_time: Optional reference time for freshness checks.

        Returns:
            CheckResult with validation and anomaly results.

        Raises:
            ValueError: If fail_on_error is True and checks fail.
        """
        # Run schema validation
        validator = SchemaValidator(self.table_config)
        validation_result = validator.validate(df, table_name=self.table_name)

        # Run anomaly detection
        detector = AnomalyDetector(self.table_config, self.metrics_store)
        anomaly_result = detector.detect(
            df,
            table_name=self.table_name,
            reference_time=reference_time,
        )

        # Combine results
        passed = validation_result.passed and anomaly_result.passed
        result = CheckResult(
            table_name=self.table_name,
            validation_result=validation_result,
            anomaly_result=anomaly_result,
            passed=passed,
        )

        # Store metrics
        if self.metrics_store:
            self.metrics_store.log_validation_result(validation_result)
            self.metrics_store.log_anomaly_result(anomaly_result)

        # Send alerts
        if self.alert_manager:
            self.alert_manager.alert_from_validation(validation_result)
            self.alert_manager.alert_from_anomaly(anomaly_result)

        # Raise if configured
        if self.fail_on_error and not passed:
            raise ValueError(f"Data quality check failed: {result.summary}")

        return result

    def close(self) -> None:
        """Clean up resources."""
        if self._metrics_store:
            self._metrics_store.close()


def run_quality_check(
    df: pd.DataFrame,
    config_path: str | Path | None = None,
    config: Config | None = None,
    table_name: str | None = None,
    table_config: TableConfig | None = None,
    store_metrics: bool = True,
    send_alerts: bool = True,
    fail_on_error: bool = True,
    reference_time: datetime | None = None,
) -> CheckResult:
    """Convenience function to run a one-off data quality check.

    This is a simpler alternative to creating a DataQualityCheck instance
    for single-use checks.

    Args:
        df: The DataFrame to check.
        config_path: Path to configuration file.
        config: Pre-loaded Config object.
        table_name: Table name to check.
        table_config: Pre-loaded TableConfig.
        store_metrics: Whether to store metrics.
        send_alerts: Whether to send alerts.
        fail_on_error: Whether to raise on failures.
        reference_time: Reference time for freshness checks.

    Returns:
        CheckResult with all check results.
    """
    check = DataQualityCheck(
        config_path=config_path,
        config=config,
        table_name=table_name,
        table_config=table_config,
        store_metrics=store_metrics,
        send_alerts=send_alerts,
        fail_on_error=fail_on_error,
    )

    try:
        return check.run(df, reference_time=reference_time)
    finally:
        check.close()

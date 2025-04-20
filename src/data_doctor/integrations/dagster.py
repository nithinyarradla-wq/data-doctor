"""Dagster integration for Data Doctor.

Provides asset checks and resources for running data quality checks
in Dagster pipelines.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

import pandas as pd

from data_doctor.config import Config
from data_doctor.integrations.core import CheckResult, DataQualityCheck

if TYPE_CHECKING:
    try:
        from dagster import AssetCheckResult, AssetCheckSpec
    except ImportError:
        pass


class DataDoctorResource:
    """Dagster resource for Data Doctor configuration.

    Use this to share configuration across multiple asset checks.

    Example:
        ```python
        from dagster import Definitions
        from data_doctor.integrations.dagster import DataDoctorResource

        defs = Definitions(
            resources={
                "data_doctor": DataDoctorResource(
                    config_path="checks.yaml",
                ),
            },
            assets=[...],
            asset_checks=[...],
        )
        ```
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        config: Config | None = None,
        store_metrics: bool = True,
        send_alerts: bool = True,
    ):
        """Initialize the resource.

        Args:
            config_path: Path to configuration file.
            config: Pre-loaded Config object.
            store_metrics: Whether to store metrics by default.
            send_alerts: Whether to send alerts by default.
        """
        if config_path:
            self.config = Config.from_file(config_path)
        elif config:
            self.config = config
        else:
            self.config = Config()

        self.config_path = config_path
        self.store_metrics = store_metrics
        self.send_alerts = send_alerts

    def get_check(
        self,
        table_name: str,
        store_metrics: bool | None = None,
        send_alerts: bool | None = None,
        fail_on_error: bool = False,
    ) -> DataQualityCheck:
        """Get a DataQualityCheck for a specific table.

        Args:
            table_name: Table name to check.
            store_metrics: Override default store_metrics setting.
            send_alerts: Override default send_alerts setting.
            fail_on_error: Whether to raise on failures.

        Returns:
            Configured DataQualityCheck instance.
        """
        return DataQualityCheck(
            config=self.config,
            table_name=table_name,
            store_metrics=store_metrics if store_metrics is not None else self.store_metrics,
            send_alerts=send_alerts if send_alerts is not None else self.send_alerts,
            fail_on_error=fail_on_error,
        )


def create_asset_check(
    asset_name: str,
    table_name: str,
    config_path: str | Path | None = None,
    config: Config | None = None,
    description: str | None = None,
    blocking: bool = True,
) -> Callable[..., "AssetCheckResult"]:
    """Create a Dagster asset check function for data quality validation.

    This function creates an asset check that can be used with Dagster's
    asset check system.

    Args:
        asset_name: Name of the asset to check (for metadata).
        table_name: Table name as defined in Data Doctor config.
        config_path: Path to configuration file.
        config: Pre-loaded Config object.
        description: Optional description for the check.
        blocking: Whether failing checks should block downstream assets.

    Returns:
        Asset check function compatible with Dagster.

    Example:
        ```python
        from dagster import asset, asset_check, AssetCheckResult
        from data_doctor.integrations.dagster import create_asset_check

        @asset
        def orders() -> pd.DataFrame:
            return load_orders_data()

        @asset_check(asset=orders)
        def orders_quality(orders: pd.DataFrame) -> AssetCheckResult:
            check_fn = create_asset_check(
                asset_name="orders",
                table_name="orders",
                config_path="checks.yaml",
            )
            return check_fn(orders)
        ```
    """
    try:
        from dagster import AssetCheckResult, AssetCheckSeverity
    except ImportError:
        raise ImportError(
            "Dagster integration requires Dagster. "
            "Install with: pip install data-doctor[dagster]"
        )

    if config_path:
        loaded_config = Config.from_file(config_path)
    elif config:
        loaded_config = config
    else:
        loaded_config = Config()

    def _check_fn(df: pd.DataFrame) -> AssetCheckResult:
        dq_check = DataQualityCheck(
            config=loaded_config,
            table_name=table_name,
            store_metrics=True,
            send_alerts=True,
            fail_on_error=False,
        )

        try:
            result = dq_check.run(df)

            # Build metadata
            metadata = {
                "passed": result.passed,
                "table_name": result.table_name,
                "validation_errors": len(result.validation_result.errors),
                "validation_warnings": len(result.validation_result.warnings),
                "anomaly_alerts": len(result.anomaly_result.alerts),
                "row_count": result.validation_result.row_count,
            }

            return AssetCheckResult(
                passed=result.passed,
                metadata=metadata,
                severity=(
                    AssetCheckSeverity.ERROR if blocking
                    else AssetCheckSeverity.WARN
                ),
            )
        finally:
            dq_check.close()

    _check_fn.__doc__ = description or f"Data quality check for {table_name}"
    return _check_fn


def create_asset_check_spec(
    asset_key: Any,
    table_name: str,
    name: str | None = None,
    description: str | None = None,
    blocking: bool = True,
) -> "AssetCheckSpec":
    """Create a Dagster AssetCheckSpec for data quality validation.

    Use this when defining asset checks declaratively.

    Args:
        asset_key: The asset key to check.
        table_name: Table name as defined in Data Doctor config.
        name: Optional check name (defaults to "data_quality_{table_name}").
        description: Optional description.
        blocking: Whether failing checks should block downstream.

    Returns:
        AssetCheckSpec for use in Definitions.

    Example:
        ```python
        from dagster import Definitions, AssetCheckSpec
        from data_doctor.integrations.dagster import create_asset_check_spec

        defs = Definitions(
            asset_checks=[
                create_asset_check_spec(
                    asset_key="orders",
                    table_name="orders",
                    blocking=True,
                ),
            ],
        )
        ```
    """
    try:
        from dagster import AssetCheckSpec
    except ImportError:
        raise ImportError(
            "Dagster integration requires Dagster. "
            "Install with: pip install data-doctor[dagster]"
        )

    return AssetCheckSpec(
        name=name or f"data_quality_{table_name}",
        asset=asset_key,
        description=description or f"Data Doctor quality check for {table_name}",
        blocking=blocking,
    )


def build_asset_checks_from_config(
    config_path: str | Path,
    asset_key_mapping: dict[str, Any],
    blocking: bool = True,
) -> list["AssetCheckSpec"]:
    """Build AssetCheckSpecs for all tables in a Data Doctor config.

    This is a convenience function that creates check specs for every
    table defined in the configuration file.

    Args:
        config_path: Path to Data Doctor configuration.
        asset_key_mapping: Mapping of table names to Dagster asset keys.
        blocking: Whether checks should be blocking.

    Returns:
        List of AssetCheckSpecs.

    Example:
        ```python
        from dagster import Definitions
        from data_doctor.integrations.dagster import build_asset_checks_from_config

        checks = build_asset_checks_from_config(
            config_path="checks.yaml",
            asset_key_mapping={
                "orders": "orders",
                "customers": "customer_data",
                "products": ["warehouse", "products"],
            },
        )

        defs = Definitions(
            asset_checks=checks,
        )
        ```
    """
    config = Config.from_file(config_path)
    checks = []

    for table_name in config.tables:
        if table_name in asset_key_mapping:
            asset_key = asset_key_mapping[table_name]
            checks.append(
                create_asset_check_spec(
                    asset_key=asset_key,
                    table_name=table_name,
                    blocking=blocking,
                )
            )

    return checks


class DataQualitySensor:
    """Helper for creating Dagster sensors that monitor data quality trends.

    This can be used to create sensors that trigger alerts or actions
    based on data quality metrics over time.

    Example:
        ```python
        from dagster import sensor, RunRequest
        from data_doctor.integrations.dagster import DataQualitySensor

        dq_sensor = DataQualitySensor(config_path="checks.yaml")

        @sensor(job=alert_job)
        def quality_trend_sensor(context):
            alerts = dq_sensor.check_trends(
                table_name="orders",
                alert_on_increasing_failures=True,
            )
            if alerts:
                yield RunRequest(
                    run_config={"alerts": alerts},
                )
        ```
    """

    def __init__(self, config_path: str | Path | None = None, config: Config | None = None):
        """Initialize the sensor helper.

        Args:
            config_path: Path to configuration file.
            config: Pre-loaded Config object.
        """
        if config_path:
            self.config = Config.from_file(config_path)
        elif config:
            self.config = config
        else:
            self.config = Config()

        from data_doctor.metrics import MetricsStore
        self.metrics_store = MetricsStore(config=self.config.metrics)

    def check_trends(
        self,
        table_name: str,
        check_type: str = "schema_validation",
        alert_on_increasing_failures: bool = True,
        days: int = 7,
    ) -> list[dict[str, Any]]:
        """Check quality trends and return any alerts.

        Args:
            table_name: Table to check trends for.
            check_type: Type of check to analyze.
            alert_on_increasing_failures: Alert if failure rate is increasing.
            days: Number of days to analyze.

        Returns:
            List of alert dictionaries.
        """
        alerts = []

        trend = self.metrics_store.get_trend(
            table_name=table_name,
            check_type=check_type,
            days=days,
        )

        if alert_on_increasing_failures and trend.get("trend") == "increasing":
            alerts.append({
                "type": "trend_alert",
                "table": table_name,
                "check_type": check_type,
                "message": f"Failure rate for {table_name} is increasing",
                "trend": trend,
            })

        # Check overall failure rate
        failure_rate = self.metrics_store.get_failure_rate(
            table_name=table_name,
            check_type=check_type,
            days=days,
        )

        if failure_rate > 20:  # More than 20% failure rate
            alerts.append({
                "type": "high_failure_rate",
                "table": table_name,
                "check_type": check_type,
                "message": f"High failure rate ({failure_rate:.1f}%) for {table_name}",
                "failure_rate": failure_rate,
            })

        return alerts

    def close(self) -> None:
        """Clean up resources."""
        self.metrics_store.close()

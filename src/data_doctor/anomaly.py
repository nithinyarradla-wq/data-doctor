"""Anomaly detection module for Data Doctor.

Provides checks for data quality anomalies including:
- Volume (row count) anomalies
- Data freshness issues
- Statistical distribution drift
- Null rate spikes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING, Any

import pandas as pd
from scipy import stats

if TYPE_CHECKING:
    from data_doctor.config import AnomalyConfig, TableConfig
    from data_doctor.metrics import MetricsStore


class AnomalySeverity(str, Enum):
    """Severity level for anomaly detections."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class AnomalyAlert:
    """Represents a detected anomaly."""

    check_type: str
    message: str
    severity: AnomalySeverity
    column: str | None = None
    current_value: float | None = None
    expected_value: float | None = None
    threshold: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        prefix = f"[{self.severity.value.upper()}]"
        col_info = f" Column '{self.column}':" if self.column else ""
        return f"{prefix}{col_info} {self.message}"


@dataclass
class AnomalyResult:
    """Result of anomaly detection run."""

    table_name: str
    passed: bool
    alerts: list[AnomalyAlert] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    checks_run: int = 0
    checks_passed: int = 0

    @property
    def critical_alerts(self) -> list[AnomalyAlert]:
        """Get all critical-level alerts."""
        return [a for a in self.alerts if a.severity == AnomalySeverity.CRITICAL]

    @property
    def high_alerts(self) -> list[AnomalyAlert]:
        """Get all high-level alerts."""
        return [a for a in self.alerts if a.severity == AnomalySeverity.HIGH]

    def summary(self) -> str:
        """Get a summary of the anomaly detection result."""
        status = "PASSED" if self.passed else "FAILED"
        return (
            f"Anomaly detection {status} for '{self.table_name}': "
            f"{len(self.alerts)} alerts ({len(self.critical_alerts)} critical, "
            f"{len(self.high_alerts)} high), {self.checks_passed}/{self.checks_run} checks passed"
        )


class AnomalyDetector:
    """Detects anomalies in data quality metrics."""

    def __init__(
        self,
        table_config: TableConfig | None = None,
        metrics_store: MetricsStore | None = None,
    ):
        """Initialize the anomaly detector.

        Args:
            table_config: Optional table configuration with anomaly check settings.
            metrics_store: Optional metrics store for historical comparisons.
        """
        self.table_config = table_config
        self.metrics_store = metrics_store

    def detect(
        self,
        df: pd.DataFrame,
        table_name: str = "unknown",
        table_config: TableConfig | None = None,
        reference_time: datetime | None = None,
    ) -> AnomalyResult:
        """Run anomaly detection on a DataFrame.

        Args:
            df: The DataFrame to check.
            table_name: Name of the table being checked.
            table_config: Optional override for table configuration.
            reference_time: Reference time for freshness checks (defaults to now).

        Returns:
            AnomalyResult with all detected anomalies.
        """
        config = table_config or self.table_config
        reference_time = reference_time or datetime.utcnow()

        result = AnomalyResult(
            table_name=table_name,
            passed=True,
        )

        if not config:
            return result

        anomaly_config = config.anomaly_checks

        # Run volume checks
        volume_alerts, volume_passed = self._check_volume(
            df, table_name, anomaly_config
        )
        result.alerts.extend(volume_alerts)
        result.checks_run += 1
        result.checks_passed += 1 if volume_passed else 0

        # Run freshness checks
        freshness_alerts, freshness_passed = self._check_freshness(
            df, anomaly_config, reference_time
        )
        result.alerts.extend(freshness_alerts)
        if anomaly_config.freshness.enabled and anomaly_config.freshness.column:
            result.checks_run += 1
            result.checks_passed += 1 if freshness_passed else 0

        # Run distribution checks
        dist_alerts, dist_passed = self._check_distribution(
            df, table_name, anomaly_config
        )
        result.alerts.extend(dist_alerts)
        if anomaly_config.distribution.enabled:
            result.checks_run += 1
            result.checks_passed += 1 if dist_passed else 0

        # Run null rate checks
        null_alerts, null_passed = self._check_null_rates(
            df, table_name, anomaly_config
        )
        result.alerts.extend(null_alerts)
        if anomaly_config.null_rate.enabled:
            result.checks_run += 1
            result.checks_passed += 1 if null_passed else 0

        # Determine overall pass/fail
        result.passed = len([a for a in result.alerts
                            if a.severity in (AnomalySeverity.CRITICAL, AnomalySeverity.HIGH)]) == 0

        return result

    def _check_volume(
        self,
        df: pd.DataFrame,
        table_name: str,
        config: AnomalyConfig,
    ) -> tuple[list[AnomalyAlert], bool]:
        """Check row count against expected volume."""
        alerts = []
        passed = True

        if not config.volume.enabled:
            return alerts, passed

        row_count = len(df)

        # Check against static min/max
        if config.volume.min_rows is not None and row_count < config.volume.min_rows:
            alerts.append(
                AnomalyAlert(
                    check_type="volume_below_minimum",
                    message=f"Row count {row_count} is below minimum {config.volume.min_rows}",
                    severity=AnomalySeverity.HIGH,
                    current_value=row_count,
                    expected_value=config.volume.min_rows,
                    threshold=config.volume.min_rows,
                )
            )
            passed = False

        if config.volume.max_rows is not None and row_count > config.volume.max_rows:
            alerts.append(
                AnomalyAlert(
                    check_type="volume_above_maximum",
                    message=f"Row count {row_count} exceeds maximum {config.volume.max_rows}",
                    severity=AnomalySeverity.HIGH,
                    current_value=row_count,
                    expected_value=config.volume.max_rows,
                    threshold=config.volume.max_rows,
                )
            )
            passed = False

        # Check against historical average if enabled and metrics store available
        if config.volume.use_historical and self.metrics_store:
            historical = self.metrics_store.get_historical_volumes(
                table_name, days=30
            )
            if len(historical) >= 7:  # Need at least 7 data points
                mean = historical.mean()
                std = historical.std()
                if std > 0:
                    z_score = abs(row_count - mean) / std
                    if z_score > config.volume.std_devs:
                        alerts.append(
                            AnomalyAlert(
                                check_type="volume_anomaly",
                                message=(
                                    f"Row count {row_count} deviates {z_score:.2f} "
                                    f"std devs from historical average {mean:.0f}"
                                ),
                                severity=AnomalySeverity.MEDIUM,
                                current_value=row_count,
                                expected_value=mean,
                                threshold=config.volume.std_devs,
                                details={
                                    "z_score": z_score,
                                    "historical_mean": mean,
                                    "historical_std": std,
                                },
                            )
                        )
                        passed = False

        return alerts, passed

    def _check_freshness(
        self,
        df: pd.DataFrame,
        config: AnomalyConfig,
        reference_time: datetime,
    ) -> tuple[list[AnomalyAlert], bool]:
        """Check data freshness based on timestamp column."""
        alerts = []
        passed = True

        if not config.freshness.enabled or not config.freshness.column:
            return alerts, passed

        column = config.freshness.column
        if column not in df.columns:
            alerts.append(
                AnomalyAlert(
                    check_type="freshness_column_missing",
                    message=f"Freshness column '{column}' not found in data",
                    severity=AnomalySeverity.MEDIUM,
                    column=column,
                )
            )
            return alerts, False

        try:
            timestamps = pd.to_datetime(df[column], errors="coerce")
            max_timestamp = timestamps.max()

            if pd.isna(max_timestamp):
                alerts.append(
                    AnomalyAlert(
                        check_type="freshness_no_valid_timestamps",
                        message=f"No valid timestamps found in column '{column}'",
                        severity=AnomalySeverity.HIGH,
                        column=column,
                    )
                )
                return alerts, False

            # Calculate age in hours
            age_hours = (reference_time - max_timestamp.to_pydatetime()).total_seconds() / 3600

            if age_hours > config.freshness.max_age_hours:
                alerts.append(
                    AnomalyAlert(
                        check_type="data_stale",
                        message=(
                            f"Data is {age_hours:.1f} hours old, "
                            f"exceeds threshold of {config.freshness.max_age_hours} hours"
                        ),
                        severity=AnomalySeverity.HIGH,
                        column=column,
                        current_value=age_hours,
                        expected_value=config.freshness.max_age_hours,
                        threshold=config.freshness.max_age_hours,
                        details={
                            "max_timestamp": str(max_timestamp),
                            "reference_time": str(reference_time),
                        },
                    )
                )
                passed = False

        except Exception as e:
            alerts.append(
                AnomalyAlert(
                    check_type="freshness_check_error",
                    message=f"Error checking freshness: {e}",
                    severity=AnomalySeverity.MEDIUM,
                    column=column,
                )
            )
            passed = False

        return alerts, passed

    def _check_distribution(
        self,
        df: pd.DataFrame,
        table_name: str,
        config: AnomalyConfig,
    ) -> tuple[list[AnomalyAlert], bool]:
        """Check statistical distribution of numeric columns."""
        alerts = []
        passed = True

        if not config.distribution.enabled:
            return alerts, passed

        # Determine which columns to check
        if config.distribution.columns:
            columns = [c for c in config.distribution.columns if c in df.columns]
        else:
            # Check all numeric columns
            columns = df.select_dtypes(include=["number"]).columns.tolist()

        for column in columns:
            series = df[column].dropna()
            if len(series) < 10:  # Need minimum data points
                continue

            current_mean = series.mean()
            current_std = series.std()

            # If we have historical data, compare against it
            if self.metrics_store:
                historical = self.metrics_store.get_historical_stats(
                    table_name, column, days=30
                )
                if historical is not None and len(historical) >= 7:
                    hist_mean = historical["mean"].mean()
                    hist_std = historical["mean"].std()

                    if hist_std > 0:
                        mean_z_score = abs(current_mean - hist_mean) / hist_std
                        if mean_z_score > config.distribution.mean_std_devs:
                            alerts.append(
                                AnomalyAlert(
                                    check_type="mean_drift",
                                    message=(
                                        f"Mean {current_mean:.2f} deviates {mean_z_score:.2f} "
                                        f"std devs from historical {hist_mean:.2f}"
                                    ),
                                    severity=AnomalySeverity.MEDIUM,
                                    column=column,
                                    current_value=current_mean,
                                    expected_value=hist_mean,
                                    threshold=config.distribution.mean_std_devs,
                                    details={"z_score": mean_z_score},
                                )
                            )
                            passed = False

                    # Check stddev change
                    hist_stddev = historical["std"].mean()
                    if hist_stddev > 0:
                        std_change_pct = abs(current_std - hist_stddev) / hist_stddev * 100
                        if std_change_pct > config.distribution.stddev_change_pct:
                            alerts.append(
                                AnomalyAlert(
                                    check_type="stddev_drift",
                                    message=(
                                        f"Std dev changed by {std_change_pct:.1f}% "
                                        f"(was {hist_stddev:.2f}, now {current_std:.2f})"
                                    ),
                                    severity=AnomalySeverity.LOW,
                                    column=column,
                                    current_value=current_std,
                                    expected_value=hist_stddev,
                                    threshold=config.distribution.stddev_change_pct,
                                    details={"change_pct": std_change_pct},
                                )
                            )
                            passed = False

            # Check for outliers using IQR method (doesn't need historical data)
            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower_bound = q1 - 3 * iqr
            upper_bound = q3 + 3 * iqr
            outliers = series[(series < lower_bound) | (series > upper_bound)]

            if len(outliers) > 0:
                outlier_pct = len(outliers) / len(series) * 100
                if outlier_pct > 1:  # More than 1% outliers
                    alerts.append(
                        AnomalyAlert(
                            check_type="outliers_detected",
                            message=f"{len(outliers)} outliers ({outlier_pct:.2f}%) detected using IQR method",
                            severity=AnomalySeverity.LOW,
                            column=column,
                            current_value=outlier_pct,
                            threshold=1.0,
                            details={
                                "outlier_count": len(outliers),
                                "outlier_pct": outlier_pct,
                                "lower_bound": lower_bound,
                                "upper_bound": upper_bound,
                            },
                        )
                    )

        return alerts, passed

    def _check_null_rates(
        self,
        df: pd.DataFrame,
        table_name: str,
        config: AnomalyConfig,
    ) -> tuple[list[AnomalyAlert], bool]:
        """Check null rates across columns."""
        alerts = []
        passed = True

        if not config.null_rate.enabled:
            return alerts, passed

        # Determine which columns to check
        if config.null_rate.columns:
            columns = [c for c in config.null_rate.columns if c in df.columns]
        else:
            columns = df.columns.tolist()

        for column in columns:
            null_count = df[column].isna().sum()
            total_count = len(df)
            null_pct = (null_count / total_count * 100) if total_count > 0 else 0

            # Check against absolute threshold
            if null_pct > config.null_rate.max_null_pct:
                alerts.append(
                    AnomalyAlert(
                        check_type="null_rate_exceeded",
                        message=(
                            f"Null rate {null_pct:.2f}% exceeds threshold "
                            f"{config.null_rate.max_null_pct}%"
                        ),
                        severity=AnomalySeverity.HIGH,
                        column=column,
                        current_value=null_pct,
                        expected_value=config.null_rate.max_null_pct,
                        threshold=config.null_rate.max_null_pct,
                        details={"null_count": null_count, "total_count": total_count},
                    )
                )
                passed = False

            # Check against historical if available
            if self.metrics_store:
                historical = self.metrics_store.get_historical_null_rates(
                    table_name, column, days=14
                )
                if historical is not None and len(historical) >= 7:
                    hist_null_pct = historical.mean()
                    increase_pct = null_pct - hist_null_pct

                    if increase_pct > config.null_rate.increase_threshold_pct:
                        alerts.append(
                            AnomalyAlert(
                                check_type="null_rate_increase",
                                message=(
                                    f"Null rate increased by {increase_pct:.2f}% "
                                    f"(was {hist_null_pct:.2f}%, now {null_pct:.2f}%)"
                                ),
                                severity=AnomalySeverity.MEDIUM,
                                column=column,
                                current_value=null_pct,
                                expected_value=hist_null_pct,
                                threshold=config.null_rate.increase_threshold_pct,
                                details={
                                    "historical_null_pct": hist_null_pct,
                                    "increase_pct": increase_pct,
                                },
                            )
                        )
                        passed = False

        return alerts, passed

    def check_volume(
        self,
        df: pd.DataFrame,
        min_rows: int | None = None,
        max_rows: int | None = None,
    ) -> tuple[bool, list[AnomalyAlert]]:
        """Standalone volume check without full configuration.

        Args:
            df: DataFrame to check.
            min_rows: Minimum expected row count.
            max_rows: Maximum expected row count.

        Returns:
            Tuple of (passed, alerts).
        """
        from data_doctor.config import AnomalyConfig, VolumeCheck

        config = AnomalyConfig(
            volume=VolumeCheck(
                enabled=True,
                min_rows=min_rows,
                max_rows=max_rows,
            )
        )
        alerts, passed = self._check_volume(df, "unknown", config)
        return passed, alerts

    def check_freshness(
        self,
        df: pd.DataFrame,
        column: str,
        max_age_hours: float = 24.0,
        reference_time: datetime | None = None,
    ) -> tuple[bool, list[AnomalyAlert]]:
        """Standalone freshness check without full configuration.

        Args:
            df: DataFrame to check.
            column: Timestamp column name.
            max_age_hours: Maximum allowed age in hours.
            reference_time: Reference time (defaults to now).

        Returns:
            Tuple of (passed, alerts).
        """
        from data_doctor.config import AnomalyConfig, FreshnessCheck

        config = AnomalyConfig(
            freshness=FreshnessCheck(
                enabled=True,
                column=column,
                max_age_hours=max_age_hours,
            )
        )
        reference_time = reference_time or datetime.utcnow()
        alerts, passed = self._check_freshness(df, config, reference_time)
        return passed, alerts

    def check_null_rates(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        max_null_pct: float = 10.0,
    ) -> tuple[bool, list[AnomalyAlert]]:
        """Standalone null rate check without full configuration.

        Args:
            df: DataFrame to check.
            columns: Columns to check (None = all columns).
            max_null_pct: Maximum allowed null percentage.

        Returns:
            Tuple of (passed, alerts).
        """
        from data_doctor.config import AnomalyConfig, NullRateCheck

        config = AnomalyConfig(
            null_rate=NullRateCheck(
                enabled=True,
                columns=columns or [],
                max_null_pct=max_null_pct,
            )
        )
        alerts, passed = self._check_null_rates(df, "unknown", config)
        return passed, alerts

"""Command-line interface for Data Doctor.

Provides CLI commands for running data quality checks, managing configuration,
and viewing metrics history.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import click
import pandas as pd

from data_doctor import __version__
from data_doctor.alerts import AlertManager
from data_doctor.anomaly import AnomalyDetector
from data_doctor.config import Config
from data_doctor.metrics import MetricsStore
from data_doctor.validator import SchemaValidator


def setup_logging(verbose: bool) -> None:
    """Configure logging based on verbosity."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_dataframe(source: str) -> pd.DataFrame:
    """Load a DataFrame from various sources.

    Supports:
    - CSV files (.csv)
    - Parquet files (.parquet)
    - JSON files (.json)
    - Excel files (.xlsx, .xls)
    """
    path = Path(source)

    if not path.exists():
        raise click.ClickException(f"Source file not found: {source}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    elif suffix == ".parquet":
        return pd.read_parquet(path)
    elif suffix == ".json":
        return pd.read_json(path)
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    else:
        raise click.ClickException(f"Unsupported file format: {suffix}")


def print_validation_result(result: Any, json_output: bool) -> None:
    """Print validation result to stdout."""
    if json_output:
        output = {
            "table_name": result.table_name,
            "passed": result.passed,
            "row_count": result.row_count,
            "column_count": result.column_count,
            "error_count": len(result.errors),
            "warning_count": len(result.warnings),
            "issues": [
                {
                    "column": i.column,
                    "message": i.message,
                    "severity": i.severity.value,
                    "check_type": i.check_type,
                    "details": i.details,
                }
                for i in result.issues
            ],
        }
        click.echo(json.dumps(output, indent=2))
    else:
        # Status header
        status_color = "green" if result.passed else "red"
        status_text = "PASSED" if result.passed else "FAILED"
        click.secho(f"\n{'='*60}", bold=True)
        click.secho(f"Schema Validation: {status_text}", fg=status_color, bold=True)
        click.secho(f"{'='*60}", bold=True)

        click.echo(f"Table: {result.table_name}")
        click.echo(f"Rows: {result.row_count}, Columns: {result.column_count}")
        click.echo(f"Errors: {len(result.errors)}, Warnings: {len(result.warnings)}")

        if result.issues:
            click.echo("\nIssues:")
            for issue in result.issues:
                if issue.severity.value == "error":
                    click.secho(f"  [ERROR] {issue}", fg="red")
                elif issue.severity.value == "warning":
                    click.secho(f"  [WARN]  {issue}", fg="yellow")
                else:
                    click.secho(f"  [INFO]  {issue}", fg="blue")


def print_anomaly_result(result: Any, json_output: bool) -> None:
    """Print anomaly detection result to stdout."""
    if json_output:
        output = {
            "table_name": result.table_name,
            "passed": result.passed,
            "checks_run": result.checks_run,
            "checks_passed": result.checks_passed,
            "alert_count": len(result.alerts),
            "alerts": [
                {
                    "check_type": a.check_type,
                    "message": a.message,
                    "severity": a.severity.value,
                    "column": a.column,
                    "current_value": a.current_value,
                    "threshold": a.threshold,
                    "details": a.details,
                }
                for a in result.alerts
            ],
        }
        click.echo(json.dumps(output, indent=2))
    else:
        # Status header
        status_color = "green" if result.passed else "red"
        status_text = "PASSED" if result.passed else "FAILED"
        click.secho(f"\n{'='*60}", bold=True)
        click.secho(f"Anomaly Detection: {status_text}", fg=status_color, bold=True)
        click.secho(f"{'='*60}", bold=True)

        click.echo(f"Table: {result.table_name}")
        click.echo(f"Checks: {result.checks_passed}/{result.checks_run} passed")
        click.echo(f"Alerts: {len(result.alerts)}")

        if result.alerts:
            click.echo("\nAlerts:")
            for alert in result.alerts:
                if alert.severity.value == "critical":
                    click.secho(f"  [CRITICAL] {alert}", fg="magenta", bold=True)
                elif alert.severity.value == "high":
                    click.secho(f"  [HIGH]     {alert}", fg="red")
                elif alert.severity.value == "medium":
                    click.secho(f"  [MEDIUM]   {alert}", fg="yellow")
                else:
                    click.secho(f"  [LOW]      {alert}", fg="blue")


@click.group()
@click.version_option(version=__version__, prog_name="data-doctor")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose output")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """Data Doctor - A lightweight data quality framework.

    Run data quality checks, detect anomalies, and track metrics
    over time with a simple configuration-driven approach.
    """
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    setup_logging(verbose)


@main.command()
@click.option(
    "-c", "--config", "config_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to configuration file (YAML or JSON)",
)
@click.option(
    "-s", "--source",
    required=True,
    type=click.Path(exists=True),
    help="Path to data source (CSV, Parquet, JSON, Excel)",
)
@click.option(
    "-t", "--table",
    required=True,
    help="Table name as defined in the configuration",
)
@click.option(
    "--json", "json_output",
    is_flag=True,
    help="Output results as JSON",
)
@click.option(
    "--no-alert",
    is_flag=True,
    help="Disable alerting",
)
@click.option(
    "--no-metrics",
    is_flag=True,
    help="Don't store metrics",
)
@click.pass_context
def check(
    ctx: click.Context,
    config_path: str,
    source: str,
    table: str,
    json_output: bool,
    no_alert: bool,
    no_metrics: bool,
) -> None:
    """Run data quality checks on a data source.

    Performs both schema validation and anomaly detection based on
    the configuration file.

    Example:
        dq check --config checks.yaml --source orders.csv --table orders
    """
    # Load configuration
    config = Config.from_file(config_path)
    table_config = config.get_table_config(table)

    if not table_config:
        raise click.ClickException(f"Table '{table}' not found in configuration")

    # Load data
    df = load_dataframe(source)

    # Initialize components
    metrics_store = None
    if not no_metrics:
        metrics_store = MetricsStore(config=config.metrics)

    alert_manager = None
    if not no_alert:
        alert_manager = AlertManager(config=config.alerts)

    # Run schema validation
    validator = SchemaValidator(table_config)
    validation_result = validator.validate(df, table_name=table)
    print_validation_result(validation_result, json_output)

    # Run anomaly detection
    detector = AnomalyDetector(table_config, metrics_store)
    anomaly_result = detector.detect(df, table_name=table)
    print_anomaly_result(anomaly_result, json_output)

    # Store metrics
    if metrics_store:
        metrics_store.log_validation_result(validation_result)
        metrics_store.log_anomaly_result(anomaly_result)
        metrics_store.close()

    # Send alerts
    if alert_manager:
        alert_manager.alert_from_validation(validation_result)
        alert_manager.alert_from_anomaly(anomaly_result)

    # Exit with error code if checks failed
    if not validation_result.passed or not anomaly_result.passed:
        sys.exit(1)


@main.command()
@click.option(
    "-c", "--config", "config_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to configuration file",
)
@click.option(
    "-s", "--source",
    required=True,
    type=click.Path(exists=True),
    help="Path to data source",
)
@click.option(
    "-t", "--table",
    required=True,
    help="Table name",
)
@click.option(
    "--json", "json_output",
    is_flag=True,
    help="Output results as JSON",
)
@click.pass_context
def validate(
    ctx: click.Context,
    config_path: str,
    source: str,
    table: str,
    json_output: bool,
) -> None:
    """Run only schema validation (no anomaly detection).

    Example:
        dq validate --config checks.yaml --source orders.csv --table orders
    """
    config = Config.from_file(config_path)
    table_config = config.get_table_config(table)

    if not table_config:
        raise click.ClickException(f"Table '{table}' not found in configuration")

    df = load_dataframe(source)
    validator = SchemaValidator(table_config)
    result = validator.validate(df, table_name=table)

    print_validation_result(result, json_output)

    if not result.passed:
        sys.exit(1)


@main.command()
@click.option(
    "-c", "--config", "config_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to configuration file",
)
@click.option(
    "-s", "--source",
    required=True,
    type=click.Path(exists=True),
    help="Path to data source",
)
@click.option(
    "-t", "--table",
    required=True,
    help="Table name",
)
@click.option(
    "--json", "json_output",
    is_flag=True,
    help="Output results as JSON",
)
@click.pass_context
def detect(
    ctx: click.Context,
    config_path: str,
    source: str,
    table: str,
    json_output: bool,
) -> None:
    """Run only anomaly detection (no schema validation).

    Example:
        dq detect --config checks.yaml --source orders.csv --table orders
    """
    config = Config.from_file(config_path)
    table_config = config.get_table_config(table)

    if not table_config:
        raise click.ClickException(f"Table '{table}' not found in configuration")

    df = load_dataframe(source)

    metrics_store = MetricsStore(config=config.metrics)
    detector = AnomalyDetector(table_config, metrics_store)
    result = detector.detect(df, table_name=table)

    print_anomaly_result(result, json_output)
    metrics_store.close()

    if not result.passed:
        sys.exit(1)


@main.command()
@click.option(
    "-c", "--config", "config_path",
    type=click.Path(exists=True),
    help="Path to configuration file (for database path)",
)
@click.option(
    "-t", "--table",
    help="Filter by table name",
)
@click.option(
    "--check-type",
    help="Filter by check type",
)
@click.option(
    "-n", "--limit",
    default=20,
    type=int,
    help="Number of records to show",
)
@click.option(
    "--json", "json_output",
    is_flag=True,
    help="Output as JSON",
)
@click.pass_context
def history(
    ctx: click.Context,
    config_path: str | None,
    table: str | None,
    check_type: str | None,
    limit: int,
    json_output: bool,
) -> None:
    """View check history from the metrics store.

    Example:
        dq history --table orders --limit 10
    """
    config = Config.from_file(config_path) if config_path else Config()
    metrics_store = MetricsStore(config=config.metrics)

    records = metrics_store.get_checks(
        table_name=table,
        check_type=check_type,
        limit=limit,
    )

    if json_output:
        output = [r.to_dict() for r in records]
        click.echo(json.dumps(output, indent=2, default=str))
    else:
        if not records:
            click.echo("No check records found.")
            return

        click.secho(f"\n{'='*80}", bold=True)
        click.secho("Check History", bold=True)
        click.secho(f"{'='*80}", bold=True)

        for record in records:
            status = "PASS" if record.passed else "FAIL"
            status_color = "green" if record.passed else "red"

            click.echo(f"\n[{record.timestamp}] ", nl=False)
            click.secho(f"{status}", fg=status_color, nl=False)
            click.echo(f" | {record.table_name} | {record.check_type}")

            if record.message:
                click.echo(f"  Message: {record.message}")
            if record.metric_value is not None:
                click.echo(f"  Metric: {record.metric_value}", nl=False)
                if record.threshold is not None:
                    click.echo(f" (threshold: {record.threshold})")
                else:
                    click.echo()

    metrics_store.close()


@main.command()
@click.option(
    "-c", "--config", "config_path",
    type=click.Path(exists=True),
    help="Path to configuration file",
)
@click.option(
    "-t", "--table",
    required=True,
    help="Table name",
)
@click.option(
    "--check-type",
    required=True,
    help="Check type to analyze",
)
@click.option(
    "--column",
    help="Column name (for column-specific checks)",
)
@click.option(
    "-d", "--days",
    default=14,
    type=int,
    help="Number of days to analyze",
)
@click.option(
    "--json", "json_output",
    is_flag=True,
    help="Output as JSON",
)
@click.pass_context
def trend(
    ctx: click.Context,
    config_path: str | None,
    table: str,
    check_type: str,
    column: str | None,
    days: int,
    json_output: bool,
) -> None:
    """Analyze metric trends over time.

    Example:
        dq trend --table orders --check-type null_rate_exceeded --column amount
    """
    config = Config.from_file(config_path) if config_path else Config()
    metrics_store = MetricsStore(config=config.metrics)

    trend_data = metrics_store.get_trend(
        table_name=table,
        check_type=check_type,
        column_name=column,
        days=days,
    )

    if json_output:
        click.echo(json.dumps(trend_data, indent=2))
    else:
        click.secho(f"\n{'='*60}", bold=True)
        click.secho("Trend Analysis", bold=True)
        click.secho(f"{'='*60}", bold=True)

        click.echo(f"Table: {table}")
        click.echo(f"Check Type: {check_type}")
        if column:
            click.echo(f"Column: {column}")
        click.echo(f"Period: {days} days")

        click.echo(f"\nTrend: ", nl=False)
        trend_dir = trend_data.get("trend", "unknown")
        if trend_dir == "increasing":
            click.secho(trend_dir, fg="red", bold=True)
        elif trend_dir == "decreasing":
            click.secho(trend_dir, fg="green", bold=True)
        elif trend_dir == "stable":
            click.secho(trend_dir, fg="blue", bold=True)
        else:
            click.echo(trend_dir)

        if "data_points" in trend_data:
            click.echo(f"Data Points: {trend_data['data_points']}")
        if "current_value" in trend_data and trend_data["current_value"] is not None:
            click.echo(f"Current Value: {trend_data['current_value']:.4f}")
        if "mean" in trend_data:
            click.echo(f"Mean: {trend_data['mean']:.4f}")
        if "std" in trend_data:
            click.echo(f"Std Dev: {trend_data['std']:.4f}")

    metrics_store.close()


@main.command()
@click.option(
    "-c", "--config", "config_path",
    type=click.Path(exists=True),
    help="Path to configuration file",
)
@click.pass_context
def cleanup(ctx: click.Context, config_path: str | None) -> None:
    """Clean up old records from the metrics store.

    Removes records older than the configured retention period.
    """
    config = Config.from_file(config_path) if config_path else Config()
    metrics_store = MetricsStore(config=config.metrics)

    deleted = metrics_store.cleanup()
    click.echo(f"Deleted {deleted} records older than {metrics_store.retention_days} days.")

    metrics_store.close()


@main.command()
@click.option(
    "-o", "--output",
    required=True,
    type=click.Path(),
    help="Output path for the configuration file",
)
@click.option(
    "-f", "--format",
    "output_format",
    type=click.Choice(["yaml", "json"]),
    default="yaml",
    help="Output format",
)
def init(output: str, output_format: str) -> None:
    """Generate a sample configuration file.

    Creates a template configuration with example table definitions
    and default settings.

    Example:
        dq init --output checks.yaml
    """
    from data_doctor.config import (
        AlertConfig,
        AnomalyConfig,
        ColumnConfig,
        DistributionCheck,
        FreshnessCheck,
        MetricsConfig,
        NullRateCheck,
        TableConfig,
        VolumeCheck,
    )

    # Create sample configuration
    sample_config = Config(
        tables={
            "orders": TableConfig(
                columns=[
                    ColumnConfig(
                        name="order_id",
                        type="string",
                        nullable=False,
                        unique=True,
                    ),
                    ColumnConfig(
                        name="customer_id",
                        type="string",
                        nullable=False,
                    ),
                    ColumnConfig(
                        name="amount",
                        type="float",
                        nullable=False,
                        min=0,
                    ),
                    ColumnConfig(
                        name="status",
                        type="string",
                        nullable=False,
                        allowed_values=["pending", "completed", "cancelled"],
                    ),
                    ColumnConfig(
                        name="created_at",
                        type="datetime",
                        nullable=False,
                    ),
                ],
                anomaly_checks=AnomalyConfig(
                    volume=VolumeCheck(
                        enabled=True,
                        min_rows=100,
                        max_rows=1000000,
                    ),
                    freshness=FreshnessCheck(
                        enabled=True,
                        column="created_at",
                        max_age_hours=24.0,
                    ),
                    distribution=DistributionCheck(
                        enabled=True,
                        columns=["amount"],
                    ),
                    null_rate=NullRateCheck(
                        enabled=True,
                        max_null_pct=5.0,
                    ),
                ),
                severity="high",
            ),
        },
        alerts=AlertConfig(),
        metrics=MetricsConfig(),
    )

    output_path = Path(output)
    if output_format == "yaml" or output_path.suffix in (".yml", ".yaml"):
        sample_config.to_yaml(output_path)
    else:
        sample_config.to_json(output_path)

    click.echo(f"Sample configuration written to: {output}")


@main.command()
@click.option(
    "-c", "--config", "config_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to configuration file to validate",
)
def validate_config(config_path: str) -> None:
    """Validate a configuration file.

    Checks that the configuration file is valid and can be loaded.

    Example:
        dq validate-config --config checks.yaml
    """
    try:
        config = Config.from_file(config_path)
        click.secho("Configuration is valid!", fg="green", bold=True)
        click.echo(f"\nTables defined: {len(config.tables)}")
        for name, table in config.tables.items():
            click.echo(f"  - {name}: {len(table.columns)} columns")
    except Exception as e:
        click.secho(f"Configuration error: {e}", fg="red", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

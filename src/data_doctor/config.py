"""Configuration module for Data Doctor.

Handles loading and validating configuration from YAML/JSON files.
Uses Pydantic for schema validation of configuration itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class ColumnConfig(BaseModel):
    """Configuration for a single column in a table schema."""

    name: str
    type: Literal["string", "int", "float", "bool", "datetime", "date"]
    nullable: bool = True
    unique: bool = False
    min: float | None = None
    max: float | None = None
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    allowed_values: list[Any] | None = None

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        valid_types = {"string", "int", "float", "bool", "datetime", "date"}
        if v not in valid_types:
            raise ValueError(f"type must be one of {valid_types}")
        return v


class VolumeCheck(BaseModel):
    """Configuration for volume (row count) checks."""

    enabled: bool = True
    min_rows: int | None = None
    max_rows: int | None = None
    # Use historical average +/- N standard deviations
    use_historical: bool = False
    std_devs: float = 3.0


class FreshnessCheck(BaseModel):
    """Configuration for data freshness checks."""

    enabled: bool = True
    # Column to check for freshness (typically a timestamp)
    column: str | None = None
    # Maximum age in hours
    max_age_hours: float = 24.0


class DistributionCheck(BaseModel):
    """Configuration for distribution checks on numeric columns."""

    enabled: bool = True
    # Columns to check (empty means all numeric columns)
    columns: list[str] = Field(default_factory=list)
    # Alert if mean drifts more than N std devs from historical
    mean_std_devs: float = 3.0
    # Alert if stddev changes by more than this percentage
    stddev_change_pct: float = 50.0


class NullRateCheck(BaseModel):
    """Configuration for null rate monitoring."""

    enabled: bool = True
    # Columns to monitor (empty means all columns)
    columns: list[str] = Field(default_factory=list)
    # Alert if null rate exceeds this percentage
    max_null_pct: float = 10.0
    # Alert if null rate increases by this percentage from historical
    increase_threshold_pct: float = 5.0


class AnomalyConfig(BaseModel):
    """Configuration for anomaly detection checks."""

    volume: VolumeCheck = Field(default_factory=VolumeCheck)
    freshness: FreshnessCheck = Field(default_factory=FreshnessCheck)
    distribution: DistributionCheck = Field(default_factory=DistributionCheck)
    null_rate: NullRateCheck = Field(default_factory=NullRateCheck)


class TableConfig(BaseModel):
    """Configuration for a single table."""

    columns: list[ColumnConfig] = Field(default_factory=list)
    anomaly_checks: AnomalyConfig = Field(default_factory=AnomalyConfig)
    # Allow schema drift (new columns won't fail validation)
    allow_schema_drift: bool = False
    # Severity level for alerts
    severity: Literal["low", "medium", "high", "critical"] = "medium"


class SlackAlertConfig(BaseModel):
    """Configuration for Slack alerts."""

    enabled: bool = False
    webhook_url: str | None = None
    channel: str | None = None
    mention_users: list[str] = Field(default_factory=list)


class EmailAlertConfig(BaseModel):
    """Configuration for email alerts."""

    enabled: bool = False
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    from_address: str | None = None
    to_addresses: list[str] = Field(default_factory=list)


class WebhookAlertConfig(BaseModel):
    """Configuration for generic webhook alerts (Discord, PagerDuty, etc.)."""

    enabled: bool = False
    url: str | None = None
    method: Literal["POST", "PUT"] = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    # Template for the payload (supports {message}, {severity}, {table}, etc.)
    payload_template: dict[str, Any] | None = None


class AlertConfig(BaseModel):
    """Configuration for all alert channels."""

    slack: SlackAlertConfig = Field(default_factory=SlackAlertConfig)
    email: EmailAlertConfig = Field(default_factory=EmailAlertConfig)
    webhook: WebhookAlertConfig = Field(default_factory=WebhookAlertConfig)
    # Minimum severity to trigger alerts
    min_severity: Literal["low", "medium", "high", "critical"] = "medium"
    # Send daily digest instead of real-time alerts
    daily_digest: bool = False
    # Time to send daily digest (24-hour format)
    digest_time: str = "09:00"


class MetricsConfig(BaseModel):
    """Configuration for the metrics store."""

    # Backend type
    backend: Literal["sqlite", "duckdb"] = "sqlite"
    # Path to the database file
    db_path: str = ".dq_metrics/metrics.db"
    # Number of days to retain metrics
    retention_days: int = 90


class Config(BaseModel):
    """Root configuration for Data Doctor."""

    # Table configurations keyed by table name
    tables: dict[str, TableConfig] = Field(default_factory=dict)
    # Alert configuration
    alerts: AlertConfig = Field(default_factory=AlertConfig)
    # Metrics store configuration
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load configuration from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            data = yaml.safe_load(f)

        return cls.model_validate(data or {})

    @classmethod
    def from_json(cls, path: str | Path) -> Config:
        """Load configuration from a JSON file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            data = json.load(f)

        return cls.model_validate(data or {})

    @classmethod
    def from_file(cls, path: str | Path) -> Config:
        """Load configuration from a file (auto-detects format)."""
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix in (".yml", ".yaml"):
            return cls.from_yaml(path)
        elif suffix == ".json":
            return cls.from_json(path)
        else:
            raise ValueError(f"Unsupported config file format: {suffix}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Load configuration from a dictionary."""
        return cls.model_validate(data)

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to a YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)

    def to_json(self, path: str | Path) -> None:
        """Save configuration to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(self.model_dump(), f, indent=2)

    def get_table_config(self, table_name: str) -> TableConfig | None:
        """Get configuration for a specific table."""
        return self.tables.get(table_name)

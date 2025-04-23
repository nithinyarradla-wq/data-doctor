"""Tests for the configuration module."""

import tempfile
from pathlib import Path

import pytest

from data_doctor.config import (
    AlertConfig,
    AnomalyConfig,
    ColumnConfig,
    Config,
    MetricsConfig,
    TableConfig,
)


class TestColumnConfig:
    """Tests for ColumnConfig class."""

    def test_create_basic_column(self):
        """Test creating a basic column configuration."""
        col = ColumnConfig(name="id", type="string")
        assert col.name == "id"
        assert col.type == "string"
        assert col.nullable is True
        assert col.unique is False

    def test_create_column_with_constraints(self):
        """Test creating a column with all constraints."""
        col = ColumnConfig(
            name="amount",
            type="float",
            nullable=False,
            min=0,
            max=1000,
        )
        assert col.nullable is False
        assert col.min == 0
        assert col.max == 1000

    def test_invalid_type(self):
        """Test that invalid types raise an error."""
        with pytest.raises(ValueError):
            ColumnConfig(name="col", type="invalid_type")

    def test_allowed_values(self):
        """Test allowed_values constraint."""
        col = ColumnConfig(
            name="status",
            type="string",
            allowed_values=["a", "b", "c"],
        )
        assert col.allowed_values == ["a", "b", "c"]


class TestTableConfig:
    """Tests for TableConfig class."""

    def test_create_table_config(self):
        """Test creating a table configuration."""
        config = TableConfig(
            columns=[
                ColumnConfig(name="id", type="string"),
                ColumnConfig(name="value", type="float"),
            ],
            severity="high",
        )
        assert len(config.columns) == 2
        assert config.severity == "high"
        assert config.allow_schema_drift is False

    def test_default_anomaly_checks(self):
        """Test that default anomaly checks are created."""
        config = TableConfig(columns=[])
        assert config.anomaly_checks is not None
        assert config.anomaly_checks.volume.enabled is True


class TestConfig:
    """Tests for Config class."""

    def test_create_empty_config(self):
        """Test creating an empty configuration."""
        config = Config()
        assert config.tables == {}
        assert config.alerts is not None
        assert config.metrics is not None

    def test_create_config_with_tables(self):
        """Test creating a configuration with tables."""
        config = Config(
            tables={
                "orders": TableConfig(
                    columns=[
                        ColumnConfig(name="order_id", type="string"),
                    ]
                ),
            }
        )
        assert "orders" in config.tables
        assert len(config.tables["orders"].columns) == 1

    def test_get_table_config(self):
        """Test getting a specific table configuration."""
        config = Config(
            tables={
                "orders": TableConfig(columns=[]),
                "customers": TableConfig(columns=[]),
            }
        )

        orders = config.get_table_config("orders")
        assert orders is not None

        nonexistent = config.get_table_config("nonexistent")
        assert nonexistent is None

    def test_load_from_yaml(self):
        """Test loading configuration from YAML."""
        yaml_content = """
tables:
  orders:
    columns:
      - name: order_id
        type: string
        nullable: false
        unique: true
      - name: amount
        type: float
        min: 0
    severity: high
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()

            config = Config.from_yaml(f.name)

            assert "orders" in config.tables
            assert len(config.tables["orders"].columns) == 2
            assert config.tables["orders"].severity == "high"

            Path(f.name).unlink()

    def test_load_from_json(self):
        """Test loading configuration from JSON."""
        json_content = """
{
    "tables": {
        "orders": {
            "columns": [
                {"name": "order_id", "type": "string", "nullable": false}
            ]
        }
    }
}
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write(json_content)
            f.flush()

            config = Config.from_json(f.name)

            assert "orders" in config.tables

            Path(f.name).unlink()

    def test_load_from_file_yaml(self):
        """Test auto-detecting YAML format."""
        yaml_content = "tables: {}"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write(yaml_content)
            f.flush()

            config = Config.from_file(f.name)
            assert config.tables == {}

            Path(f.name).unlink()

    def test_save_to_yaml(self):
        """Test saving configuration to YAML."""
        config = Config(
            tables={
                "test": TableConfig(
                    columns=[ColumnConfig(name="id", type="string")],
                ),
            }
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            config.to_yaml(f.name)

            # Reload and verify
            loaded = Config.from_yaml(f.name)
            assert "test" in loaded.tables

            Path(f.name).unlink()

    def test_save_to_json(self):
        """Test saving configuration to JSON."""
        config = Config(
            tables={
                "test": TableConfig(
                    columns=[ColumnConfig(name="id", type="string")],
                ),
            }
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            config.to_json(f.name)

            # Reload and verify
            loaded = Config.from_json(f.name)
            assert "test" in loaded.tables

            Path(f.name).unlink()

    def test_from_dict(self):
        """Test creating configuration from dictionary."""
        data = {
            "tables": {
                "orders": {
                    "columns": [
                        {"name": "id", "type": "string"},
                    ],
                },
            },
        }

        config = Config.from_dict(data)
        assert "orders" in config.tables


class TestAlertConfig:
    """Tests for AlertConfig class."""

    def test_default_alert_config(self):
        """Test default alert configuration."""
        config = AlertConfig()
        assert config.min_severity == "medium"
        assert config.daily_digest is False
        assert config.slack.enabled is False
        assert config.email.enabled is False
        assert config.webhook.enabled is False


class TestMetricsConfig:
    """Tests for MetricsConfig class."""

    def test_default_metrics_config(self):
        """Test default metrics configuration."""
        config = MetricsConfig()
        assert config.backend == "sqlite"
        assert config.db_path == ".dq_metrics/metrics.db"
        assert config.retention_days == 90

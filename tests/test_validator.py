"""Tests for the schema validator module."""

import pandas as pd
import pytest

from data_doctor.config import ColumnConfig, TableConfig
from data_doctor.validator import SchemaValidator, ValidationSeverity


@pytest.fixture
def sample_config():
    """Create a sample table configuration for testing."""
    return TableConfig(
        columns=[
            ColumnConfig(
                name="id",
                type="string",
                nullable=False,
                unique=True,
            ),
            ColumnConfig(
                name="amount",
                type="float",
                nullable=False,
                min=0,
                max=10000,
            ),
            ColumnConfig(
                name="status",
                type="string",
                nullable=False,
                allowed_values=["pending", "completed", "cancelled"],
            ),
            ColumnConfig(
                name="email",
                type="string",
                nullable=True,
                pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$",
            ),
        ],
        allow_schema_drift=False,
    )


@pytest.fixture
def valid_dataframe():
    """Create a valid DataFrame for testing."""
    return pd.DataFrame({
        "id": ["a1", "a2", "a3"],
        "amount": [100.0, 250.0, 500.0],
        "status": ["pending", "completed", "cancelled"],
        "email": ["test@example.com", "user@domain.org", None],
    })


class TestSchemaValidator:
    """Tests for SchemaValidator class."""

    def test_validate_valid_data(self, sample_config, valid_dataframe):
        """Test validation passes for valid data."""
        validator = SchemaValidator(sample_config)
        result = validator.validate(valid_dataframe, table_name="test_table")

        assert result.passed is True
        assert len(result.errors) == 0
        assert result.row_count == 3
        assert result.column_count == 4

    def test_validate_missing_column(self, sample_config):
        """Test validation fails when required column is missing."""
        df = pd.DataFrame({
            "id": ["a1", "a2"],
            "amount": [100.0, 200.0],
            # missing 'status' column
            "email": ["test@example.com", None],
        })

        validator = SchemaValidator(sample_config)
        result = validator.validate(df, table_name="test_table")

        assert result.passed is False
        assert len(result.errors) >= 1
        assert any(
            i.check_type == "missing_column" and i.column == "status"
            for i in result.issues
        )

    def test_validate_nullable_constraint(self, sample_config):
        """Test validation fails when non-nullable column has nulls."""
        df = pd.DataFrame({
            "id": ["a1", None, "a3"],  # null in non-nullable column
            "amount": [100.0, 200.0, 300.0],
            "status": ["pending", "completed", "cancelled"],
            "email": [None, None, None],
        })

        validator = SchemaValidator(sample_config)
        result = validator.validate(df, table_name="test_table")

        assert result.passed is False
        assert any(i.check_type == "nullable_violation" for i in result.issues)

    def test_validate_unique_constraint(self, sample_config):
        """Test validation fails when unique column has duplicates."""
        df = pd.DataFrame({
            "id": ["a1", "a1", "a3"],  # duplicate id
            "amount": [100.0, 200.0, 300.0],
            "status": ["pending", "completed", "cancelled"],
            "email": [None, None, None],
        })

        validator = SchemaValidator(sample_config)
        result = validator.validate(df, table_name="test_table")

        assert result.passed is False
        assert any(i.check_type == "unique_violation" for i in result.issues)

    def test_validate_min_max_constraint(self, sample_config):
        """Test validation fails when values exceed min/max."""
        df = pd.DataFrame({
            "id": ["a1", "a2", "a3"],
            "amount": [-10.0, 200.0, 15000.0],  # below min and above max
            "status": ["pending", "completed", "cancelled"],
            "email": [None, None, None],
        })

        validator = SchemaValidator(sample_config)
        result = validator.validate(df, table_name="test_table")

        assert result.passed is False
        assert any(i.check_type == "min_violation" for i in result.issues)
        assert any(i.check_type == "max_violation" for i in result.issues)

    def test_validate_allowed_values(self, sample_config):
        """Test validation fails for values not in allowed set."""
        df = pd.DataFrame({
            "id": ["a1", "a2", "a3"],
            "amount": [100.0, 200.0, 300.0],
            "status": ["pending", "invalid_status", "cancelled"],  # invalid value
            "email": [None, None, None],
        })

        validator = SchemaValidator(sample_config)
        result = validator.validate(df, table_name="test_table")

        assert result.passed is False
        assert any(i.check_type == "allowed_values_violation" for i in result.issues)

    def test_validate_pattern(self, sample_config):
        """Test validation fails for values not matching pattern."""
        df = pd.DataFrame({
            "id": ["a1", "a2", "a3"],
            "amount": [100.0, 200.0, 300.0],
            "status": ["pending", "completed", "cancelled"],
            "email": ["not_an_email", "user@domain.org", None],  # invalid email
        })

        validator = SchemaValidator(sample_config)
        result = validator.validate(df, table_name="test_table")

        assert result.passed is False
        assert any(i.check_type == "pattern_violation" for i in result.issues)

    def test_validate_schema_drift(self, sample_config):
        """Test validation detects unexpected columns."""
        df = pd.DataFrame({
            "id": ["a1", "a2"],
            "amount": [100.0, 200.0],
            "status": ["pending", "completed"],
            "email": [None, None],
            "unexpected_column": [1, 2],  # not in schema
        })

        validator = SchemaValidator(sample_config)
        result = validator.validate(df, table_name="test_table")

        assert result.passed is False
        assert any(i.check_type == "schema_drift" for i in result.issues)

    def test_validate_schema_drift_allowed(self):
        """Test validation allows drift when configured."""
        config = TableConfig(
            columns=[
                ColumnConfig(name="id", type="string", nullable=False),
            ],
            allow_schema_drift=True,
        )

        df = pd.DataFrame({
            "id": ["a1", "a2"],
            "extra_column": [1, 2],
        })

        validator = SchemaValidator(config)
        result = validator.validate(df, table_name="test_table")

        # Should pass, but have a warning
        assert result.passed is True
        assert any(
            i.check_type == "schema_drift" and i.severity == ValidationSeverity.WARNING
            for i in result.issues
        )

    def test_validate_type_mismatch(self, sample_config):
        """Test validation detects type mismatches."""
        df = pd.DataFrame({
            "id": ["a1", "a2"],
            "amount": ["not_a_float", "also_not"],  # wrong type
            "status": ["pending", "completed"],
            "email": [None, None],
        })

        validator = SchemaValidator(sample_config)
        result = validator.validate(df, table_name="test_table")

        assert result.passed is False
        assert any(i.check_type == "type_mismatch" for i in result.issues)

    def test_result_summary(self, sample_config, valid_dataframe):
        """Test result summary generation."""
        validator = SchemaValidator(sample_config)
        result = validator.validate(valid_dataframe, table_name="orders")

        summary = result.summary()
        assert "orders" in summary
        assert "PASSED" in summary

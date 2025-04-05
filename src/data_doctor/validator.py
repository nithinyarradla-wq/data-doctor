"""Schema validation module for Data Doctor.

Validates DataFrame schemas against expected column definitions,
including type checking, constraint validation, and schema drift detection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from data_doctor.config import ColumnConfig, TableConfig


class ValidationSeverity(str, Enum):
    """Severity level for validation issues."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class ValidationIssue:
    """Represents a single validation issue."""

    column: str | None
    message: str
    severity: ValidationSeverity
    check_type: str
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        prefix = f"[{self.severity.value.upper()}]"
        col_info = f" Column '{self.column}':" if self.column else ""
        return f"{prefix}{col_info} {self.message}"


@dataclass
class ValidationResult:
    """Result of a validation run."""

    table_name: str
    passed: bool
    issues: list[ValidationIssue] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    row_count: int = 0
    column_count: int = 0

    @property
    def errors(self) -> list[ValidationIssue]:
        """Get all error-level issues."""
        return [i for i in self.issues if i.severity == ValidationSeverity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Get all warning-level issues."""
        return [i for i in self.issues if i.severity == ValidationSeverity.WARNING]

    def summary(self) -> str:
        """Get a summary of the validation result."""
        status = "PASSED" if self.passed else "FAILED"
        return (
            f"Validation {status} for '{self.table_name}': "
            f"{len(self.errors)} errors, {len(self.warnings)} warnings, "
            f"{self.row_count} rows, {self.column_count} columns"
        )


class SchemaValidator:
    """Validates DataFrames against expected schema definitions."""

    # Mapping from config types to pandas dtype checks
    TYPE_MAPPING = {
        "string": ("object", "string", "str"),
        "int": ("int64", "int32", "int16", "int8", "Int64", "Int32", "Int16", "Int8"),
        "float": ("float64", "float32", "Float64", "Float32"),
        "bool": ("bool", "boolean"),
        "datetime": ("datetime64[ns]", "datetime64[ns, UTC]"),
        "date": ("datetime64[ns]", "object"),  # dates often stored as datetime or object
    }

    def __init__(self, table_config: TableConfig | None = None):
        """Initialize the validator.

        Args:
            table_config: Optional table configuration with column definitions.
        """
        self.table_config = table_config
        self._column_map: dict[str, ColumnConfig] = {}
        if table_config:
            self._column_map = {col.name: col for col in table_config.columns}

    def validate(
        self,
        df: pd.DataFrame,
        table_name: str = "unknown",
        table_config: TableConfig | None = None,
    ) -> ValidationResult:
        """Validate a DataFrame against the schema.

        Args:
            df: The DataFrame to validate.
            table_name: Name of the table being validated.
            table_config: Optional override for table configuration.

        Returns:
            ValidationResult with all issues found.
        """
        config = table_config or self.table_config
        if config:
            self._column_map = {col.name: col for col in config.columns}

        issues: list[ValidationIssue] = []
        result = ValidationResult(
            table_name=table_name,
            passed=True,
            issues=issues,
            row_count=len(df),
            column_count=len(df.columns),
        )

        if not config or not config.columns:
            return result

        # Check for missing columns
        issues.extend(self._check_missing_columns(df, config))

        # Check for unexpected columns (schema drift)
        issues.extend(self._check_schema_drift(df, config))

        # Validate each configured column
        for col_config in config.columns:
            if col_config.name in df.columns:
                issues.extend(self._validate_column(df, col_config))

        # Update result
        result.issues = issues
        result.passed = len([i for i in issues if i.severity == ValidationSeverity.ERROR]) == 0

        return result

    def _check_missing_columns(
        self, df: pd.DataFrame, config: TableConfig
    ) -> list[ValidationIssue]:
        """Check for columns defined in config but missing from DataFrame."""
        issues = []
        expected_columns = {col.name for col in config.columns}
        actual_columns = set(df.columns)
        missing = expected_columns - actual_columns

        for col_name in missing:
            issues.append(
                ValidationIssue(
                    column=col_name,
                    message=f"Column is missing from the data",
                    severity=ValidationSeverity.ERROR,
                    check_type="missing_column",
                )
            )

        return issues

    def _check_schema_drift(
        self, df: pd.DataFrame, config: TableConfig
    ) -> list[ValidationIssue]:
        """Check for unexpected columns not in the schema."""
        issues = []
        expected_columns = {col.name for col in config.columns}
        actual_columns = set(df.columns)
        unexpected = actual_columns - expected_columns

        for col_name in unexpected:
            severity = (
                ValidationSeverity.WARNING
                if config.allow_schema_drift
                else ValidationSeverity.ERROR
            )
            issues.append(
                ValidationIssue(
                    column=col_name,
                    message="Unexpected column not defined in schema (schema drift)",
                    severity=severity,
                    check_type="schema_drift",
                    details={"dtype": str(df[col_name].dtype)},
                )
            )

        return issues

    def _validate_column(
        self, df: pd.DataFrame, col_config: ColumnConfig
    ) -> list[ValidationIssue]:
        """Validate a single column against its configuration."""
        issues = []
        col_name = col_config.name
        series = df[col_name]

        # Type validation
        issues.extend(self._check_type(series, col_config))

        # Nullable validation
        issues.extend(self._check_nullable(series, col_config))

        # Unique validation
        issues.extend(self._check_unique(series, col_config))

        # Numeric range validation
        issues.extend(self._check_numeric_range(series, col_config))

        # String length validation
        issues.extend(self._check_string_length(series, col_config))

        # Pattern validation
        issues.extend(self._check_pattern(series, col_config))

        # Allowed values validation
        issues.extend(self._check_allowed_values(series, col_config))

        return issues

    def _check_type(
        self, series: pd.Series, col_config: ColumnConfig
    ) -> list[ValidationIssue]:
        """Check if column type matches expected type."""
        issues = []
        expected_types = self.TYPE_MAPPING.get(col_config.type, ())
        actual_type = str(series.dtype)

        if not any(expected in actual_type for expected in expected_types):
            issues.append(
                ValidationIssue(
                    column=col_config.name,
                    message=f"Type mismatch: expected '{col_config.type}', got '{actual_type}'",
                    severity=ValidationSeverity.ERROR,
                    check_type="type_mismatch",
                    details={
                        "expected_type": col_config.type,
                        "actual_type": actual_type,
                    },
                )
            )

        return issues

    def _check_nullable(
        self, series: pd.Series, col_config: ColumnConfig
    ) -> list[ValidationIssue]:
        """Check if non-nullable columns contain nulls."""
        issues = []

        if not col_config.nullable and series.isna().any():
            null_count = series.isna().sum()
            null_pct = (null_count / len(series)) * 100 if len(series) > 0 else 0
            issues.append(
                ValidationIssue(
                    column=col_config.name,
                    message=f"Column is not nullable but contains {null_count} null values ({null_pct:.2f}%)",
                    severity=ValidationSeverity.ERROR,
                    check_type="nullable_violation",
                    details={"null_count": int(null_count), "null_percentage": null_pct},
                )
            )

        return issues

    def _check_unique(
        self, series: pd.Series, col_config: ColumnConfig
    ) -> list[ValidationIssue]:
        """Check if unique columns contain duplicates."""
        issues = []

        if col_config.unique:
            # Exclude nulls from uniqueness check
            non_null = series.dropna()
            duplicate_count = non_null.duplicated().sum()
            if duplicate_count > 0:
                issues.append(
                    ValidationIssue(
                        column=col_config.name,
                        message=f"Column should be unique but contains {duplicate_count} duplicate values",
                        severity=ValidationSeverity.ERROR,
                        check_type="unique_violation",
                        details={"duplicate_count": int(duplicate_count)},
                    )
                )

        return issues

    def _check_numeric_range(
        self, series: pd.Series, col_config: ColumnConfig
    ) -> list[ValidationIssue]:
        """Check if numeric values are within expected range."""
        issues = []

        if col_config.type not in ("int", "float"):
            return issues

        if col_config.min is not None:
            below_min = series.dropna() < col_config.min
            if below_min.any():
                count = below_min.sum()
                min_val = series.dropna().min()
                issues.append(
                    ValidationIssue(
                        column=col_config.name,
                        message=f"{count} values below minimum {col_config.min} (min found: {min_val})",
                        severity=ValidationSeverity.ERROR,
                        check_type="min_violation",
                        details={
                            "violation_count": int(count),
                            "min_allowed": col_config.min,
                            "min_found": float(min_val),
                        },
                    )
                )

        if col_config.max is not None:
            above_max = series.dropna() > col_config.max
            if above_max.any():
                count = above_max.sum()
                max_val = series.dropna().max()
                issues.append(
                    ValidationIssue(
                        column=col_config.name,
                        message=f"{count} values above maximum {col_config.max} (max found: {max_val})",
                        severity=ValidationSeverity.ERROR,
                        check_type="max_violation",
                        details={
                            "violation_count": int(count),
                            "max_allowed": col_config.max,
                            "max_found": float(max_val),
                        },
                    )
                )

        return issues

    def _check_string_length(
        self, series: pd.Series, col_config: ColumnConfig
    ) -> list[ValidationIssue]:
        """Check if string lengths are within expected range."""
        issues = []

        if col_config.type != "string":
            return issues

        str_series = series.dropna().astype(str)

        if col_config.min_length is not None:
            lengths = str_series.str.len()
            too_short = lengths < col_config.min_length
            if too_short.any():
                count = too_short.sum()
                min_len = lengths.min()
                issues.append(
                    ValidationIssue(
                        column=col_config.name,
                        message=f"{count} values shorter than minimum length {col_config.min_length}",
                        severity=ValidationSeverity.ERROR,
                        check_type="min_length_violation",
                        details={
                            "violation_count": int(count),
                            "min_length_allowed": col_config.min_length,
                            "min_length_found": int(min_len),
                        },
                    )
                )

        if col_config.max_length is not None:
            lengths = str_series.str.len()
            too_long = lengths > col_config.max_length
            if too_long.any():
                count = too_long.sum()
                max_len = lengths.max()
                issues.append(
                    ValidationIssue(
                        column=col_config.name,
                        message=f"{count} values longer than maximum length {col_config.max_length}",
                        severity=ValidationSeverity.ERROR,
                        check_type="max_length_violation",
                        details={
                            "violation_count": int(count),
                            "max_length_allowed": col_config.max_length,
                            "max_length_found": int(max_len),
                        },
                    )
                )

        return issues

    def _check_pattern(
        self, series: pd.Series, col_config: ColumnConfig
    ) -> list[ValidationIssue]:
        """Check if string values match expected pattern."""
        issues = []

        if col_config.type != "string" or col_config.pattern is None:
            return issues

        try:
            pattern = re.compile(col_config.pattern)
        except re.error as e:
            issues.append(
                ValidationIssue(
                    column=col_config.name,
                    message=f"Invalid regex pattern in config: {e}",
                    severity=ValidationSeverity.WARNING,
                    check_type="invalid_pattern",
                )
            )
            return issues

        str_series = series.dropna().astype(str)
        matches = str_series.apply(lambda x: bool(pattern.match(x)))
        non_matches = ~matches

        if non_matches.any():
            count = non_matches.sum()
            # Get sample of non-matching values
            sample = str_series[non_matches].head(3).tolist()
            issues.append(
                ValidationIssue(
                    column=col_config.name,
                    message=f"{count} values do not match pattern '{col_config.pattern}'",
                    severity=ValidationSeverity.ERROR,
                    check_type="pattern_violation",
                    details={
                        "violation_count": int(count),
                        "pattern": col_config.pattern,
                        "sample_violations": sample,
                    },
                )
            )

        return issues

    def _check_allowed_values(
        self, series: pd.Series, col_config: ColumnConfig
    ) -> list[ValidationIssue]:
        """Check if values are in the allowed set."""
        issues = []

        if col_config.allowed_values is None:
            return issues

        allowed_set = set(col_config.allowed_values)
        actual_values = set(series.dropna().unique())
        invalid_values = actual_values - allowed_set

        if invalid_values:
            # Get counts for invalid values
            invalid_counts = series[series.isin(invalid_values)].value_counts().to_dict()
            issues.append(
                ValidationIssue(
                    column=col_config.name,
                    message=f"Found {len(invalid_values)} values not in allowed set",
                    severity=ValidationSeverity.ERROR,
                    check_type="allowed_values_violation",
                    details={
                        "allowed_values": list(allowed_set),
                        "invalid_values": {str(k): v for k, v in invalid_counts.items()},
                    },
                )
            )

        return issues

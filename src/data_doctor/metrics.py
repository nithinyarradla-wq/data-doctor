"""Quality metrics storage module for Data Doctor.

Provides persistent storage for quality check results using SQLite or DuckDB,
enabling trend analysis and historical comparisons.
"""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Literal

import pandas as pd

if TYPE_CHECKING:
    from data_doctor.config import MetricsConfig


@dataclass
class CheckRecord:
    """Record of a single check execution."""

    id: int | None
    table_name: str
    check_type: str
    column_name: str | None
    passed: bool
    metric_value: float | None
    threshold: float | None
    message: str | None
    details: dict[str, Any] | None
    timestamp: datetime

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "table_name": self.table_name,
            "check_type": self.check_type,
            "column_name": self.column_name,
            "passed": self.passed,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
            "message": self.message,
            "details": self.details,
            "timestamp": self.timestamp.isoformat(),
        }


class MetricsBackend(ABC):
    """Abstract base class for metrics storage backends."""

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the database schema."""
        pass

    @abstractmethod
    def insert_check(self, record: CheckRecord) -> int:
        """Insert a check record and return its ID."""
        pass

    @abstractmethod
    def get_checks(
        self,
        table_name: str | None = None,
        check_type: str | None = None,
        column_name: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        limit: int = 1000,
    ) -> list[CheckRecord]:
        """Query check records with optional filters."""
        pass

    @abstractmethod
    def get_metric_series(
        self,
        table_name: str,
        check_type: str,
        column_name: str | None = None,
        days: int = 30,
    ) -> pd.Series:
        """Get time series of metric values."""
        pass

    @abstractmethod
    def cleanup_old_records(self, retention_days: int) -> int:
        """Remove records older than retention period. Returns count deleted."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close database connection."""
        pass


class SQLiteBackend(MetricsBackend):
    """SQLite backend for metrics storage."""

    def __init__(self, db_path: str | Path):
        """Initialize SQLite backend.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        """Get or create database connection."""
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.db_path),
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
            )
            self._conn.row_factory = sqlite3.Row
        return self._conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        """Context manager for database transactions."""
        cursor = self.conn.cursor()
        try:
            yield cursor
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        finally:
            cursor.close()

    def initialize(self) -> None:
        """Create database tables if they don't exist."""
        with self.transaction() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS checks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    table_name TEXT NOT NULL,
                    check_type TEXT NOT NULL,
                    column_name TEXT,
                    passed INTEGER NOT NULL,
                    metric_value REAL,
                    threshold REAL,
                    message TEXT,
                    details TEXT,
                    timestamp TIMESTAMP NOT NULL
                )
            """)

            # Create indexes for common queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_checks_table_time
                ON checks (table_name, timestamp DESC)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_checks_type_time
                ON checks (check_type, timestamp DESC)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_checks_column_time
                ON checks (table_name, column_name, timestamp DESC)
            """)

    def insert_check(self, record: CheckRecord) -> int:
        """Insert a check record."""
        with self.transaction() as cursor:
            cursor.execute(
                """
                INSERT INTO checks
                (table_name, check_type, column_name, passed, metric_value,
                 threshold, message, details, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.table_name,
                    record.check_type,
                    record.column_name,
                    int(record.passed),
                    record.metric_value,
                    record.threshold,
                    record.message,
                    json.dumps(record.details) if record.details else None,
                    record.timestamp,
                ),
            )
            return cursor.lastrowid or 0

    def get_checks(
        self,
        table_name: str | None = None,
        check_type: str | None = None,
        column_name: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        limit: int = 1000,
    ) -> list[CheckRecord]:
        """Query check records with optional filters."""
        query = "SELECT * FROM checks WHERE 1=1"
        params: list[Any] = []

        if table_name:
            query += " AND table_name = ?"
            params.append(table_name)
        if check_type:
            query += " AND check_type = ?"
            params.append(check_type)
        if column_name:
            query += " AND column_name = ?"
            params.append(column_name)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self.transaction() as cursor:
            cursor.execute(query, params)
            rows = cursor.fetchall()

        records = []
        for row in rows:
            records.append(
                CheckRecord(
                    id=row["id"],
                    table_name=row["table_name"],
                    check_type=row["check_type"],
                    column_name=row["column_name"],
                    passed=bool(row["passed"]),
                    metric_value=row["metric_value"],
                    threshold=row["threshold"],
                    message=row["message"],
                    details=json.loads(row["details"]) if row["details"] else None,
                    timestamp=row["timestamp"],
                )
            )
        return records

    def get_metric_series(
        self,
        table_name: str,
        check_type: str,
        column_name: str | None = None,
        days: int = 30,
    ) -> pd.Series:
        """Get time series of metric values."""
        start_date = datetime.utcnow() - timedelta(days=days)

        query = """
            SELECT timestamp, metric_value
            FROM checks
            WHERE table_name = ? AND check_type = ? AND timestamp >= ?
        """
        params: list[Any] = [table_name, check_type, start_date]

        if column_name:
            query += " AND column_name = ?"
            params.append(column_name)

        query += " ORDER BY timestamp"

        with self.transaction() as cursor:
            cursor.execute(query, params)
            rows = cursor.fetchall()

        if not rows:
            return pd.Series(dtype=float)

        data = [(row["timestamp"], row["metric_value"]) for row in rows]
        df = pd.DataFrame(data, columns=["timestamp", "value"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df.set_index("timestamp")["value"]

    def cleanup_old_records(self, retention_days: int) -> int:
        """Remove records older than retention period."""
        cutoff = datetime.utcnow() - timedelta(days=retention_days)

        with self.transaction() as cursor:
            cursor.execute("DELETE FROM checks WHERE timestamp < ?", (cutoff,))
            return cursor.rowcount

    def close(self) -> None:
        """Close database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None


class DuckDBBackend(MetricsBackend):
    """DuckDB backend for metrics storage (optional, requires duckdb package)."""

    def __init__(self, db_path: str | Path):
        """Initialize DuckDB backend.

        Args:
            db_path: Path to the DuckDB database file.
        """
        try:
            import duckdb
        except ImportError:
            raise ImportError(
                "DuckDB backend requires the 'duckdb' package. "
                "Install it with: pip install data-doctor[duckdb]"
            )

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self.db_path))

    def initialize(self) -> None:
        """Create database tables if they don't exist."""
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS checks (
                id INTEGER PRIMARY KEY,
                table_name VARCHAR NOT NULL,
                check_type VARCHAR NOT NULL,
                column_name VARCHAR,
                passed BOOLEAN NOT NULL,
                metric_value DOUBLE,
                threshold DOUBLE,
                message VARCHAR,
                details VARCHAR,
                timestamp TIMESTAMP NOT NULL
            )
        """)

        # Create sequence for auto-increment
        try:
            self._conn.execute("CREATE SEQUENCE IF NOT EXISTS checks_id_seq")
        except Exception:
            pass  # Sequence may already exist

    def insert_check(self, record: CheckRecord) -> int:
        """Insert a check record."""
        result = self._conn.execute(
            """
            INSERT INTO checks
            (id, table_name, check_type, column_name, passed, metric_value,
             threshold, message, details, timestamp)
            VALUES (nextval('checks_id_seq'), ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            [
                record.table_name,
                record.check_type,
                record.column_name,
                record.passed,
                record.metric_value,
                record.threshold,
                record.message,
                json.dumps(record.details) if record.details else None,
                record.timestamp,
            ],
        ).fetchone()
        return result[0] if result else 0

    def get_checks(
        self,
        table_name: str | None = None,
        check_type: str | None = None,
        column_name: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        limit: int = 1000,
    ) -> list[CheckRecord]:
        """Query check records with optional filters."""
        conditions = ["1=1"]
        params: list[Any] = []

        if table_name:
            conditions.append("table_name = ?")
            params.append(table_name)
        if check_type:
            conditions.append("check_type = ?")
            params.append(check_type)
        if column_name:
            conditions.append("column_name = ?")
            params.append(column_name)
        if start_date:
            conditions.append("timestamp >= ?")
            params.append(start_date)
        if end_date:
            conditions.append("timestamp <= ?")
            params.append(end_date)

        query = f"""
            SELECT * FROM checks
            WHERE {' AND '.join(conditions)}
            ORDER BY timestamp DESC
            LIMIT ?
        """
        params.append(limit)

        rows = self._conn.execute(query, params).fetchall()
        columns = [
            "id", "table_name", "check_type", "column_name", "passed",
            "metric_value", "threshold", "message", "details", "timestamp"
        ]

        records = []
        for row in rows:
            row_dict = dict(zip(columns, row))
            records.append(
                CheckRecord(
                    id=row_dict["id"],
                    table_name=row_dict["table_name"],
                    check_type=row_dict["check_type"],
                    column_name=row_dict["column_name"],
                    passed=bool(row_dict["passed"]),
                    metric_value=row_dict["metric_value"],
                    threshold=row_dict["threshold"],
                    message=row_dict["message"],
                    details=json.loads(row_dict["details"]) if row_dict["details"] else None,
                    timestamp=row_dict["timestamp"],
                )
            )
        return records

    def get_metric_series(
        self,
        table_name: str,
        check_type: str,
        column_name: str | None = None,
        days: int = 30,
    ) -> pd.Series:
        """Get time series of metric values."""
        start_date = datetime.utcnow() - timedelta(days=days)

        conditions = [
            "table_name = ?",
            "check_type = ?",
            "timestamp >= ?",
        ]
        params: list[Any] = [table_name, check_type, start_date]

        if column_name:
            conditions.append("column_name = ?")
            params.append(column_name)

        query = f"""
            SELECT timestamp, metric_value
            FROM checks
            WHERE {' AND '.join(conditions)}
            ORDER BY timestamp
        """

        df = self._conn.execute(query, params).fetchdf()
        if df.empty:
            return pd.Series(dtype=float)

        return df.set_index("timestamp")["metric_value"]

    def cleanup_old_records(self, retention_days: int) -> int:
        """Remove records older than retention period."""
        cutoff = datetime.utcnow() - timedelta(days=retention_days)

        # Get count first
        count = self._conn.execute(
            "SELECT COUNT(*) FROM checks WHERE timestamp < ?", [cutoff]
        ).fetchone()[0]

        self._conn.execute("DELETE FROM checks WHERE timestamp < ?", [cutoff])
        return count

    def close(self) -> None:
        """Close database connection."""
        self._conn.close()


class MetricsStore:
    """High-level interface for storing and querying quality metrics."""

    def __init__(
        self,
        backend: Literal["sqlite", "duckdb"] = "sqlite",
        db_path: str = ".dq_metrics/metrics.db",
        config: MetricsConfig | None = None,
    ):
        """Initialize the metrics store.

        Args:
            backend: Backend type ("sqlite" or "duckdb").
            db_path: Path to the database file.
            config: Optional MetricsConfig to override defaults.
        """
        if config:
            backend = config.backend
            db_path = config.db_path

        self.backend_type = backend
        self.db_path = db_path
        self.retention_days = config.retention_days if config else 90

        if backend == "sqlite":
            self._backend: MetricsBackend = SQLiteBackend(db_path)
        elif backend == "duckdb":
            self._backend = DuckDBBackend(db_path)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        self._backend.initialize()

    def log_check(
        self,
        table_name: str,
        check_type: str,
        passed: bool,
        column_name: str | None = None,
        metric_value: float | None = None,
        threshold: float | None = None,
        message: str | None = None,
        details: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Log a check result.

        Args:
            table_name: Name of the table checked.
            check_type: Type of check performed.
            passed: Whether the check passed.
            column_name: Optional column name for column-specific checks.
            metric_value: Optional metric value from the check.
            threshold: Optional threshold used for the check.
            message: Optional message describing the result.
            details: Optional additional details as a dictionary.
            timestamp: Optional timestamp (defaults to now).

        Returns:
            ID of the inserted record.
        """
        record = CheckRecord(
            id=None,
            table_name=table_name,
            check_type=check_type,
            column_name=column_name,
            passed=passed,
            metric_value=metric_value,
            threshold=threshold,
            message=message,
            details=details,
            timestamp=timestamp or datetime.utcnow(),
        )
        return self._backend.insert_check(record)

    def log_validation_result(
        self,
        result: Any,  # ValidationResult from validator module
    ) -> list[int]:
        """Log all issues from a ValidationResult.

        Args:
            result: ValidationResult object from schema validation.

        Returns:
            List of inserted record IDs.
        """
        from data_doctor.validator import ValidationResult, ValidationSeverity

        if not isinstance(result, ValidationResult):
            raise TypeError("Expected ValidationResult object")

        ids = []

        # Log overall result
        ids.append(
            self.log_check(
                table_name=result.table_name,
                check_type="schema_validation",
                passed=result.passed,
                metric_value=len(result.errors),
                message=result.summary(),
                details={
                    "row_count": result.row_count,
                    "column_count": result.column_count,
                    "error_count": len(result.errors),
                    "warning_count": len(result.warnings),
                },
                timestamp=result.timestamp,
            )
        )

        # Log individual issues
        for issue in result.issues:
            ids.append(
                self.log_check(
                    table_name=result.table_name,
                    check_type=issue.check_type,
                    column_name=issue.column,
                    passed=issue.severity != ValidationSeverity.ERROR,
                    message=issue.message,
                    details=issue.details,
                    timestamp=result.timestamp,
                )
            )

        return ids

    def log_anomaly_result(
        self,
        result: Any,  # AnomalyResult from anomaly module
    ) -> list[int]:
        """Log all alerts from an AnomalyResult.

        Args:
            result: AnomalyResult object from anomaly detection.

        Returns:
            List of inserted record IDs.
        """
        from data_doctor.anomaly import AnomalyResult, AnomalySeverity

        if not isinstance(result, AnomalyResult):
            raise TypeError("Expected AnomalyResult object")

        ids = []

        # Log overall result
        ids.append(
            self.log_check(
                table_name=result.table_name,
                check_type="anomaly_detection",
                passed=result.passed,
                metric_value=len(result.alerts),
                message=result.summary(),
                details={
                    "checks_run": result.checks_run,
                    "checks_passed": result.checks_passed,
                    "alert_count": len(result.alerts),
                    "critical_count": len(result.critical_alerts),
                    "high_count": len(result.high_alerts),
                },
                timestamp=result.timestamp,
            )
        )

        # Log individual alerts
        for alert in result.alerts:
            ids.append(
                self.log_check(
                    table_name=result.table_name,
                    check_type=alert.check_type,
                    column_name=alert.column,
                    passed=alert.severity not in (AnomalySeverity.CRITICAL, AnomalySeverity.HIGH),
                    metric_value=alert.current_value,
                    threshold=alert.threshold,
                    message=alert.message,
                    details=alert.details,
                    timestamp=result.timestamp,
                )
            )

        return ids

    def get_checks(
        self,
        table_name: str | None = None,
        check_type: str | None = None,
        column_name: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        limit: int = 1000,
    ) -> list[CheckRecord]:
        """Query check records with optional filters."""
        return self._backend.get_checks(
            table_name=table_name,
            check_type=check_type,
            column_name=column_name,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )

    def get_historical_volumes(
        self,
        table_name: str,
        days: int = 30,
    ) -> pd.Series:
        """Get historical row counts for volume checks.

        Args:
            table_name: Name of the table.
            days: Number of days of history.

        Returns:
            Series of row counts indexed by timestamp.
        """
        records = self.get_checks(
            table_name=table_name,
            check_type="schema_validation",
            start_date=datetime.utcnow() - timedelta(days=days),
        )

        if not records:
            return pd.Series(dtype=float)

        data = [
            (r.timestamp, r.details.get("row_count", 0) if r.details else 0)
            for r in records
        ]
        df = pd.DataFrame(data, columns=["timestamp", "row_count"])
        return df.set_index("timestamp")["row_count"]

    def get_historical_null_rates(
        self,
        table_name: str,
        column_name: str,
        days: int = 14,
    ) -> pd.Series | None:
        """Get historical null rates for a column.

        Args:
            table_name: Name of the table.
            column_name: Name of the column.
            days: Number of days of history.

        Returns:
            Series of null percentages indexed by timestamp, or None if no data.
        """
        return self._backend.get_metric_series(
            table_name=table_name,
            check_type="null_rate_exceeded",
            column_name=column_name,
            days=days,
        )

    def get_historical_stats(
        self,
        table_name: str,
        column_name: str,
        days: int = 30,
    ) -> pd.DataFrame | None:
        """Get historical statistics for a numeric column.

        Args:
            table_name: Name of the table.
            column_name: Name of the column.
            days: Number of days of history.

        Returns:
            DataFrame with mean and std columns, or None if no data.
        """
        records = self.get_checks(
            table_name=table_name,
            check_type="distribution_stats",
            column_name=column_name,
            start_date=datetime.utcnow() - timedelta(days=days),
        )

        if not records:
            return None

        data = []
        for r in records:
            if r.details:
                data.append({
                    "timestamp": r.timestamp,
                    "mean": r.details.get("mean"),
                    "std": r.details.get("std"),
                })

        if not data:
            return None

        df = pd.DataFrame(data)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df.set_index("timestamp")

    def get_failure_rate(
        self,
        table_name: str | None = None,
        check_type: str | None = None,
        days: int = 7,
    ) -> float:
        """Get the failure rate for checks over a time period.

        Args:
            table_name: Optional filter by table name.
            check_type: Optional filter by check type.
            days: Number of days to consider.

        Returns:
            Failure rate as a percentage (0-100).
        """
        records = self.get_checks(
            table_name=table_name,
            check_type=check_type,
            start_date=datetime.utcnow() - timedelta(days=days),
        )

        if not records:
            return 0.0

        failures = sum(1 for r in records if not r.passed)
        return (failures / len(records)) * 100

    def get_trend(
        self,
        table_name: str,
        check_type: str,
        column_name: str | None = None,
        days: int = 14,
    ) -> dict[str, Any]:
        """Get trend analysis for a metric.

        Args:
            table_name: Name of the table.
            check_type: Type of check.
            column_name: Optional column name.
            days: Number of days to analyze.

        Returns:
            Dictionary with trend information.
        """
        series = self._backend.get_metric_series(
            table_name=table_name,
            check_type=check_type,
            column_name=column_name,
            days=days,
        )

        if len(series) < 2:
            return {"trend": "insufficient_data", "data_points": len(series)}

        # Calculate simple linear regression slope
        x = range(len(series))
        y = series.values

        mean_x = sum(x) / len(x)
        mean_y = sum(y) / len(y)

        numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        denominator = sum((xi - mean_x) ** 2 for xi in x)

        if denominator == 0:
            slope = 0
        else:
            slope = numerator / denominator

        # Determine trend direction
        if abs(slope) < 0.001:
            direction = "stable"
        elif slope > 0:
            direction = "increasing"
        else:
            direction = "decreasing"

        return {
            "trend": direction,
            "slope": slope,
            "current_value": float(series.iloc[-1]) if len(series) > 0 else None,
            "start_value": float(series.iloc[0]) if len(series) > 0 else None,
            "data_points": len(series),
            "mean": float(series.mean()),
            "std": float(series.std()),
        }

    def cleanup(self) -> int:
        """Remove old records based on retention policy.

        Returns:
            Number of records deleted.
        """
        return self._backend.cleanup_old_records(self.retention_days)

    def close(self) -> None:
        """Close the database connection."""
        self._backend.close()

    def __enter__(self) -> MetricsStore:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.close()

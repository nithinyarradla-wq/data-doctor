# Data Doctor

A lightweight, config-driven data quality framework for Python.

Data Doctor helps you:
- **Validate** incoming data against expected schemas
- **Detect** anomalies (statistical outliers, unexpected nulls, volume spikes/drops)
- **Alert** when things go wrong (Slack, email, webhooks)
- **Track** quality metrics over time

Designed to be simple enough for a small team to deploy and maintain, without the complexity of enterprise solutions.

## Installation

```bash
pip install data-doctor
```

With optional dependencies:
```bash
pip install data-doctor[duckdb]     # For DuckDB metrics backend
pip install data-doctor[airflow]    # For Airflow integration
pip install data-doctor[dagster]    # For Dagster integration
pip install data-doctor[dev]        # For development
```

## Quick Start

### 1. Create a Configuration File

```yaml
# checks.yaml
tables:
  orders:
    columns:
      - name: order_id
        type: string
        nullable: false
        unique: true
      - name: amount
        type: float
        nullable: false
        min: 0
      - name: status
        type: string
        allowed_values: [pending, completed, cancelled]
      - name: created_at
        type: datetime
        nullable: false

    anomaly_checks:
      volume:
        enabled: true
        min_rows: 100
        max_rows: 1000000
      freshness:
        enabled: true
        column: created_at
        max_age_hours: 24
      null_rate:
        enabled: true
        max_null_pct: 5.0

alerts:
  min_severity: medium
  slack:
    enabled: true
    webhook_url: ${DQ_SLACK_WEBHOOK}

metrics:
  backend: sqlite
  db_path: .dq_metrics/metrics.db
```

### 2. Run Checks via CLI

```bash
# Run full validation and anomaly detection
dq check --config checks.yaml --source orders.csv --table orders

# Run only schema validation
dq validate --config checks.yaml --source orders.csv --table orders

# View check history
dq history --table orders --limit 10

# Analyze trends
dq trend --table orders --check-type null_rate_exceeded --days 14
```

### 3. Use in Python

```python
import pandas as pd
from data_doctor import Config, SchemaValidator, AnomalyDetector, MetricsStore

# Load configuration
config = Config.from_yaml("checks.yaml")
table_config = config.get_table_config("orders")

# Load your data
df = pd.read_csv("orders.csv")

# Validate schema
validator = SchemaValidator(table_config)
validation_result = validator.validate(df, table_name="orders")
print(validation_result.summary())

# Detect anomalies
detector = AnomalyDetector(table_config)
anomaly_result = detector.detect(df, table_name="orders")
print(anomaly_result.summary())

# Store metrics
with MetricsStore(config=config.metrics) as store:
    store.log_validation_result(validation_result)
    store.log_anomaly_result(anomaly_result)
```

## Features

### Schema Validation

- **Type checking**: Validate column types (string, int, float, bool, datetime, date)
- **Nullable constraints**: Ensure required columns have no nulls
- **Unique constraints**: Verify uniqueness for ID columns
- **Range validation**: Check min/max for numeric values
- **Length validation**: Validate string length constraints
- **Pattern matching**: Regex validation for emails, UUIDs, etc.
- **Allowed values**: Categorical column validation
- **Schema drift detection**: Alert on unexpected columns

### Anomaly Detection

- **Volume checks**: Row count within expected range or historical average
- **Freshness checks**: Data arrived within expected time window
- **Distribution checks**: Detect mean/stddev drift from historical
- **Null rate monitoring**: Alert if null percentage spikes
- **Outlier detection**: IQR-based outlier identification

### Metrics Store

- **SQLite backend**: Zero-config, file-based storage
- **DuckDB backend**: For analytics workloads (optional)
- **Trend analysis**: Track metrics over time
- **Failure rate tracking**: Monitor check reliability
- **Automatic cleanup**: Configurable retention period

### Alerting

- **Slack**: Rich message formatting with severity colors
- **Email**: HTML and plain text digests
- **Webhooks**: Discord, PagerDuty, custom endpoints
- **Severity filtering**: Only alert on important issues
- **Daily digest**: Batch alerts instead of real-time

## CLI Commands

```bash
# Generate sample configuration
dq init --output checks.yaml

# Validate configuration file
dq validate-config --config checks.yaml

# Run all checks
dq check --config checks.yaml --source data.csv --table orders

# Schema validation only
dq validate --config checks.yaml --source data.csv --table orders

# Anomaly detection only
dq detect --config checks.yaml --source data.csv --table orders

# View history
dq history --table orders --limit 20

# Analyze trends
dq trend --table orders --check-type null_rate_exceeded --days 14

# Clean up old metrics
dq cleanup --config checks.yaml
```

## Orchestrator Integration

### Apache Airflow

```python
from data_doctor.integrations.airflow import create_airflow_operator

def load_orders(**context):
    return pd.read_parquet(f"s3://bucket/orders/{context['ds']}.parquet")

check_orders = create_airflow_operator(
    task_id="check_orders_quality",
    config_path="/path/to/checks.yaml",
    table_name="orders",
    data_loader=load_orders,
)

# Add to your DAG
load_task >> check_orders >> transform_task
```

### Dagster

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

## Configuration Reference

### Column Configuration

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | Column name (required) |
| `type` | string | Data type: string, int, float, bool, datetime, date |
| `nullable` | bool | Allow null values (default: true) |
| `unique` | bool | Values must be unique (default: false) |
| `min` | float | Minimum value (numeric columns) |
| `max` | float | Maximum value (numeric columns) |
| `min_length` | int | Minimum string length |
| `max_length` | int | Maximum string length |
| `pattern` | string | Regex pattern for validation |
| `allowed_values` | list | List of valid values |

### Anomaly Checks

| Check | Description |
|-------|-------------|
| `volume` | Row count min/max and historical deviation |
| `freshness` | Maximum age of most recent timestamp |
| `distribution` | Mean/stddev drift detection |
| `null_rate` | Maximum null percentage and spike detection |

### Alert Channels

| Channel | Description |
|---------|-------------|
| `slack` | Slack incoming webhooks |
| `email` | SMTP email notifications |
| `webhook` | Generic HTTP webhooks |

## Development

```bash
# Clone the repository
git clone https://github.com/nithinyarradla/data-doctor.git
cd data-doctor

# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Format code
black src tests
ruff check src tests

# Type checking
mypy src
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

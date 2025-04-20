"""Apache Airflow integration for Data Doctor.

Provides operators and sensors for running data quality checks
in Airflow DAGs.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import pandas as pd

from data_doctor.integrations.core import CheckResult, DataQualityCheck

if TYPE_CHECKING:
    try:
        from airflow.models import BaseOperator
        from airflow.utils.context import Context
    except ImportError:
        pass


def create_airflow_operator(
    task_id: str,
    config_path: str | Path,
    table_name: str,
    data_loader: Callable[..., pd.DataFrame],
    fail_on_error: bool = True,
    store_metrics: bool = True,
    send_alerts: bool = True,
    **operator_kwargs: Any,
) -> "BaseOperator":
    """Create an Airflow operator for data quality checks.

    This function creates a PythonOperator that runs data quality checks.
    Use this when you want to integrate data quality checks into existing DAGs.

    Args:
        task_id: Unique task identifier.
        config_path: Path to the Data Doctor configuration file.
        table_name: Name of the table to check (as defined in config).
        data_loader: Callable that returns the DataFrame to check.
                    Can accept **context from Airflow.
        fail_on_error: Whether to fail the task on check failures.
        store_metrics: Whether to store metrics in the database.
        send_alerts: Whether to send alerts on failures.
        **operator_kwargs: Additional arguments passed to PythonOperator.

    Returns:
        Airflow PythonOperator instance.

    Example:
        ```python
        from data_doctor.integrations.airflow import create_airflow_operator

        def load_orders(**context):
            execution_date = context['execution_date']
            return pd.read_parquet(f"s3://bucket/orders/{execution_date.date()}.parquet")

        check_orders = create_airflow_operator(
            task_id="check_orders_quality",
            config_path="/path/to/checks.yaml",
            table_name="orders",
            data_loader=load_orders,
        )

        load_task >> check_orders >> transform_task
        ```
    """
    try:
        from airflow.operators.python import PythonOperator
    except ImportError:
        raise ImportError(
            "Airflow integration requires Apache Airflow. "
            "Install with: pip install data-doctor[airflow]"
        )

    def _run_check(**context: Any) -> dict[str, Any]:
        # Load the data
        df = data_loader(**context)

        # Run the check
        dq_check = DataQualityCheck(
            config_path=config_path,
            table_name=table_name,
            store_metrics=store_metrics,
            send_alerts=send_alerts,
            fail_on_error=fail_on_error,
        )

        try:
            result = dq_check.run(df)
            return result.to_dict()
        finally:
            dq_check.close()

    return PythonOperator(
        task_id=task_id,
        python_callable=_run_check,
        **operator_kwargs,
    )


class DataQualityOperator:
    """Airflow operator for running Data Doctor checks.

    This is a class-based approach that can be used as a template
    for creating custom operators.

    Example:
        ```python
        from data_doctor.integrations.airflow import DataQualityOperator

        class OrdersQualityCheck(DataQualityOperator):
            def load_data(self, context):
                date = context['ds']
                return pd.read_parquet(f"s3://bucket/orders/{date}.parquet")

        check_orders = OrdersQualityCheck(
            task_id="check_orders",
            config_path="checks.yaml",
            table_name="orders",
        )
        ```
    """

    def __init__(
        self,
        task_id: str,
        config_path: str | Path,
        table_name: str,
        fail_on_error: bool = True,
        store_metrics: bool = True,
        send_alerts: bool = True,
        **kwargs: Any,
    ):
        """Initialize the operator.

        Args:
            task_id: Unique task identifier.
            config_path: Path to configuration file.
            table_name: Table name to check.
            fail_on_error: Whether to fail on check failures.
            store_metrics: Whether to store metrics.
            send_alerts: Whether to send alerts.
            **kwargs: Additional operator arguments.
        """
        self.task_id = task_id
        self.config_path = config_path
        self.table_name = table_name
        self.fail_on_error = fail_on_error
        self.store_metrics = store_metrics
        self.send_alerts = send_alerts
        self._operator_kwargs = kwargs

    def load_data(self, context: dict[str, Any]) -> pd.DataFrame:
        """Load data to check. Override this in subclasses.

        Args:
            context: Airflow task context.

        Returns:
            DataFrame to check.
        """
        raise NotImplementedError("Subclasses must implement load_data()")

    def get_operator(self) -> "BaseOperator":
        """Get the Airflow operator instance.

        Returns:
            PythonOperator configured for this check.
        """
        return create_airflow_operator(
            task_id=self.task_id,
            config_path=self.config_path,
            table_name=self.table_name,
            data_loader=self.load_data,
            fail_on_error=self.fail_on_error,
            store_metrics=self.store_metrics,
            send_alerts=self.send_alerts,
            **self._operator_kwargs,
        )


def create_dq_dag(
    dag_id: str,
    config_path: str | Path,
    checks: list[dict[str, Any]],
    schedule: str | None = None,
    default_args: dict[str, Any] | None = None,
    **dag_kwargs: Any,
) -> Any:
    """Create a complete Airflow DAG for data quality checks.

    This is a convenience function for creating a DAG that runs
    multiple data quality checks.

    Args:
        dag_id: Unique DAG identifier.
        config_path: Path to Data Doctor configuration.
        checks: List of check configurations, each with:
            - table_name: Table to check
            - data_loader: Callable returning DataFrame
            - task_id: Optional custom task ID
        schedule: DAG schedule interval.
        default_args: Default arguments for the DAG.
        **dag_kwargs: Additional DAG arguments.

    Returns:
        Configured Airflow DAG.

    Example:
        ```python
        from data_doctor.integrations.airflow import create_dq_dag

        def load_orders():
            return pd.read_parquet("orders.parquet")

        def load_customers():
            return pd.read_parquet("customers.parquet")

        dag = create_dq_dag(
            dag_id="data_quality_checks",
            config_path="checks.yaml",
            checks=[
                {"table_name": "orders", "data_loader": load_orders},
                {"table_name": "customers", "data_loader": load_customers},
            ],
            schedule="0 8 * * *",  # Daily at 8am
        )
        ```
    """
    try:
        from airflow import DAG
    except ImportError:
        raise ImportError(
            "Airflow integration requires Apache Airflow. "
            "Install with: pip install data-doctor[airflow]"
        )

    default_args = default_args or {
        "retries": 1,
    }

    with DAG(
        dag_id=dag_id,
        schedule=schedule,
        default_args=default_args,
        catchup=False,
        **dag_kwargs,
    ) as dag:
        for check_config in checks:
            table_name = check_config["table_name"]
            data_loader = check_config["data_loader"]
            task_id = check_config.get("task_id", f"check_{table_name}")

            create_airflow_operator(
                task_id=task_id,
                config_path=config_path,
                table_name=table_name,
                data_loader=data_loader,
                fail_on_error=check_config.get("fail_on_error", True),
                store_metrics=check_config.get("store_metrics", True),
                send_alerts=check_config.get("send_alerts", True),
            )

    return dag

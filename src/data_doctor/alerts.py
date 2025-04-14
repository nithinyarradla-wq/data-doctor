"""Alerting module for Data Doctor.

Provides notification capabilities via webhooks (Slack, Discord, PagerDuty),
email, and logging for data quality issues.
"""

from __future__ import annotations

import json
import logging
import smtplib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import TYPE_CHECKING, Any, Literal

import requests

if TYPE_CHECKING:
    from data_doctor.anomaly import AnomalyAlert, AnomalyResult
    from data_doctor.config import AlertConfig
    from data_doctor.validator import ValidationIssue, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class AlertMessage:
    """Represents an alert message to be sent."""

    title: str
    message: str
    severity: Literal["low", "medium", "high", "critical"]
    table_name: str
    check_type: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "title": self.title,
            "message": self.message,
            "severity": self.severity,
            "table_name": self.table_name,
            "check_type": self.check_type,
            "timestamp": self.timestamp.isoformat(),
            "details": self.details,
        }


class AlertChannel(ABC):
    """Abstract base class for alert channels."""

    @abstractmethod
    def send(self, alert: AlertMessage) -> bool:
        """Send an alert message. Returns True if successful."""
        pass

    @abstractmethod
    def send_batch(self, alerts: list[AlertMessage]) -> bool:
        """Send multiple alert messages. Returns True if all successful."""
        pass


class LogChannel(AlertChannel):
    """Alert channel that logs to Python logging."""

    def __init__(self, logger_name: str = "data_doctor.alerts"):
        """Initialize log channel.

        Args:
            logger_name: Name of the logger to use.
        """
        self.logger = logging.getLogger(logger_name)

    def _get_log_level(self, severity: str) -> int:
        """Map severity to log level."""
        mapping = {
            "low": logging.INFO,
            "medium": logging.WARNING,
            "high": logging.ERROR,
            "critical": logging.CRITICAL,
        }
        return mapping.get(severity, logging.WARNING)

    def send(self, alert: AlertMessage) -> bool:
        """Log an alert message."""
        level = self._get_log_level(alert.severity)
        self.logger.log(
            level,
            "[%s] %s - %s: %s",
            alert.severity.upper(),
            alert.table_name,
            alert.title,
            alert.message,
        )
        return True

    def send_batch(self, alerts: list[AlertMessage]) -> bool:
        """Log multiple alert messages."""
        for alert in alerts:
            self.send(alert)
        return True


class SlackChannel(AlertChannel):
    """Alert channel for Slack webhooks."""

    def __init__(
        self,
        webhook_url: str,
        channel: str | None = None,
        mention_users: list[str] | None = None,
    ):
        """Initialize Slack channel.

        Args:
            webhook_url: Slack incoming webhook URL.
            channel: Optional channel override.
            mention_users: Optional list of user IDs to mention.
        """
        self.webhook_url = webhook_url
        self.channel = channel
        self.mention_users = mention_users or []

    def _format_message(self, alert: AlertMessage) -> dict[str, Any]:
        """Format alert as Slack message payload."""
        # Color based on severity
        colors = {
            "low": "#36a64f",  # green
            "medium": "#ff9800",  # orange
            "high": "#f44336",  # red
            "critical": "#9c27b0",  # purple
        }
        color = colors.get(alert.severity, "#ff9800")

        # Build mentions
        mentions = ""
        if alert.severity in ("high", "critical") and self.mention_users:
            mentions = " ".join(f"<@{u}>" for u in self.mention_users) + "\n"

        # Build attachment
        attachment = {
            "color": color,
            "title": f"[{alert.severity.upper()}] {alert.title}",
            "text": alert.message,
            "fields": [
                {"title": "Table", "value": alert.table_name, "short": True},
                {"title": "Check Type", "value": alert.check_type, "short": True},
                {
                    "title": "Timestamp",
                    "value": alert.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "short": True,
                },
            ],
            "footer": "Data Doctor",
            "ts": int(alert.timestamp.timestamp()),
        }

        # Add details as fields
        if alert.details:
            for key, value in list(alert.details.items())[:5]:  # Limit to 5 details
                attachment["fields"].append({
                    "title": key.replace("_", " ").title(),
                    "value": str(value),
                    "short": True,
                })

        payload: dict[str, Any] = {
            "text": mentions if mentions else None,
            "attachments": [attachment],
        }

        if self.channel:
            payload["channel"] = self.channel

        return payload

    def send(self, alert: AlertMessage) -> bool:
        """Send an alert to Slack."""
        try:
            payload = self._format_message(alert)
            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=10,
            )
            response.raise_for_status()
            return True
        except requests.RequestException as e:
            logger.error("Failed to send Slack alert: %s", e)
            return False

    def send_batch(self, alerts: list[AlertMessage]) -> bool:
        """Send multiple alerts to Slack as a single message."""
        if not alerts:
            return True

        try:
            # Group by severity for summary
            severity_counts = {}
            for alert in alerts:
                severity_counts[alert.severity] = severity_counts.get(alert.severity, 0) + 1

            summary = ", ".join(f"{count} {sev}" for sev, count in severity_counts.items())

            # Build attachments for each alert
            attachments = []
            for alert in alerts[:10]:  # Limit to 10 attachments
                payload = self._format_message(alert)
                attachments.extend(payload.get("attachments", []))

            # Mentions for high/critical
            mentions = ""
            if self.mention_users and any(
                a.severity in ("high", "critical") for a in alerts
            ):
                mentions = " ".join(f"<@{u}>" for u in self.mention_users)

            payload = {
                "text": f"{mentions}\n*Data Quality Alert Summary*: {summary}",
                "attachments": attachments,
            }

            if self.channel:
                payload["channel"] = self.channel

            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=30,
            )
            response.raise_for_status()
            return True
        except requests.RequestException as e:
            logger.error("Failed to send Slack batch alert: %s", e)
            return False


class WebhookChannel(AlertChannel):
    """Generic webhook alert channel for Discord, PagerDuty, etc."""

    def __init__(
        self,
        url: str,
        method: Literal["POST", "PUT"] = "POST",
        headers: dict[str, str] | None = None,
        payload_template: dict[str, Any] | None = None,
    ):
        """Initialize webhook channel.

        Args:
            url: Webhook URL.
            method: HTTP method (POST or PUT).
            headers: Optional headers to include.
            payload_template: Optional template for the payload body.
        """
        self.url = url
        self.method = method
        self.headers = headers or {"Content-Type": "application/json"}
        self.payload_template = payload_template

    def _format_payload(self, alert: AlertMessage) -> dict[str, Any]:
        """Format alert as webhook payload."""
        if self.payload_template:
            # Replace placeholders in template
            payload = json.loads(
                json.dumps(self.payload_template)
                .replace("{message}", alert.message)
                .replace("{title}", alert.title)
                .replace("{severity}", alert.severity)
                .replace("{table}", alert.table_name)
                .replace("{check_type}", alert.check_type)
                .replace("{timestamp}", alert.timestamp.isoformat())
            )
            return payload
        else:
            # Default payload
            return alert.to_dict()

    def send(self, alert: AlertMessage) -> bool:
        """Send an alert via webhook."""
        try:
            payload = self._format_payload(alert)

            if self.method == "POST":
                response = requests.post(
                    self.url,
                    json=payload,
                    headers=self.headers,
                    timeout=10,
                )
            else:
                response = requests.put(
                    self.url,
                    json=payload,
                    headers=self.headers,
                    timeout=10,
                )

            response.raise_for_status()
            return True
        except requests.RequestException as e:
            logger.error("Failed to send webhook alert: %s", e)
            return False

    def send_batch(self, alerts: list[AlertMessage]) -> bool:
        """Send multiple alerts via webhook."""
        success = True
        for alert in alerts:
            if not self.send(alert):
                success = False
        return success


class EmailChannel(AlertChannel):
    """Alert channel for email notifications."""

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str | None,
        smtp_password: str | None,
        from_address: str,
        to_addresses: list[str],
        use_tls: bool = True,
    ):
        """Initialize email channel.

        Args:
            smtp_host: SMTP server hostname.
            smtp_port: SMTP server port.
            smtp_user: SMTP username (optional).
            smtp_password: SMTP password (optional).
            from_address: Sender email address.
            to_addresses: List of recipient email addresses.
            use_tls: Whether to use TLS.
        """
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_password = smtp_password
        self.from_address = from_address
        self.to_addresses = to_addresses
        self.use_tls = use_tls

    def _format_email(self, alert: AlertMessage) -> MIMEMultipart:
        """Format alert as email message."""
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"[Data Doctor] [{alert.severity.upper()}] {alert.title}"
        msg["From"] = self.from_address
        msg["To"] = ", ".join(self.to_addresses)

        # Plain text version
        text = f"""
Data Quality Alert
==================

Severity: {alert.severity.upper()}
Table: {alert.table_name}
Check Type: {alert.check_type}
Timestamp: {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}

{alert.title}
{'-' * len(alert.title)}
{alert.message}

Details:
{json.dumps(alert.details, indent=2) if alert.details else 'None'}

--
Data Doctor
"""

        # HTML version
        html = f"""
<html>
<body>
<h2>Data Quality Alert</h2>
<table style="border-collapse: collapse; margin-bottom: 20px;">
    <tr>
        <td style="padding: 8px; border: 1px solid #ddd;"><strong>Severity</strong></td>
        <td style="padding: 8px; border: 1px solid #ddd;">{alert.severity.upper()}</td>
    </tr>
    <tr>
        <td style="padding: 8px; border: 1px solid #ddd;"><strong>Table</strong></td>
        <td style="padding: 8px; border: 1px solid #ddd;">{alert.table_name}</td>
    </tr>
    <tr>
        <td style="padding: 8px; border: 1px solid #ddd;"><strong>Check Type</strong></td>
        <td style="padding: 8px; border: 1px solid #ddd;">{alert.check_type}</td>
    </tr>
    <tr>
        <td style="padding: 8px; border: 1px solid #ddd;"><strong>Timestamp</strong></td>
        <td style="padding: 8px; border: 1px solid #ddd;">{alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}</td>
    </tr>
</table>
<h3>{alert.title}</h3>
<p>{alert.message}</p>
<h4>Details</h4>
<pre>{json.dumps(alert.details, indent=2) if alert.details else 'None'}</pre>
<hr>
<p><em>Data Doctor</em></p>
</body>
</html>
"""

        msg.attach(MIMEText(text, "plain"))
        msg.attach(MIMEText(html, "html"))

        return msg

    def send(self, alert: AlertMessage) -> bool:
        """Send an alert via email."""
        try:
            msg = self._format_email(alert)

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                if self.use_tls:
                    server.starttls()
                if self.smtp_user and self.smtp_password:
                    server.login(self.smtp_user, self.smtp_password)
                server.send_message(msg)

            return True
        except Exception as e:
            logger.error("Failed to send email alert: %s", e)
            return False

    def send_batch(self, alerts: list[AlertMessage]) -> bool:
        """Send multiple alerts as a digest email."""
        if not alerts:
            return True

        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"[Data Doctor] Alert Digest: {len(alerts)} issues"
            msg["From"] = self.from_address
            msg["To"] = ", ".join(self.to_addresses)

            # Build summary
            severity_counts = {}
            for alert in alerts:
                severity_counts[alert.severity] = severity_counts.get(alert.severity, 0) + 1

            # Plain text
            text_alerts = "\n\n".join(
                f"[{a.severity.upper()}] {a.table_name}: {a.title}\n{a.message}"
                for a in alerts
            )
            text = f"""
Data Quality Alert Digest
=========================

Summary: {', '.join(f'{c} {s}' for s, c in severity_counts.items())}

Alerts:
-------
{text_alerts}

--
Data Doctor
"""

            # HTML
            html_alerts = "".join(
                f"""
<div style="margin-bottom: 20px; padding: 10px; border-left: 4px solid {'#f44336' if a.severity in ('high', 'critical') else '#ff9800'};">
    <h4>[{a.severity.upper()}] {a.table_name}: {a.title}</h4>
    <p>{a.message}</p>
</div>
"""
                for a in alerts
            )

            html = f"""
<html>
<body>
<h2>Data Quality Alert Digest</h2>
<p><strong>Summary:</strong> {', '.join(f'{c} {s}' for s, c in severity_counts.items())}</p>
<hr>
{html_alerts}
<hr>
<p><em>Data Doctor</em></p>
</body>
</html>
"""

            msg.attach(MIMEText(text, "plain"))
            msg.attach(MIMEText(html, "html"))

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                if self.use_tls:
                    server.starttls()
                if self.smtp_user and self.smtp_password:
                    server.login(self.smtp_user, self.smtp_password)
                server.send_message(msg)

            return True
        except Exception as e:
            logger.error("Failed to send email digest: %s", e)
            return False


class AlertManager:
    """Manages alert channels and message routing."""

    SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}

    def __init__(self, config: AlertConfig | None = None):
        """Initialize alert manager.

        Args:
            config: Optional AlertConfig with channel settings.
        """
        self.channels: list[AlertChannel] = []
        self.min_severity = "medium"
        self.pending_alerts: list[AlertMessage] = []

        # Always add log channel
        self.channels.append(LogChannel())

        if config:
            self.min_severity = config.min_severity
            self._configure_channels(config)

    def _configure_channels(self, config: AlertConfig) -> None:
        """Configure alert channels from config."""
        if config.slack.enabled and config.slack.webhook_url:
            self.channels.append(
                SlackChannel(
                    webhook_url=config.slack.webhook_url,
                    channel=config.slack.channel,
                    mention_users=config.slack.mention_users,
                )
            )

        if config.email.enabled and config.email.smtp_host and config.email.to_addresses:
            self.channels.append(
                EmailChannel(
                    smtp_host=config.email.smtp_host,
                    smtp_port=config.email.smtp_port,
                    smtp_user=config.email.smtp_user,
                    smtp_password=config.email.smtp_password,
                    from_address=config.email.from_address or "datadoctor@localhost",
                    to_addresses=config.email.to_addresses,
                )
            )

        if config.webhook.enabled and config.webhook.url:
            self.channels.append(
                WebhookChannel(
                    url=config.webhook.url,
                    method=config.webhook.method,
                    headers=config.webhook.headers,
                    payload_template=config.webhook.payload_template,
                )
            )

    def add_channel(self, channel: AlertChannel) -> None:
        """Add an alert channel."""
        self.channels.append(channel)

    def _should_alert(self, severity: str) -> bool:
        """Check if severity meets minimum threshold."""
        return self.SEVERITY_ORDER.get(severity, 0) >= self.SEVERITY_ORDER.get(
            self.min_severity, 1
        )

    def send_alert(self, alert: AlertMessage) -> bool:
        """Send an alert through all channels.

        Args:
            alert: The alert message to send.

        Returns:
            True if at least one channel succeeded.
        """
        if not self._should_alert(alert.severity):
            logger.debug("Alert below minimum severity, skipping: %s", alert.title)
            return True

        success = False
        for channel in self.channels:
            try:
                if channel.send(alert):
                    success = True
            except Exception as e:
                logger.error("Error sending alert via %s: %s", type(channel).__name__, e)

        return success

    def queue_alert(self, alert: AlertMessage) -> None:
        """Queue an alert for batch sending (daily digest).

        Args:
            alert: The alert message to queue.
        """
        if self._should_alert(alert.severity):
            self.pending_alerts.append(alert)

    def flush_alerts(self) -> bool:
        """Send all queued alerts as a batch.

        Returns:
            True if at least one channel succeeded.
        """
        if not self.pending_alerts:
            return True

        success = False
        for channel in self.channels:
            try:
                if channel.send_batch(self.pending_alerts):
                    success = True
            except Exception as e:
                logger.error(
                    "Error sending batch alert via %s: %s", type(channel).__name__, e
                )

        self.pending_alerts = []
        return success

    def alert_from_validation(
        self,
        result: ValidationResult,
        immediate: bool = True,
    ) -> int:
        """Create and send alerts from a ValidationResult.

        Args:
            result: ValidationResult object.
            immediate: If True, send immediately. Otherwise queue.

        Returns:
            Number of alerts created.
        """
        from data_doctor.validator import ValidationSeverity

        alerts_created = 0

        for issue in result.issues:
            if issue.severity == ValidationSeverity.ERROR:
                severity = "high"
            elif issue.severity == ValidationSeverity.WARNING:
                severity = "medium"
            else:
                severity = "low"

            alert = AlertMessage(
                title=f"Schema Validation: {issue.check_type}",
                message=str(issue),
                severity=severity,
                table_name=result.table_name,
                check_type=issue.check_type,
                timestamp=result.timestamp,
                details=issue.details,
            )

            if immediate:
                self.send_alert(alert)
            else:
                self.queue_alert(alert)

            alerts_created += 1

        return alerts_created

    def alert_from_anomaly(
        self,
        result: AnomalyResult,
        immediate: bool = True,
    ) -> int:
        """Create and send alerts from an AnomalyResult.

        Args:
            result: AnomalyResult object.
            immediate: If True, send immediately. Otherwise queue.

        Returns:
            Number of alerts created.
        """
        from data_doctor.anomaly import AnomalySeverity

        severity_map = {
            AnomalySeverity.CRITICAL: "critical",
            AnomalySeverity.HIGH: "high",
            AnomalySeverity.MEDIUM: "medium",
            AnomalySeverity.LOW: "low",
        }

        alerts_created = 0

        for anomaly_alert in result.alerts:
            alert = AlertMessage(
                title=f"Anomaly Detected: {anomaly_alert.check_type}",
                message=str(anomaly_alert),
                severity=severity_map.get(anomaly_alert.severity, "medium"),
                table_name=result.table_name,
                check_type=anomaly_alert.check_type,
                timestamp=result.timestamp,
                details=anomaly_alert.details,
            )

            if immediate:
                self.send_alert(alert)
            else:
                self.queue_alert(alert)

            alerts_created += 1

        return alerts_created

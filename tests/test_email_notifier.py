from email.message import EmailMessage
import os
import unittest
from unittest.mock import Mock, patch

from src.email_notifier import (
    EmailConfigurationError,
    send_anomaly_email,
    validate_email_configuration,
)
from main import run_pipeline


class EmailNotifierTests(unittest.TestCase):
    def test_required_configuration_error_names_missing_fields_only(self):
        with patch.dict(
            os.environ,
            {
                "SMTP_EMAIL": "",
                "SMTP_PASSWORD": "do-not-print",
                "ALERT_RECEIVER": "",
            },
            clear=True,
        ):
            with self.assertRaises(EmailConfigurationError) as raised:
                validate_email_configuration()

        self.assertIn("SMTP_EMAIL", str(raised.exception))
        self.assertIn("ALERT_RECEIVER", str(raised.exception))
        self.assertNotIn("do-not-print", str(raised.exception))

    def test_required_scheduled_email_fails_before_loading_data(self):
        with (
            patch.dict(
                os.environ,
                {
                    "SMTP_EMAIL": "",
                    "SMTP_PASSWORD": "",
                    "ALERT_RECEIVER": "",
                },
                clear=True,
            ),
            patch("main.load_data") as load_data,
        ):
            with self.assertRaises(EmailConfigurationError):
                run_pipeline(require_email=True)

        load_data.assert_not_called()

    def test_email_contains_evidence_and_cautious_business_summary(self):
        smtp = Mock()
        smtp.__enter__ = Mock(return_value=smtp)
        smtp.__exit__ = Mock(return_value=False)
        alert = {
            "metric": "revenue",
            "severity": "Anomaly",
            "current_value": 120.0,
            "baseline": 100.0,
            "percentage_deviation": 20.0,
            "zscore": 2.0,
            "modified_zscore": 2.2,
            "votes": 2,
        }
        findings = [{
            "pattern": "Revenue change",
            "severity": "High",
            "observation": "Revenue increased.",
            "hypothesis": "Demand may have changed.",
            "recommendation": "Review recent orders.",
        }]

        with (
            patch.dict(
                os.environ,
                {
                    "SMTP_EMAIL": "sender@example.com",
                    "SMTP_PASSWORD": "test-password",
                    "ALERT_RECEIVER": "receiver@example.com",
                },
                clear=True,
            ),
            patch("src.email_notifier.smtplib.SMTP", return_value=smtp),
            patch("src.email_notifier.ssl.create_default_context"),
            patch("src.email_notifier.certifi.where", return_value="ca.pem"),
        ):
            send_anomaly_email(alert, findings)

        message = smtp.send_message.call_args.args[0]
        self.assertIsInstance(message, EmailMessage)
        body = message.get_content()
        self.assertIn("Revenue increased.", body)
        self.assertIn("revenue increased by 20.00%", body)
        self.assertIn("Potential explanation (hypothesis)", body)
        self.assertIn("may have changed", body)
        self.assertIn("not confirmed causes", body)


if __name__ == "__main__":
    unittest.main()

from datetime import datetime, timezone
import unittest

from src.scheduler import next_scheduled_run


class SchedulerTests(unittest.TestCase):
    def test_selects_next_run_in_configured_timezone(self):
        now = datetime(2026, 12, 1, 1, 0, tzinfo=timezone.utc)

        result = next_scheduled_run(now, "08:00", "Asia/Kolkata")

        self.assertEqual(
            result,
            datetime.fromisoformat("2026-12-01T08:00:00+05:30"),
        )

    def test_run_at_or_after_scheduled_time_selects_next_day(self):
        now = datetime.fromisoformat("2026-12-01T08:00:00+05:30")

        result = next_scheduled_run(now, "08:00", "Asia/Kolkata")

        self.assertEqual(
            result,
            datetime.fromisoformat("2026-12-02T08:00:00+05:30"),
        )

    def test_rejects_invalid_time_timezone_and_naive_now(self):
        now = datetime.now(timezone.utc)
        for run_time, timezone_name, current_time in (
            ("25:00", "Asia/Kolkata", now),
            ("08:00", "Not/AZone", now),
            ("08:00", "Asia/Kolkata", datetime.now()),
        ):
            with self.subTest(run_time=run_time, timezone=timezone_name):
                with self.assertRaises(ValueError):
                    next_scheduled_run(
                        current_time,
                        run_time,
                        timezone_name,
                    )


if __name__ == "__main__":
    unittest.main()

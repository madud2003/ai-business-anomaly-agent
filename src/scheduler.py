"""Run the batch anomaly pipeline once per day at a configured local time."""

from datetime import datetime, timedelta
import os
import time as sleep_time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

from src.agent_logger import logger
from src.email_notifier import EmailConfigurationError, EmailDeliveryError
from main import PipelineExecutionError, run_pipeline


def next_scheduled_run(
    now: datetime,
    run_time: str,
    timezone_name: str,
) -> datetime:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    try:
        scheduled_time = datetime.strptime(run_time, "%H:%M").time()
        if scheduled_time.strftime("%H:%M") != run_time:
            raise ValueError
        timezone = ZoneInfo(timezone_name)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError(
            "PIPELINE_RUN_TIME must use HH:MM and BUSINESS_TIMEZONE "
            "must be a valid IANA timezone."
        ) from error

    local_now = now.astimezone(timezone)
    next_run = local_now.replace(
        hour=scheduled_time.hour,
        minute=scheduled_time.minute,
        second=0,
        microsecond=0,
    )
    if next_run <= local_now:
        next_run += timedelta(days=1)
    return next_run


def run_scheduler() -> None:
    load_dotenv()
    run_time = os.getenv("PIPELINE_RUN_TIME", "08:00")
    timezone_name = os.getenv("BUSINESS_TIMEZONE", "Asia/Kolkata")
    logger.info(
        "Daily anomaly monitoring scheduled | time=%s | timezone=%s",
        run_time,
        timezone_name,
    )

    while True:
        next_run = next_scheduled_run(
            datetime.now().astimezone(),
            run_time,
            timezone_name,
        )
        delay = max(
            0.0,
            (next_run - datetime.now(next_run.tzinfo)).total_seconds(),
        )
        logger.info(
            "Next scheduled analysis | time=%s",
            next_run.isoformat(timespec="minutes"),
        )
        sleep_time.sleep(delay)

        try:
            run_pipeline(require_email=True)
        except (
            EmailConfigurationError,
            EmailDeliveryError,
            PipelineExecutionError,
        ) as error:
            logger.error(
                "Scheduled analysis failed (%s): %s",
                type(error).__name__,
                error,
            )


if __name__ == "__main__":
    run_scheduler()

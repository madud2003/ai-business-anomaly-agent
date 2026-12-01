import logging
import os
from pathlib import Path
from logging.handlers import RotatingFileHandler


LOG_DIR = Path(os.getenv("AGENT_LOG_DIR", "reports")).expanduser()

LOG_FILE = LOG_DIR / "agent.log"

logger = logging.getLogger("business_agent")

_level_name = os.getenv("AGENT_LOG_LEVEL", "INFO").strip().upper()
_level = getattr(logging, _level_name, None)
if _level not in {
    logging.DEBUG,
    logging.INFO,
    logging.WARNING,
    logging.ERROR,
    logging.CRITICAL,
}:
    raise ValueError(
        "AGENT_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL."
    )

logger.setLevel(_level)
logger.propagate = False

if not logger.handlers:
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
    except OSError as error:
        logger.warning(
            "File logging unavailable (%s); continuing with console logging.",
            type(error).__name__,
        )
    else:
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

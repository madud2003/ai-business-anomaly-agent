import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


DEFAULT_BUSINESS_DATA_PATH = "data/business_metrics.xlsx"


def get_business_data_path() -> Path:
    load_dotenv()
    return Path(
        os.getenv("BUSINESS_DATA_PATH", DEFAULT_BUSINESS_DATA_PATH)
    ).expanduser()


class DataLoadError(ValueError):
    """Raised when the configured business dataset cannot be read."""


def load_data(file_path=None):
    file_path = (
        get_business_data_path()
        if file_path is None
        else Path(file_path).expanduser()
    )

    try:
        df = pd.read_excel(file_path)
    except Exception as error:
        raise DataLoadError(
            f"Unable to read the business dataset at {file_path}."
        ) from error

    print("Data loaded successfully")

    return df
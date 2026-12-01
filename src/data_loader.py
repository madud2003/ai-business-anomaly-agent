import pandas as pd


class DataLoadError(ValueError):
    """Raised when the configured business dataset cannot be read."""


def load_data(file_path):

    try:
        df = pd.read_excel(file_path)
    except Exception as error:
        raise DataLoadError(
            f"Unable to read the business dataset at {file_path}."
        ) from error

    print("Data loaded successfully")

    return df
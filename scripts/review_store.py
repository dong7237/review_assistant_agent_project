import os
import tempfile
from contextlib import contextmanager
from threading import RLock
from typing import Iterator

import pandas as pd


REVIEW_COLUMNS = [
    "timestamp",
    "name",
    "rating",
    "review",
    "saved_draft",
    "sentiment",
    "urgency",
]

_reviews_lock = RLock()


@contextmanager
def locked_reviews() -> Iterator[None]:
    """Serialize read-modify-write operations in the local Flask process."""
    with _reviews_lock:
        yield


def read_reviews(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=REVIEW_COLUMNS)
    return pd.read_csv(csv_path)


def write_reviews(csv_path: str, df: pd.DataFrame) -> None:
    """Replace the CSV atomically so readers never observe a partial file."""
    directory = os.path.dirname(csv_path)
    os.makedirs(directory, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        suffix=".tmp",
        dir=directory,
        delete=False,
    )
    temp_path = handle.name
    handle.close()
    try:
        df.to_csv(temp_path, index=False, encoding="utf-8-sig")
        os.replace(temp_path, csv_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

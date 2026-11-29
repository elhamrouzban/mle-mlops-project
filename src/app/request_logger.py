import csv
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from config import cfg

COLUMNS = ["request_id", "timestamp", *cfg.features, "prediction", "model_version"]


class RequestLogger:
    """Appends one row per prediction to a CSV file for Evidently."""

    def __init__(self, path: Path = cfg.requests_path) -> None:
        self.path = path
        self.lock = Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, request_id: str, features: dict, prediction: float, model_version: str) -> None:
        row = {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **features,
            "prediction": prediction,
            "model_version": model_version,
        }
        with self.lock:
            is_new = not self.path.exists()
            with open(self.path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                if is_new:
                    writer.writeheader()
                writer.writerow(row)

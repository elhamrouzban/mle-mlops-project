"""Compare logged API requests with the training data and save a drift report."""

from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from app.model import DurationModel
from config import cfg

REFERENCE_SAMPLE_SIZE = 5000
MIN_CURRENT_ROWS = 30
CATEGORICAL = ["PULocationID", "DOLocationID"]
NUMERICAL = ["trip_distance", "prediction"]
REPORT_PATH = cfg.reports_dir / "drift_report.html"


def load_reference(model: DurationModel) -> pd.DataFrame:
    """A sample of the training data plus the production model's predictions."""
    df = pd.read_parquet(cfg.processed_path).sample(
        n=REFERENCE_SAMPLE_SIZE, random_state=cfg.random_state
    )
    df["prediction"] = model.model.predict(df[cfg.features].to_dict(orient="records"))
    df[CATEGORICAL] = df[CATEGORICAL].astype(int)
    return df[CATEGORICAL + NUMERICAL]


def load_current() -> pd.DataFrame:
    """The requests the API has logged."""
    if not cfg.requests_path.exists():
        raise FileNotFoundError(
            f"{cfg.requests_path} is missing. Send requests to the API first."
        )
    df = pd.read_csv(cfg.requests_path)
    if len(df) < MIN_CURRENT_ROWS:
        raise ValueError(
            f"Only {len(df)} logged requests. Send at least {MIN_CURRENT_ROWS}."
        )
    return df[CATEGORICAL + NUMERICAL]


def generate_report() -> Path:
    model = DurationModel()
    definition = DataDefinition(
        numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL
    )
    reference = Dataset.from_pandas(load_reference(model), data_definition=definition)
    current = Dataset.from_pandas(load_current(), data_definition=definition)

    snapshot = Report(metrics=[DataDriftPreset()]).run(
        current_data=current, reference_data=reference
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(REPORT_PATH))
    return REPORT_PATH


if __name__ == "__main__":
    path = generate_report()
    print(f"Saved drift report to {path}")

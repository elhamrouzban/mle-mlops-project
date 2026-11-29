import os

import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient

from app.schemas import TripRequest
from config import cfg


class DurationModel:
    """Loads the production model from MLflow once and makes predictions."""

    def __init__(self) -> None:
        load_dotenv()
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

        model_uri = f"models:/{cfg.model_name}@{cfg.model_alias}"
        self.model = mlflow.sklearn.load_model(model_uri)
        self.version = str(
            MlflowClient()
            .get_model_version_by_alias(cfg.model_name, cfg.model_alias)
            .version
        )

    @staticmethod
    def prepare_features(trip: TripRequest) -> dict:
        """Use the same feature rules as in training (location IDs as strings)."""
        return {
            "PULocationID": str(trip.PULocationID),
            "DOLocationID": str(trip.DOLocationID),
            "trip_distance": trip.trip_distance,
        }

    def predict(self, trip: TripRequest) -> float:
        features = self.prepare_features(trip)
        return float(self.model.predict([features])[0])

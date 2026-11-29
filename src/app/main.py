from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.model import DurationModel
from app.schemas import PredictionResponse, TripRequest

models: dict[str, DurationModel] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the API starts."""
    models["duration"] = DurationModel()
    yield
    models.clear()


app = FastAPI(title="Green Taxi Duration API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": models["duration"].version}


@app.post("/predict", response_model=PredictionResponse)
def predict(trip: TripRequest) -> PredictionResponse:
    model = models["duration"]
    return PredictionResponse(
        duration=model.predict(trip), model_version=model.version
    )

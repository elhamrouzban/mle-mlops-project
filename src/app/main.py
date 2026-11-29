from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.metrics import PREDICTED_DURATION, PREDICTION_LATENCY, PREDICTION_REQUESTS
from app.model import DurationModel
from app.request_logger import RequestLogger
from app.schemas import PredictionResponse, TripRequest

models: dict[str, DurationModel] = {}
request_logger = RequestLogger()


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
    start_time = perf_counter()
    try:
        duration = model.predict(trip)
    except Exception:
        PREDICTION_REQUESTS.labels(status="error").inc()
        raise
    PREDICTION_LATENCY.observe(perf_counter() - start_time)
    PREDICTION_REQUESTS.labels(status="success").inc()
    PREDICTED_DURATION.observe(duration)

    request_id = str(uuid4())
    request_logger.log(
        request_id, trip.model_dump(), duration, model.version
    )
    return PredictionResponse(
        request_id=request_id, duration=duration, model_version=model.version
    )


@app.get("/metrics")
def metrics() -> Response:
    """Expose metrics in the Prometheus text format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

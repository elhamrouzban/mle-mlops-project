from pydantic import BaseModel, Field


class TripRequest(BaseModel):
    """Input: one taxi trip."""

    PULocationID: int = Field(ge=1, description="Pickup location ID")
    DOLocationID: int = Field(ge=1, description="Dropoff location ID")
    trip_distance: float = Field(gt=0, description="Trip distance in miles")


class PredictionResponse(BaseModel):
    """Output: predicted trip duration."""

    request_id: str = Field(description="Unique ID to join the actual duration later")
    duration: float = Field(description="Predicted trip duration in minutes")
    model_version: str = Field(description="Version of the model used")

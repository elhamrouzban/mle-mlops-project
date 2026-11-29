from prometheus_client import Counter, Histogram

PREDICTION_REQUESTS = Counter(
    "prediction_requests_total",
    "Number of prediction requests",
    ["status"],
)

PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Time to make one prediction",
)

PREDICTED_DURATION = Histogram(
    "predicted_duration_minutes",
    "Predicted trip duration in minutes",
    buckets=[1, 5, 10, 15, 20, 30, 45, 60, 90],
)

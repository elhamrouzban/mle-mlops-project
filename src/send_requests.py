"""Replay completed taxi trips against the API to simulate real traffic.

Examples:
    uv run python src/send_requests.py --month 1 --n 500
    uv run python src/send_requests.py --month 6 --n 500 --distance-factor 2
"""

import argparse
import json
import time
import urllib.request

import pandas as pd

from config import cfg
from preprocess import preprocess

TRIP_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/{color}_tripdata_{year}-{month:02d}.parquet"


def load_trips(year: int, month: int, n: int, seed: int) -> pd.DataFrame:
    """Download one month, clean it with the training rules, and sample n trips."""
    url = TRIP_URL.format(color=cfg.color, year=year, month=month)
    df = preprocess(pd.read_parquet(url))
    return df.sample(n=n, random_state=seed)


def send(trips: pd.DataFrame, api_url: str, delay: float, distance_factor: float) -> int:
    ok = 0
    for _, trip in trips.iterrows():
        body = json.dumps(
            {
                "PULocationID": int(trip["PULocationID"]),
                "DOLocationID": int(trip["DOLocationID"]),
                "trip_distance": float(trip["trip_distance"]) * distance_factor,
            }
        ).encode()
        request = urllib.request.Request(
            api_url, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request) as response:
            ok += response.status == 200
        time.sleep(delay)
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, default=cfg.year)
    parser.add_argument("--month", type=int, default=cfg.month)
    parser.add_argument("--n", type=int, default=500, help="number of trips")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between requests")
    parser.add_argument(
        "--distance-factor", type=float, default=1.0,
        help="multiply trip_distance to simulate drift (for example 2.0)",
    )
    parser.add_argument("--seed", type=int, default=cfg.random_state)
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    args = parser.parse_args()

    trips = load_trips(args.year, args.month, args.n, args.seed)
    ok = send(trips, args.url, args.delay, args.distance_factor)
    print(f"Sent {len(trips)} trips from {args.year}-{args.month:02d}, {ok} OK")

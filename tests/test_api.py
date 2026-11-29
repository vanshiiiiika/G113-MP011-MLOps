
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class DummyModel:
    """A temporary model for testing the API."""

    def predict(self, data):
        return [123.4]


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_valid_prediction(monkeypatch):
    monkeypatch.setattr(
        "app.main.load_model",
        lambda: DummyModel()
    )

    payload = {
        "hour": 9,
        "nearby_offices": 20,
        "temp_c": 30.5,
        "rain_mm": 5.0,
        "feeder_buses": 15,
        "ticket_price_rs": 25,
        "day_type": "weekday",
        "line": "Red Line"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] == 123.4


def test_rain_above_limit():
    payload = {
        "hour": 9,
        "nearby_offices": 20,
        "temp_c": 30.5,
        "rain_mm": 151,
        "feeder_buses": 15,
        "ticket_price_rs": 25,
        "day_type": "weekday",
        "line": "Red Line"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_negative_feeder_buses():
    payload = {
        "hour": 9,
        "nearby_offices": 20,
        "temp_c": 30.5,
        "rain_mm": 5,
        "feeder_buses": -1,
        "ticket_price_rs": 25,
        "day_type": "weekday",
        "line": "Red Line"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422



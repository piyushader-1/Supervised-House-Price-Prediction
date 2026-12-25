"""Basic Flask API unit tests.

Uses Flask's test client without requiring the model to be pre-trained.
"""

from app import app


def test_health_endpoint():
    client = app.test_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert "model_ready" in data


def test_page_routes_return_200():
    client = app.test_client()
    for route in ["/", "/prediction", "/analytics", "/dataset", "/lifecycle", "/about"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed"


def test_dataset_info_endpoint():
    client = app.test_client()
    resp = client.get("/api/dataset/info")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"] is True
    assert data["data"]["columns"] == 9


def test_predict_endpoint_invalid_json():
    client = app.test_client()
    resp = client.post("/api/predict", data="not-json", content_type="text/plain")
    assert resp.status_code == 400

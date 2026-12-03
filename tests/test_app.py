"""API contract tests. Run: python -m pytest"""
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def demos(client):
    return client.get("/schema").json()["demo_claims"]


@pytest.fixture
def claim(demos):
    return dict(demos["Fraud the model caught"]["claim"])


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_frontend_and_assets_are_served(client):
    assert "ClaimGuard" in client.get("/").text
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/assets/styles.css").status_code == 200


def test_prediction_is_structured_and_consistent(client, claim):
    body = client.post("/predict", json=claim).json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["prediction"] == int(body["fraud_probability"] >= body["threshold"])
    assert body["reasons"] and {"feature", "value", "typical", "effect"} <= set(body["reasons"][0])


def test_demo_claims_behave_as_named(client, demos):
    expected = {"Fraud the model caught": 1, "Normal claim, correctly passed": 0, "False alarm": 1, "Fraud the model missed": 0}
    for name, demo in demos.items():
        response = client.post("/predict", json=demo["claim"])
        assert response.status_code == 200, name
        assert response.json()["prediction"] == expected[name], name


@pytest.mark.parametrize("change", [{"Age": 5}, {"Age": None}, {"Fault": "Nobody"}, {"Month": "0"}, {"Deductible": 99999}, {"Extra": 1}])
def test_invalid_values_are_rejected(client, claim, change):
    assert client.post("/predict", json={**claim, **change}).status_code == 422


def test_missing_field_is_rejected(client, claim):
    claim.pop("Fault")
    assert client.post("/predict", json=claim).status_code == 422


def test_unseen_combination_warns(client, claim):
    body = client.post("/predict", json={**claim, "VehicleCategory": "Sedan", "BasePolicy": "Liability"}).json()
    assert body["warnings"]


def test_model_info_matches_health(client):
    assert client.get("/model-info").json()["version"] == client.get("/health").json()["version"]


def test_claim_map_serves_test_claims_in_3d(client):
    body = client.get("/claim-map").json()
    assert len(body["axes"]) == 3 and len(body["explained_variance"]) == 3
    assert len(body["points"]) == 3084 and all(len(p) == 6 for p in body["points"][:50])
    assert sum(p[4] for p in body["points"]) == 185
    assert "projection" not in body  # internal; only used to place new claims


def test_prediction_includes_its_position_on_the_claim_map(client, claim):
    position = client.post("/predict", json=claim).json()["map_position"]
    assert len(position) == 3 and all(isinstance(v, float) for v in position)


def test_claim_map_matches_the_reported_confusion_matrix(client):
    meta = client.get("/model-info").json()["confusion"]
    points = client.get("/claim-map").json()["points"]
    assert sum(1 for p in points if p[4] and p[5]) == meta["tp"]
    assert sum(1 for p in points if not p[4] and p[5]) == meta["fp"]

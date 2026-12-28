"""
tests/test_predict.py
---------------------
Unit tests for the /predict endpoint in the FastAPI serving application.

Tests:
  1. /predict returns HTTP 200 with a prediction key.
  2. /predict response contains confidence key in [0, 1].
  3. /predict returns 422 for missing features.
  4. /health returns HTTP 200 with status: ok.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Mock classifier factory
# ---------------------------------------------------------------------------
def _make_mock_clf(prediction: int = 1, proba: list[float] = None):
    """Build a mock sklearn-compatible classifier."""
    if proba is None:
        proba = [0.2, 0.8]
    mock_clf = MagicMock()
    mock_clf.predict.return_value = np.array([prediction])
    mock_clf.predict_proba.return_value = np.array([proba])
    return mock_clf


@pytest.fixture()
def client():
    """
    Return a TestClient with the module-level _clf patched to a mock classifier.
    We patch the module attributes directly so the patch takes effect inside
    the already-imported app module without reloading.
    """
    import serving.app as app_module  # noqa: PLC0415

    mock_clf = _make_mock_clf(prediction=1, proba=[0.2, 0.8])

    with patch.object(app_module, "_clf", mock_clf), \
         patch.object(app_module, "_model_version", 1):
        from fastapi.testclient import TestClient  # noqa: PLC0415
        yield TestClient(app_module.app)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPredictEndpoint:

    def test_predict_returns_200(self, client):
        """
        /predict should return HTTP 200 for a valid features list.
        """
        response = client.post("/predict", json={"features": [1.5, 2.3]})
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

    def test_predict_contains_prediction_key(self, client):
        """
        /predict response JSON must contain a 'prediction' key.
        """
        response = client.post("/predict", json={"features": [1.5, 2.3]})
        data = response.json()
        assert "prediction" in data, (
            f"Response must contain 'prediction' key. Got: {data}"
        )

    def test_predict_contains_confidence_key(self, client):
        """
        /predict response JSON must contain a 'confidence' key in [0, 1].
        """
        response = client.post("/predict", json={"features": [1.5, 2.3]})
        data = response.json()
        assert "confidence" in data
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_contains_model_version_key(self, client):
        """
        /predict response must include 'model_version'.
        """
        response = client.post("/predict", json={"features": [1.5, 2.3]})
        data = response.json()
        assert "model_version" in data

    def test_predict_rejects_empty_features(self, client):
        """
        /predict should return 422 Unprocessable Entity when features is empty.
        """
        response = client.post("/predict", json={"features": []})
        assert response.status_code == 422

    def test_predict_rejects_missing_features(self, client):
        """
        /predict should return 422 when the features key is absent.
        """
        response = client.post("/predict", json={"data": [1.0, 2.0]})
        assert response.status_code == 422


class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        """/health must return HTTP 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_ok_status(self, client):
        """/health must return {"status": "ok"}."""
        response = client.get("/health")
        data = response.json()
        assert data.get("status") == "ok"

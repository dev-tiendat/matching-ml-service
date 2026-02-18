"""
Match endpoint tests
"""
import pytest
from fastapi.testclient import TestClient


def test_match_endpoint_validation_error(client: TestClient):
    """Test validation error for invalid request"""
    response = client.post(
        "/api/v1/match",
        json={
            "user_id": -1,  # Invalid: must be positive
            "queue_user_ids": []  # Invalid: must have at least 1
        }
    )

    assert response.status_code == 422  # Validation error


def test_match_endpoint_user_in_queue(client: TestClient):
    """Test error when user_id is in candidate list"""
    response = client.post(
        "/api/v1/match",
        json={
            "user_id": 1,
            "queue_user_ids": [1, 2, 3],  # user_id in candidates
            "max_distance_km": 50
        }
    )

    assert response.status_code == 400
    data = response.json()
    assert "detail" in data


def test_match_endpoint_max_distance_validation(client: TestClient):
    """Test max_distance_km validation"""
    response = client.post(
        "/api/v1/match",
        json={
            "user_id": 1,
            "queue_user_ids": [2, 3, 4],
            "max_distance_km": 600  # Invalid: max is 500
        }
    )

    assert response.status_code == 422  # Validation error


def test_match_endpoint_min_distance_validation(client: TestClient):
    """Test max_distance_km minimum validation"""
    response = client.post(
        "/api/v1/match",
        json={
            "user_id": 1,
            "queue_user_ids": [2, 3, 4],
            "max_distance_km": 0  # Invalid: min is 1
        }
    )

    assert response.status_code == 422  # Validation error


def test_match_endpoint_too_many_candidates(client: TestClient):
    """Test queue_user_ids max length validation"""
    response = client.post(
        "/api/v1/match",
        json={
            "user_id": 1,
            "queue_user_ids": list(range(1, 102)),  # 101 candidates (max is 100)
            "max_distance_km": 50
        }
    )

    assert response.status_code == 422  # Validation error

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
            "user_id": "not-a-valid-uuid",  # Invalid: not UUID format
            "queue_user_ids": []  # Invalid: must have at least 1
        }
    )

    assert response.status_code == 422  # Validation error


def test_match_endpoint_user_in_queue(client: TestClient):
    """Test error when user_id is in candidate list"""
    user_uuid = "550e8400-e29b-41d4-a716-446655440000"
    response = client.post(
        "/api/v1/match",
        json={
            "user_id": user_uuid,
            "queue_user_ids": [user_uuid, "660e8400-e29b-41d4-a716-446655440001", "770e8400-e29b-41d4-a716-446655440002"],  # user_id in candidates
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
            "user_id": "550e8400-e29b-41d4-a716-446655440000",
            "queue_user_ids": ["660e8400-e29b-41d4-a716-446655440001", "770e8400-e29b-41d4-a716-446655440002", "880e8400-e29b-41d4-a716-446655440003"],
            "max_distance_km": 600  # Invalid: max is 500
        }
    )

    assert response.status_code == 422  # Validation error


def test_match_endpoint_min_distance_validation(client: TestClient):
    """Test max_distance_km minimum validation"""
    response = client.post(
        "/api/v1/match",
        json={
            "user_id": "550e8400-e29b-41d4-a716-446655440000",
            "queue_user_ids": ["660e8400-e29b-41d4-a716-446655440001", "770e8400-e29b-41d4-a716-446655440002", "880e8400-e29b-41d4-a716-446655440003"],
            "max_distance_km": 0  # Invalid: min is 1
        }
    )

    assert response.status_code == 422  # Validation error


def test_match_endpoint_too_many_candidates(client: TestClient):
    """Test queue_user_ids max length validation"""
    # Generate 101 unique UUIDs
    uuids = [f"{i:032x}"[:36] for i in range(5500000000000000000000000000000, 5500000000000000000000000000101)]
    # Format as proper UUIDs
    queue_uuids = [
        f"{uuid[:8]}-{uuid[8:12]}-{uuid[12:16]}-{uuid[16:20]}-{uuid[20:]}"
        for uuid in uuids
    ]

    response = client.post(
        "/api/v1/match",
        json={
            "user_id": queue_uuids[0],
            "queue_user_ids": queue_uuids,  # 101 candidates (max is 100)
            "max_distance_km": 50
        }
    )

    assert response.status_code == 422  # Validation error

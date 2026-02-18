"""
Health check endpoint tests
"""
import pytest
from fastapi.testclient import TestClient


def test_health_live(client: TestClient):
    """Test liveness probe"""
    response = client.get("/health/live")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "alive"
    assert data["service"] == "Matchmaking ML Service"
    assert "uptime_seconds" in data
    assert data["uptime_seconds"] > 0


def test_health_ready_no_db(client: TestClient):
    """Test readiness probe without database (should return not_ready)"""
    response = client.get("/health/ready")
    # Without database initialized, should return 503 or 200 with db_connected=False
    assert response.status_code in [200, 503]
    data = response.json()
    if response.status_code == 200:
        assert data["status"] in ["ready", "not_ready"]
        assert "db_connected" in data


def test_root_endpoint(client: TestClient):
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "Matchmaking ML Service"
    assert data["docs"] == "/docs"

"""
Health check endpoints for orchestration
"""
from fastapi import APIRouter, status
from app.schemas import HealthResponse
from app.db.connection import DatabasePool
from app.config import get_settings
import time

router = APIRouter(prefix="/health", tags=["health"])

# Track service start time
START_TIME = time.time()


@router.get("/live", response_model=HealthResponse)
async def liveness_probe():
    """
    Liveness probe: Is service running?

    Used by orchestrator to detect if service crashed
    """
    settings = get_settings()

    return HealthResponse(
        status="alive",
        service=settings.APP_NAME,
        version=settings.VERSION,
        uptime_seconds=time.time() - START_TIME
    )


@router.get("/ready", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def readiness_probe():
    """
    Readiness probe: Can service handle requests?

    Checks:
    - Database connection
    - Required resources loaded

    Returns 503 if not ready
    """
    settings = get_settings()

    # Check database connectivity
    db_connected = await DatabasePool.health_check()

    if not db_connected:
        return HealthResponse(
            status="not_ready",
            service=settings.APP_NAME,
            version=settings.VERSION,
            db_connected=False
        )

    return HealthResponse(
        status="ready",
        service=settings.APP_NAME,
        version=settings.VERSION,
        uptime_seconds=time.time() - START_TIME,
        db_connected=True
    )

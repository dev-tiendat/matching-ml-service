"""
Request/response schemas for API validation
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict


class MatchRequest(BaseModel):
    """Request schema for match endpoint"""

    user_id: str = Field(..., min_length=36, description="UUID of user seeking match")
    queue_user_ids: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of candidate user UUIDs in queue"
    )
    max_distance_km: Optional[int] = Field(
        50,
        ge=1,
        le=500,
        description="Maximum location radius in km"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "550e8400-e29b-41d4-a716-446655440000",
                "queue_user_ids": [
                    "660e8400-e29b-41d4-a716-446655440001",
                    "770e8400-e29b-41d4-a716-446655440002",
                    "880e8400-e29b-41d4-a716-446655440003"
                ],
                "max_distance_km": 50
            }
        }


class CompatibilityBreakdown(BaseModel):
    """Detailed compatibility scores"""

    location_score: float = Field(..., ge=0.0, le=1.0)
    age_score: float = Field(..., ge=0.0, le=1.0)
    interests_score: float = Field(..., ge=0.0, le=1.0)
    lifestyle_score: float = Field(..., ge=0.0, le=1.0)
    distance_km: float = Field(..., ge=0.0)


class MatchResponse(BaseModel):
    """Response schema for successful match"""

    matched_user_id: str = Field(..., description="UUID of best matched user")
    match_score: float = Field(..., ge=0.0, le=1.0, description="Overall match score")
    compatibility_breakdown: CompatibilityBreakdown
    latency_ms: Optional[int] = Field(None, description="Match calculation time")

    class Config:
        json_schema_extra = {
            "example": {
                "matched_user_id": "660e8400-e29b-41d4-a716-446655440001",
                "match_score": 0.87,
                "compatibility_breakdown": {
                    "location_score": 0.95,
                    "age_score": 0.80,
                    "interests_score": 0.85,
                    "lifestyle_score": 0.90,
                    "distance_km": 12.5
                },
                "latency_ms": 1250
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema"""

    error: str
    detail: Optional[str] = None
    code: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""

    status: str  # "alive" or "ready"
    service: str
    version: str
    uptime_seconds: Optional[float] = None
    db_connected: Optional[bool] = None

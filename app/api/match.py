"""
Match endpoint for KNN matching
"""
from fastapi import APIRouter, HTTPException, status
from app.schemas import MatchRequest, MatchResponse, ErrorResponse
from app.db.loader import load_user_profiles
from app.matching.model import execute as execute_matching
import asyncio
import time
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["matching"])


@router.post(
    "/match",
    response_model=MatchResponse,
    responses={
        404: {"model": ErrorResponse, "description": "No compatible match found"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def find_match(request: MatchRequest):
    """
    Find best match for user from queue candidates

    Process:
    1. Load user + candidate profiles from DB
    2. Apply direct filters (gender, orientation, language)
    3. Filter by location radius
    4. Run KNN similarity matching
    5. Return best match with compatibility scores

    Latency target: <4s for 50 candidates
    """
    start_time = time.time()

    try:
        # Validate user not in candidate list
        if request.user_id in request.queue_user_ids:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="User ID cannot be in candidate list"
            )

        logger.info(f"Match request: user={request.user_id}, candidates={len(request.queue_user_ids)}")

        # Execute matching in thread pool (sklearn is CPU-bound)
        result = await asyncio.to_thread(
            execute_matching,
            user_id=request.user_id,
            candidate_ids=request.queue_user_ids,
            max_distance_km=request.max_distance_km
        )

        latency_ms = int((time.time() - start_time) * 1000)
        logger.info(f"Match found: user={request.user_id} -> matched={result['user_id']}, latency={latency_ms}ms")

        return MatchResponse(
            matched_user_id=result['user_id'],
            match_score=result['match_score'],
            compatibility_breakdown=result['compatibility_breakdown'],
            latency_ms=latency_ms
        )

    except ValueError as e:
        # No compatible candidates found
        logger.warning(f"No match found for user {request.user_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "No compatible match found", "reason": str(e)}
        )

    except HTTPException:
        # Re-raise HTTPException (validation errors, etc.)
        raise
    except Exception as e:
        logger.error(f"Match request failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Internal server error", "detail": str(e)}
        )

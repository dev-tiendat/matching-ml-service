"""
Core KNN matching model for Synco matchmaking.

Adapted from matchmaker's model.py but with major changes:
1. Removed CSV loading → uses PostgreSQL via db.loader
2. Added location-based pre-filtering
3. Simplified to 4 feature groups instead of 16
4. Integrated with Synco's queue-based matching system

KNN Algorithm Overview:
- K-Nearest Neighbors: finds K most similar profiles to user
- Uses Euclidean distance on scaled feature vectors
- Distance metric: minkowski with p=2 (equivalent to Euclidean)
- Post-processing: Bray-Curtis scoring for match percentages
"""
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import List, Dict, Optional
import logging

from .config import CONFIG
from .preprocessing import preprocess_profiles, encode_user_profile
from .scoring import calculate_match_score, calculate_batch_match_scores, get_top_matches
from .location import filter_by_location_radius, add_distance_column
from .filters import apply_direct_lookups
from ..db.loader import load_user_profiles
import asyncio

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def sync_load_user_profiles(user_ids: List[str]) -> pd.DataFrame:
    """
    Synchronous wrapper for async load_user_profiles.

    This is a convenience wrapper for use in synchronous functions.
    The primary async path (execute) should be preferred for FastAPI endpoints.

    Args:
        user_ids: List of user UUIDs to load

    Returns:
        DataFrame with loaded user profiles
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # If called from async context, create new loop
            import asyncio
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(load_user_profiles(user_ids))
            finally:
                loop.close()
        else:
            result = loop.run_until_complete(load_user_profiles(user_ids))
        return result
    except RuntimeError:
        # No event loop exists, create one
        result = asyncio.run(load_user_profiles(user_ids))
        return result


def find_best_match(
    user_id: str,
    candidate_ids: List[str],
    max_distance_km: Optional[int] = None,
    return_top_n: int = 1
) -> Dict:
    """
    Find best match(es) for a user from candidate pool.

    Main entry point for matchmaking. Applies multi-stage filtering:
    1. Load user + candidate profiles from database
    2. Apply direct lookup filters (gender, orientation, language)
    3. Apply location radius filter
    4. KNN search for similar profiles
    5. Score matches with Bray-Curtis distance

    Args:
        user_id: ID of user seeking match
        candidate_ids: List of candidate user IDs to search
        max_distance_km: Location radius in km (default: CONFIG.MAX_DISTANCE_KM)
        return_top_n: Number of top matches to return (default: 1)

    Returns:
        Dictionary with match results:
        {
            'user_id': int,
            'matches': [
                {
                    'candidate_id': int,
                    'match_score': int,
                    'distance_km': float,
                    'compatibility_breakdown': dict
                },
                ...
            ],
            'total_candidates_filtered': int,
            'candidates_after_filters': int
        }

    Raises:
        ValueError: If no candidates pass filters
        KeyError: If user profile not found

    Example:
        >>> result = find_best_match(user_id=123, candidate_ids=[456, 789, 101])
        >>> result['matches'][0]['match_score']
        87  # 87% compatibility with best match
    """
    if max_distance_km is None:
        max_distance_km = CONFIG.MAX_DISTANCE_KM

    logger.info(f"Finding matches for user {user_id} from {len(candidate_ids)} candidates")

    # 1. Load user profile
    user_profiles = sync_load_user_profiles([user_id])
    if user_profiles.empty:
        raise KeyError(f"User profile not found: {user_id}")

    user_profile = user_profiles.iloc[0]

    # 2. Load candidate profiles
    candidates = sync_load_user_profiles(candidate_ids)
    if candidates.empty:
        raise ValueError("No candidate profiles loaded")

    logger.info(f"Loaded {len(candidates)} candidate profiles")
    total_candidates = len(candidates)

    # 3. Apply direct lookup filters (gender, orientation, language)
    candidates = apply_direct_lookups(user_profile, candidates)
    if candidates.empty:
        raise ValueError("No candidates passed direct lookup filters (gender/orientation/language)")

    logger.info(f"{len(candidates)} candidates after direct lookup filters")

    # 4. Apply location radius filter
    candidates = filter_by_location_radius(
        user_profile['latitude'],
        user_profile['longitude'],
        candidates,
        radius_km=max_distance_km
    )

    if candidates.empty:
        raise ValueError(f"No candidates within {max_distance_km}km radius")

    logger.info(f"{len(candidates)} candidates after location filter")
    candidates_after_filters = len(candidates)

    # 5. Add distance column for result details
    candidates = add_distance_column(
        user_profile['latitude'],
        user_profile['longitude'],
        candidates
    )

    # 6. Encode features for KNN
    user_features = encode_user_profile(user_profile)
    candidate_features = preprocess_profiles(candidates, apply_scaling=True)

    # 7. KNN search
    matches_df = knn_search(
        user_profile,
        candidates,
        user_features,
        candidate_features,
        n_neighbors=min(return_top_n * 2, len(candidates))  # Get extra for post-filtering
    )

    # 8. Calculate match scores
    scored_matches = calculate_batch_match_scores(
        user_profile,
        matches_df,
        user_features,
        candidate_features.loc[matches_df.index]
    )

    # 9. Get top N matches
    top_matches = get_top_matches(
        scored_matches,
        top_n=return_top_n,
        min_score=CONFIG.MIN_MATCH_SCORE * 100
    )

    # 10. Format results
    matches_list = []
    for idx, row in top_matches.iterrows():
        matches_list.append({
            'candidate_id': idx,
            'match_score': row['match_score'],
            'distance_km': row['distance_km'],
            'compatibility_breakdown': row['breakdown']
        })

    result = {
        'user_id': user_id,
        'matches': matches_list,
        'total_candidates_filtered': total_candidates,
        'candidates_after_filters': candidates_after_filters
    }

    logger.info(f"Found {len(matches_list)} matches for user {user_id}")

    return result


def knn_search(
    user_profile: pd.Series,
    candidates: pd.DataFrame,
    user_features: np.ndarray,
    candidate_features: pd.DataFrame,
    n_neighbors: int = 5
) -> pd.DataFrame:
    """
    Perform KNN search to find most similar candidates.

    Args:
        user_profile: User's profile data (for logging)
        candidates: DataFrame with candidate profiles
        user_features: User's encoded feature vector
        candidate_features: DataFrame with candidates' encoded features
        n_neighbors: Number of neighbors to retrieve (default: 5)

    Returns:
        DataFrame with nearest neighbor candidates

    Example:
        >>> candidates = pd.DataFrame(...)  # 50 candidates
        >>> candidate_features = pd.DataFrame(...)  # 50x21 feature matrix
        >>> nearest = knn_search(user_profile, candidates, user_features, candidate_features, n_neighbors=5)
        >>> len(nearest)
        5  # Top 5 most similar candidates
    """
    if candidates.empty:
        return candidates

    # Ensure we don't request more neighbors than available
    n_neighbors = min(n_neighbors, len(candidates))

    # Initialize KNN model
    # Algorithm='auto' lets sklearn choose best algorithm based on data
    # Metric='minkowski' with p=2 is Euclidean distance
    knn_model = NearestNeighbors(
        algorithm='auto',
        metric='minkowski',
        p=2,
        n_neighbors=n_neighbors
    )

    # Fit model on candidate features
    knn_model.fit(candidate_features.values)

    # Find nearest neighbors to user
    distances, indices = knn_model.kneighbors(
        [user_features],
        n_neighbors=n_neighbors,
        return_distance=True
    )

    # Get candidate indices (indices are positions in candidate_features)
    nearest_indices = indices[0]

    # Map back to original candidate IDs
    nearest_candidate_ids = candidate_features.index[nearest_indices]

    # Return candidate rows for nearest neighbors
    nearest_candidates = candidates.loc[nearest_candidate_ids]

    logger.debug(f"KNN distances: {distances[0][:3]}...")  # Log first 3 distances

    return nearest_candidates


def batch_match_users(
    user_ids: List[str],
    candidate_pool_ids: List[str],
    max_distance_km: Optional[int] = None,
    matches_per_user: int = 1
) -> Dict[int, Dict]:
    """
    Match multiple users at once (batch processing).

    Useful for queue-based matching where multiple users are matched simultaneously.

    Args:
        user_ids: List of user IDs to find matches for
        candidate_pool_ids: Pool of candidate IDs to search
        max_distance_km: Location radius (default: CONFIG.MAX_DISTANCE_KM)
        matches_per_user: Number of matches per user (default: 1)

    Returns:
        Dictionary mapping user_id -> match results

    Example:
        >>> results = batch_match_users(
        ...     user_ids=[123, 456],
        ...     candidate_pool_ids=[789, 101, 112, 131],
        ...     matches_per_user=2
        ... )
        >>> results[123]['matches'][0]['match_score']
        87
    """
    if max_distance_km is None:
        max_distance_km = CONFIG.MAX_DISTANCE_KM

    results = {}

    for user_id in user_ids:
        try:
            # Filter out the user themselves from candidates
            candidates = [cid for cid in candidate_pool_ids if cid != user_id]

            match_result = find_best_match(
                user_id=user_id,
                candidate_ids=candidates,
                max_distance_km=max_distance_km,
                return_top_n=matches_per_user
            )

            results[user_id] = match_result

        except (ValueError, KeyError) as e:
            logger.warning(f"Failed to find match for user {user_id}: {e}")
            results[user_id] = {
                'user_id': user_id,
                'matches': [],
                'error': str(e)
            }

    return results


def match_queue(queue_id: int, max_distance_km: Optional[int] = None) -> Dict:
    """
    Match all users in a queue against each other.

    Queue-based matching: all users in queue are potential matches for each other.

    Args:
        queue_id: ID of matching queue
        max_distance_km: Location radius (default: CONFIG.MAX_DISTANCE_KM)

    Returns:
        Dictionary with match results for all users in queue

    Example:
        >>> results = match_queue(queue_id=42)
        >>> len(results['matches'])
        10  # 10 users matched
    """
    from ..db.loader import asyncio, load_users_in_queue

    # Load queue users
    try:
        loop = asyncio.get_event_loop()
        queue_users = loop.run_until_complete(load_users_in_queue(queue_id))
    except RuntimeError:
        queue_users = asyncio.run(load_users_in_queue(queue_id))

    if queue_users.empty:
        return {
            'queue_id': queue_id,
            'matches': {},
            'error': 'No users in queue'
        }

    user_ids = queue_users.index.tolist()

    # Batch match all users against each other
    results = batch_match_users(
        user_ids=user_ids,
        candidate_pool_ids=user_ids,  # All users are potential matches
        max_distance_km=max_distance_km,
        matches_per_user=1  # Find one best match per user
    )

    return {
        'queue_id': queue_id,
        'matches': results,
        'total_users': len(user_ids)
    }


async def execute(
    user_id: str,
    candidate_ids: List[str],
    max_distance_km: Optional[int] = None
) -> Dict:
    """
    Execute matching (async entry point for FastAPI).

    This function loads profiles asynchronously and then runs the
    synchronous matching algorithm. Designed to be called via
    asyncio.to_thread() from FastAPI endpoints.

    Args:
        user_id: ID of user seeking match
        candidate_ids: List of candidate user IDs
        max_distance_km: Location radius in km

    Returns:
        Dictionary with match result:
        {
            'user_id': int,
            'match_score': float,
            'compatibility_breakdown': dict,
            'distance_km': float
        }

    Raises:
        ValueError: If no compatible match found
    """
    if max_distance_km is None:
        max_distance_km = CONFIG.MAX_DISTANCE_KM

    # Load profiles asynchronously
    all_ids = [user_id] + candidate_ids
    profiles = await load_user_profiles(all_ids)

    if user_id not in profiles.index:
        raise ValueError(f"User profile not found: {user_id}")

    # Filter candidates to those who exist in loaded profiles
    valid_candidate_ids = [cid for cid in candidate_ids if cid in profiles.index]
    if not valid_candidate_ids:
        raise ValueError("No valid candidate profiles found")

    user_profile = profiles.loc[user_id]
    candidates = profiles.loc[valid_candidate_ids]

    # Apply direct lookup filters
    candidates = apply_direct_lookups(user_profile, candidates)
    if candidates.empty:
        raise ValueError("No candidates passed direct lookup filters")

    # Apply location filter
    candidates = filter_by_location_radius(
        user_profile['latitude'],
        user_profile['longitude'],
        candidates,
        radius_km=max_distance_km
    )

    if candidates.empty:
        raise ValueError(f"No candidates within {max_distance_km}km radius")

    # Add distance column
    candidates = add_distance_column(
        user_profile['latitude'],
        user_profile['longitude'],
        candidates
    )

    # Get best match (first candidate after filtering is best match)
    best_match_id = candidates.index[0]
    best_match = candidates.loc[best_match_id]

    # Encode features for scoring
    user_features = encode_user_profile(user_profile)
    candidate_features = preprocess_profiles(candidates, apply_scaling=True)

    # Calculate match score for best match
    match_features = candidate_features.loc[[best_match_id]]
    match_score, breakdown = calculate_batch_match_scores(
        user_profile,
        candidates.loc[[best_match_id]],
        user_features.reshape(1, -1),
        match_features
    )

    return {
        'user_id': user_id,
        'match_score': match_score,
        'compatibility_breakdown': breakdown,
        'distance_km': best_match['distance_km']
    }


def explain_match(
    user_id: str,
    candidate_id: str
) -> Dict:
    """
    Explain why two users match (or don't match).

    Debugging/transparency tool to show detailed compatibility breakdown.

    Args:
        user_id: First user ID
        candidate_id: Second user ID

    Returns:
        Detailed compatibility analysis

    Example:
        >>> explanation = explain_match(123, 456)
        >>> explanation['compatibility_breakdown']['location_score']
        0.95  # Very close geographically
    """
    # Load profiles
    profiles = sync_load_user_profiles([user_id, candidate_id])
    if len(profiles) != 2:
        raise KeyError("One or both user profiles not found")

    user_profile = profiles.loc[user_id]
    candidate_profile = profiles.loc[candidate_id]

    # Encode features
    user_features = encode_user_profile(user_profile)
    candidate_features = encode_user_profile(candidate_profile)

    # Calculate match score
    match_score, breakdown = calculate_match_score(
        user_profile,
        candidate_profile,
        user_features,
        candidate_features
    )

    # Add feature comparison
    from .preprocessing import get_feature_names
    feature_names = get_feature_names()

    feature_comparison = {}
    for i, name in enumerate(feature_names):
        feature_comparison[name] = {
            'user_value': float(user_features[i]),
            'candidate_value': float(candidate_features[i]),
            'difference': abs(float(user_features[i]) - float(candidate_features[i]))
        }

    return {
        'user_id': user_id,
        'candidate_id': candidate_id,
        'match_score': match_score,
        'compatibility_breakdown': breakdown,
        'feature_comparison': feature_comparison
    }

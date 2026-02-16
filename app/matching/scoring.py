"""
Match score calculation using Bray-Curtis dissimilarity.

Adapted from matchmaker's match_score_calculator.py.
Uses Bray-Curtis distance to calculate similarity between user and candidate feature vectors.

Bray-Curtis Distance:
- Measures dissimilarity between two samples
- Range: [0, 1] where 0 = identical, 1 = completely different
- Formula: BC = Σ|u_i - v_i| / Σ(u_i + v_i)
- Well-suited for comparing feature vectors with different scales
"""
import math
import numpy as np
import pandas as pd
from scipy.spatial.distance import braycurtis
from typing import Dict, Tuple

from .config import CONFIG
from .preprocessing import DIRECT_LOOKUP_FEATURES, get_feature_names
from .location import haversine_distance


def calculate_match_score(
    user_profile: pd.Series,
    candidate_profile: pd.Series,
    user_features: np.ndarray,
    candidate_features: np.ndarray
) -> Tuple[float, Dict]:
    """
    Calculate overall match score between user and candidate.

    Uses Bray-Curtis distance on encoded feature vectors, then converts to
    a percentage score (higher = better match).

    Args:
        user_profile: User's raw profile data (for breakdown details)
        candidate_profile: Candidate's raw profile data (for breakdown details)
        user_features: User's encoded feature vector
        candidate_features: Candidate's encoded feature vector

    Returns:
        Tuple of (match_score, compatibility_breakdown):
        - match_score: Integer percentage 0-100 (higher = better match)
        - compatibility_breakdown: Dict with detailed scores per feature category

    Example:
        >>> user_profile = pd.Series({'age': 28, 'latitude': 40.7, ...})
        >>> candidate_profile = pd.Series({'age': 30, 'latitude': 40.8, ...})
        >>> user_vec = np.array([0.5, 0.5, 0.28, ...])
        >>> candidate_vec = np.array([0.51, 0.51, 0.30, ...])
        >>> score, breakdown = calculate_match_score(
        ...     user_profile, candidate_profile, user_vec, candidate_vec
        ... )
        >>> score
        87  # 87% overall compatibility
        >>> breakdown['location_score']
        0.95  # Very close geographically
    """
    # Calculate Bray-Curtis distance
    # Distance is between 0 (identical) and 1 (completely different)
    distance = braycurtis(
        user_features.astype(float),
        candidate_features.astype(float)
    )

    # Convert distance to similarity score (0-100)
    # Flip so higher = more similar, convert to percentage, round down
    match_score = math.floor((1 - distance) * 100)

    # Calculate detailed breakdown by feature category
    breakdown = calculate_compatibility_breakdown(
        user_profile,
        candidate_profile,
        user_features,
        candidate_features
    )

    breakdown['overall_score'] = match_score

    return match_score, breakdown


def calculate_compatibility_breakdown(
    user_profile: pd.Series,
    candidate_profile: pd.Series,
    user_features: np.ndarray,
    candidate_features: np.ndarray
) -> Dict:
    """
    Calculate detailed compatibility scores per feature category.

    Provides granular breakdown for UI display (e.g., "Location: 95%, Interests: 72%").

    Args:
        user_profile: User's raw profile data
        candidate_profile: Candidate's raw profile data
        user_features: User's encoded feature vector
        candidate_features: Candidate's encoded feature vector

    Returns:
        Dictionary with per-category scores and details

    Example:
        >>> breakdown = calculate_compatibility_breakdown(...)
        >>> breakdown
        {
            'location_score': 0.95,
            'distance_km': 5.2,
            'age_score': 0.88,
            'age_difference': 2,
            'interests_score': 0.72,
            'shared_interests': ['sports', 'music'],
            'lifestyle_score': 0.60
        }
    """
    breakdown = {}

    # 1. Location Score
    user_lat, user_lng = user_profile['latitude'], user_profile['longitude']
    cand_lat, cand_lng = candidate_profile['latitude'], candidate_profile['longitude']

    distance_km = haversine_distance(user_lat, user_lng, cand_lat, cand_lng)
    breakdown['distance_km'] = round(distance_km, 2)

    # Location score: inverse of distance (normalized by max distance)
    location_score = max(0.0, 1.0 - (distance_km / CONFIG.MAX_DISTANCE_KM))
    breakdown['location_score'] = round(location_score, 2)

    # 2. Age Score
    age_diff = abs(user_profile['age'] - candidate_profile['age'])
    breakdown['age_difference'] = age_diff

    # Age score: inverse of difference (normalized by max acceptable difference)
    age_score = max(0.0, 1.0 - (age_diff / CONFIG.MAX_AGE_DIFFERENCE))
    breakdown['age_score'] = round(age_score, 2)

    # 3. Interests Score
    user_interests = set(user_profile.get('interests', []))
    cand_interests = set(candidate_profile.get('interests', []))

    shared_interests = user_interests & cand_interests
    breakdown['shared_interests'] = list(shared_interests)
    breakdown['shared_interest_count'] = len(shared_interests)

    # Jaccard similarity for interests
    union = user_interests | cand_interests
    interests_score = len(shared_interests) / len(union) if union else 0.0
    breakdown['interests_score'] = round(interests_score, 2)

    # 4. Lifestyle Score
    lifestyle_score = calculate_lifestyle_compatibility(user_profile, candidate_profile)
    breakdown['lifestyle_score'] = round(lifestyle_score, 2)

    # Lifestyle details
    breakdown['lifestyle_details'] = {
        'smoking_match': user_profile.get('smoking') == candidate_profile.get('smoking'),
        'drinking_match': user_profile.get('drinking') == candidate_profile.get('drinking'),
        'pets_match': user_profile.get('pets') == candidate_profile.get('pets')
    }

    return breakdown


def calculate_lifestyle_compatibility(
    user_profile: pd.Series,
    candidate_profile: pd.Series
) -> float:
    """
    Calculate lifestyle compatibility score (smoking, drinking, pets).

    Args:
        user_profile: User's profile with lifestyle fields
        candidate_profile: Candidate's profile with lifestyle fields

    Returns:
        Score between 0.0 and 1.0 (average of 3 lifestyle factors)

    Example:
        >>> user = pd.Series({'smoking': 'never', 'drinking': 'socially', 'pets': 'dogs'})
        >>> candidate = pd.Series({'smoking': 'never', 'drinking': 'rarely', 'pets': 'dogs'})
        >>> calculate_lifestyle_compatibility(user, candidate)
        0.833  # 2 exact matches (smoking, pets) + 1 close match (drinking)
    """
    scores = []

    # Smoking compatibility
    smoking_score = _calculate_ordinal_similarity(
        user_profile.get('smoking', 'never'),
        candidate_profile.get('smoking', 'never'),
        ['never', 'sometimes', 'regularly']
    )
    scores.append(smoking_score)

    # Drinking compatibility
    drinking_score = _calculate_ordinal_similarity(
        user_profile.get('drinking', 'never'),
        candidate_profile.get('drinking', 'never'),
        ['never', 'rarely', 'socially', 'often', 'regularly']
    )
    scores.append(drinking_score)

    # Pets compatibility
    pets_score = _calculate_ordinal_similarity(
        user_profile.get('pets', 'none'),
        candidate_profile.get('pets', 'none'),
        ['none', 'cats', 'dogs', 'both']
    )
    scores.append(pets_score)

    # Average of all lifestyle scores
    return sum(scores) / len(scores)


def _calculate_ordinal_similarity(
    value1: str,
    value2: str,
    ordinal_scale: list
) -> float:
    """
    Calculate similarity between two ordinal values.

    Args:
        value1: First value
        value2: Second value
        ordinal_scale: Ordered list of possible values (e.g., ['never', 'sometimes', 'often'])

    Returns:
        Similarity score 0.0 to 1.0 (1.0 = exact match, decreases with distance)

    Example:
        >>> _calculate_ordinal_similarity('never', 'sometimes', ['never', 'sometimes', 'often'])
        0.5  # 1 step apart on 2-step scale
    """
    try:
        idx1 = ordinal_scale.index(value1)
        idx2 = ordinal_scale.index(value2)
    except ValueError:
        # Value not in scale, assume worst match
        return 0.0

    # Calculate normalized distance
    max_distance = len(ordinal_scale) - 1
    if max_distance == 0:
        return 1.0  # Only one value in scale

    distance = abs(idx1 - idx2)
    similarity = 1.0 - (distance / max_distance)

    return similarity


def calculate_batch_match_scores(
    user_profile: pd.Series,
    candidates: pd.DataFrame,
    user_features: np.ndarray,
    candidate_features: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate match scores for multiple candidates at once.

    Args:
        user_profile: User's raw profile data
        candidates: DataFrame with candidate profiles
        user_features: User's encoded feature vector
        candidate_features: DataFrame with candidates' encoded features

    Returns:
        DataFrame with added 'match_score' and 'breakdown' columns

    Example:
        >>> candidates = pd.DataFrame({...})  # 10 candidates
        >>> candidate_features = pd.DataFrame(...)  # 10x21 feature matrix
        >>> scored = calculate_batch_match_scores(
        ...     user_profile, candidates, user_features, candidate_features
        ... )
        >>> scored['match_score'].mean()
        73.2  # Average match score
    """
    if candidates.empty:
        candidates = candidates.copy()
        candidates['match_score'] = []
        candidates['breakdown'] = []
        return candidates

    candidates = candidates.copy()
    match_scores = []
    breakdowns = []

    for idx in candidates.index:
        candidate_profile = candidates.loc[idx]
        candidate_feature_vector = candidate_features.loc[idx].values

        score, breakdown = calculate_match_score(
            user_profile,
            candidate_profile,
            user_features,
            candidate_feature_vector
        )

        match_scores.append(score)
        breakdowns.append(breakdown)

    candidates['match_score'] = match_scores
    candidates['breakdown'] = breakdowns

    return candidates


def get_top_matches(
    scored_candidates: pd.DataFrame,
    top_n: int = 5,
    min_score: float = None
) -> pd.DataFrame:
    """
    Get top N matches sorted by score, optionally filtered by minimum score.

    Args:
        scored_candidates: DataFrame with 'match_score' column
        top_n: Number of top matches to return (default: 5)
        min_score: Minimum acceptable score (default: CONFIG.MIN_MATCH_SCORE)

    Returns:
        Filtered and sorted DataFrame with top matches

    Example:
        >>> scored = pd.DataFrame({'match_score': [87, 92, 45, 78, 88]})
        >>> top = get_top_matches(scored, top_n=3, min_score=70)
        >>> top['match_score'].tolist()
        [92, 88, 87]  # Top 3 above threshold
    """
    if scored_candidates.empty:
        return scored_candidates

    if min_score is None:
        min_score = CONFIG.MIN_MATCH_SCORE * 100  # Convert to percentage

    # Filter by minimum score
    filtered = scored_candidates[scored_candidates['match_score'] >= min_score]

    # Sort by score (descending) and take top N
    top_matches = filtered.nlargest(top_n, 'match_score')

    return top_matches

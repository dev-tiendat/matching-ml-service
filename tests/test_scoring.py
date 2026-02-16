"""
Unit tests for scoring module (Bray-Curtis match calculation).
"""
import pytest
import numpy as np
import pandas as pd
from app.matching.scoring import (
    calculate_match_score,
    calculate_compatibility_breakdown,
    calculate_lifestyle_compatibility,
    _calculate_ordinal_similarity,
    calculate_batch_match_scores,
    get_top_matches
)


def test_calculate_ordinal_similarity_exact_match():
    """Exact match should score 1.0"""
    similarity = _calculate_ordinal_similarity(
        'never',
        'never',
        ['never', 'sometimes', 'often']
    )
    assert similarity == 1.0


def test_calculate_ordinal_similarity_max_distance():
    """Maximum distance should score 0.0"""
    similarity = _calculate_ordinal_similarity(
        'never',
        'often',
        ['never', 'sometimes', 'often']
    )
    assert similarity == 0.0


def test_calculate_ordinal_similarity_halfway():
    """Halfway distance should score 0.5"""
    similarity = _calculate_ordinal_similarity(
        'never',
        'sometimes',
        ['never', 'sometimes', 'often']
    )
    assert similarity == 0.5


def test_calculate_ordinal_similarity_invalid_value():
    """Invalid value should return 0.0"""
    similarity = _calculate_ordinal_similarity(
        'invalid',
        'sometimes',
        ['never', 'sometimes', 'often']
    )
    assert similarity == 0.0


def test_calculate_lifestyle_compatibility():
    """Test lifestyle compatibility calculation"""
    user = pd.Series({
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    candidate = pd.Series({
        'smoking': 'never',  # Exact match
        'drinking': 'rarely',  # Close match
        'pets': 'dogs'  # Exact match
    })

    score = calculate_lifestyle_compatibility(user, candidate)

    # Should be high (2 exact matches, 1 close)
    assert 0.7 < score <= 1.0


def test_calculate_match_score_identical_profiles():
    """Identical profiles should score very high (near 100)"""
    user = pd.Series({
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports', 'music'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    candidate = user.copy()

    # Create identical feature vectors
    user_features = np.array([0.5] * 21)
    candidate_features = np.array([0.5] * 21)

    score, breakdown = calculate_match_score(
        user,
        candidate,
        user_features,
        candidate_features
    )

    # Identical vectors should score 100 (Bray-Curtis distance = 0)
    assert score == 100
    assert breakdown['overall_score'] == 100


def test_calculate_match_score_different_profiles():
    """Different profiles should score lower"""
    user = pd.Series({
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports', 'music'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    candidate = pd.Series({
        'age': 45,
        'latitude': 34.0,
        'longitude': -118.2,
        'interests': ['cooking', 'reading'],
        'smoking': 'regularly',
        'drinking': 'often',
        'pets': 'none'
    })

    # Create different feature vectors
    user_features = np.array([0.5] * 21)
    candidate_features = np.array([0.2] * 21)

    score, breakdown = calculate_match_score(
        user,
        candidate,
        user_features,
        candidate_features
    )

    # Should score lower due to differences
    assert 0 <= score < 100


def test_calculate_compatibility_breakdown():
    """Test detailed compatibility breakdown"""
    user = pd.Series({
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports', 'music'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    candidate = pd.Series({
        'age': 30,
        'latitude': 40.8,
        'longitude': -74.1,
        'interests': ['music', 'travel'],
        'smoking': 'never',
        'drinking': 'rarely',
        'pets': 'dogs'
    })

    user_features = np.array([0.5] * 21)
    candidate_features = np.array([0.5] * 21)

    breakdown = calculate_compatibility_breakdown(
        user,
        candidate,
        user_features,
        candidate_features
    )

    # Check required fields
    assert 'location_score' in breakdown
    assert 'distance_km' in breakdown
    assert 'age_score' in breakdown
    assert 'age_difference' in breakdown
    assert 'interests_score' in breakdown
    assert 'shared_interests' in breakdown
    assert 'lifestyle_score' in breakdown


def test_calculate_compatibility_breakdown_shared_interests():
    """Test shared interests are correctly identified"""
    user = pd.Series({
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports', 'music', 'travel'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    candidate = pd.Series({
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['music', 'travel', 'cooking'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    user_features = np.array([0.5] * 21)
    candidate_features = np.array([0.5] * 21)

    breakdown = calculate_compatibility_breakdown(
        user,
        candidate,
        user_features,
        candidate_features
    )

    # Should find 2 shared interests: music, travel
    assert breakdown['shared_interest_count'] == 2
    assert 'music' in breakdown['shared_interests']
    assert 'travel' in breakdown['shared_interests']


def test_calculate_batch_match_scores():
    """Test batch scoring of multiple candidates"""
    user = pd.Series({
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    candidates = pd.DataFrame({
        'age': [30, 32],
        'latitude': [40.8, 40.9],
        'longitude': [-74.1, -74.2],
        'interests': [['sports'], ['music']],
        'smoking': ['never', 'sometimes'],
        'drinking': ['socially', 'rarely'],
        'pets': ['dogs', 'cats']
    })

    user_features = np.array([0.5] * 21)
    candidate_features = pd.DataFrame(
        [[0.5] * 21, [0.4] * 21],
        index=candidates.index
    )

    scored = calculate_batch_match_scores(
        user,
        candidates,
        user_features,
        candidate_features
    )

    # Should have match_score and breakdown columns
    assert 'match_score' in scored.columns
    assert 'breakdown' in scored.columns
    assert len(scored) == 2


def test_calculate_batch_match_scores_empty():
    """Empty candidates should return empty with added columns"""
    user = pd.Series({
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    candidates = pd.DataFrame()
    user_features = np.array([0.5] * 21)
    candidate_features = pd.DataFrame()

    scored = calculate_batch_match_scores(
        user,
        candidates,
        user_features,
        candidate_features
    )

    assert scored.empty
    assert 'match_score' in scored.columns
    assert 'breakdown' in scored.columns


def test_get_top_matches():
    """Test getting top N matches"""
    scored = pd.DataFrame({
        'id': [1, 2, 3, 4, 5],
        'match_score': [87, 92, 45, 78, 88]
    })

    top = get_top_matches(scored, top_n=3, min_score=70)

    # Should return top 3 scores above 70
    assert len(top) == 3
    assert top.iloc[0]['match_score'] == 92
    assert top.iloc[1]['match_score'] == 88
    assert top.iloc[2]['match_score'] == 87


def test_get_top_matches_with_threshold():
    """Test minimum score threshold filtering"""
    scored = pd.DataFrame({
        'id': [1, 2, 3],
        'match_score': [87, 45, 78]
    })

    top = get_top_matches(scored, top_n=5, min_score=70)

    # Should only return scores >= 70
    assert len(top) == 2
    assert 45 not in top['match_score'].values


def test_get_top_matches_empty():
    """Empty DataFrame should return empty"""
    scored = pd.DataFrame()
    top = get_top_matches(scored, top_n=5)

    assert top.empty


def test_lifestyle_compatibility_all_match():
    """Perfect lifestyle match should score 1.0"""
    user = pd.Series({
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    candidate = user.copy()

    score = calculate_lifestyle_compatibility(user, candidate)

    assert score == 1.0


def test_lifestyle_compatibility_no_match():
    """No lifestyle match should score low"""
    user = pd.Series({
        'smoking': 'never',
        'drinking': 'never',
        'pets': 'none'
    })

    candidate = pd.Series({
        'smoking': 'regularly',
        'drinking': 'regularly',
        'pets': 'both'
    })

    score = calculate_lifestyle_compatibility(user, candidate)

    # Should score very low (near 0)
    assert score < 0.5

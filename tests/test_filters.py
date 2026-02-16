"""
Unit tests for direct lookup filters module.
"""
import pytest
import pandas as pd
from app.matching.filters import (
    apply_direct_lookups,
    filter_by_gender_orientation,
    filter_by_language,
    filter_by_age_range,
    count_shared_interests,
    filter_by_minimum_interests
)


def test_filter_straight_male():
    """Straight male should match straight/bisexual females"""
    user = pd.Series({
        'gender': 'male',
        'orientation': 'straight',
        'languages': ['english']
    })

    candidates = pd.DataFrame({
        'id': [1, 2, 3, 4],
        'gender': ['female', 'female', 'male', 'female'],
        'orientation': ['straight', 'bisexual', 'gay', 'gay'],
        'languages': [['english'], ['english'], ['english'], ['english']]
    })

    filtered = apply_direct_lookups(user, candidates)

    # Should match candidates 1 and 2 (straight and bisexual females)
    assert len(filtered) == 2
    assert 1 in filtered['id'].values
    assert 2 in filtered['id'].values


def test_filter_gay_female():
    """Gay female should match gay/bisexual females"""
    user = pd.Series({
        'gender': 'female',
        'orientation': 'gay',
        'languages': ['english']
    })

    candidates = pd.DataFrame({
        'id': [1, 2, 3, 4],
        'gender': ['female', 'female', 'male', 'female'],
        'orientation': ['gay', 'bisexual', 'gay', 'straight'],
        'languages': [['english'], ['english'], ['english'], ['english']]
    })

    filtered = apply_direct_lookups(user, candidates)

    # Should match candidates 1 and 2 (gay and bisexual females)
    assert len(filtered) == 2
    assert 1 in filtered['id'].values
    assert 2 in filtered['id'].values


def test_filter_bisexual_male():
    """Bisexual male should match gay/bi males and straight/bi females"""
    user = pd.Series({
        'gender': 'male',
        'orientation': 'bisexual',
        'languages': ['english']
    })

    candidates = pd.DataFrame({
        'id': [1, 2, 3, 4, 5],
        'gender': ['male', 'male', 'female', 'female', 'male'],
        'orientation': ['gay', 'bisexual', 'straight', 'bisexual', 'straight'],
        'languages': [['english'], ['english'], ['english'], ['english'], ['english']]
    })

    filtered = apply_direct_lookups(user, candidates)

    # Should match 1, 2 (gay/bi males) and 3, 4 (straight/bi females)
    assert len(filtered) == 4
    assert 1 in filtered['id'].values
    assert 2 in filtered['id'].values
    assert 3 in filtered['id'].values
    assert 4 in filtered['id'].values
    assert 5 not in filtered['id'].values  # Straight male excluded


def test_filter_by_language_overlap():
    """Should match candidates with at least one shared language"""
    user = pd.Series({
        'gender': 'male',
        'orientation': 'straight',
        'languages': ['english', 'spanish']
    })

    candidates = pd.DataFrame({
        'id': [1, 2, 3],
        'gender': ['female', 'female', 'female'],
        'orientation': ['straight', 'straight', 'straight'],
        'languages': [['english'], ['french'], ['spanish', 'french']]
    })

    filtered = apply_direct_lookups(user, candidates)

    # Should match 1 (english) and 3 (spanish), exclude 2 (no overlap)
    assert len(filtered) == 2
    assert 1 in filtered['id'].values
    assert 3 in filtered['id'].values
    assert 2 not in filtered['id'].values


def test_filter_empty_candidates():
    """Empty candidates should return empty"""
    user = pd.Series({
        'gender': 'male',
        'orientation': 'straight',
        'languages': ['english']
    })

    candidates = pd.DataFrame()
    filtered = apply_direct_lookups(user, candidates)

    assert filtered.empty


def test_filter_missing_user_fields():
    """Should raise KeyError if user missing required fields"""
    user = pd.Series({'gender': 'male'})  # Missing orientation and languages

    candidates = pd.DataFrame({
        'id': [1],
        'gender': ['female'],
        'orientation': ['straight'],
        'languages': [['english']]
    })

    with pytest.raises(KeyError):
        apply_direct_lookups(user, candidates)


def test_filter_by_age_range():
    """Filter candidates within age range"""
    candidates = pd.DataFrame({
        'id': [1, 2, 3, 4],
        'age': [28, 32, 45, 55]
    })

    filtered = filter_by_age_range(30, candidates, max_age_difference=20)

    # Should keep 28, 32, 45 (within 20 years)
    # Exclude 55 (25 years difference)
    assert len(filtered) == 3
    assert 1 in filtered['id'].values
    assert 2 in filtered['id'].values
    assert 3 in filtered['id'].values
    assert 4 not in filtered['id'].values


def test_count_shared_interests():
    """Count overlapping interests"""
    user_interests = ['sports', 'music', 'travel']
    candidate_interests = ['music', 'travel', 'cooking']

    count = count_shared_interests(user_interests, candidate_interests)

    assert count == 2  # 'music' and 'travel'


def test_count_shared_interests_no_overlap():
    """No shared interests should return 0"""
    count = count_shared_interests(['sports'], ['cooking'])
    assert count == 0


def test_count_shared_interests_identical():
    """Identical interests should return full count"""
    interests = ['sports', 'music', 'travel']
    count = count_shared_interests(interests, interests)
    assert count == 3


def test_filter_by_minimum_interests():
    """Filter candidates by minimum shared interests"""
    user = pd.Series({'interests': ['sports', 'music', 'travel']})

    candidates = pd.DataFrame({
        'id': [1, 2, 3],
        'interests': [
            ['sports', 'gaming'],  # 1 shared
            ['cooking'],  # 0 shared
            ['music', 'travel']  # 2 shared
        ]
    })

    # Require at least 2 shared interests
    filtered = filter_by_minimum_interests(user, candidates, min_shared_interests=2)

    assert len(filtered) == 1
    assert 3 in filtered['id'].values


def test_filter_by_gender_orientation_straight_female():
    """Straight female should match straight/bisexual males"""
    user = pd.Series({'gender': 'female', 'orientation': 'straight'})

    candidates = pd.DataFrame({
        'id': [1, 2, 3],
        'gender': ['male', 'male', 'female'],
        'orientation': ['straight', 'bisexual', 'gay']
    })

    filtered = filter_by_gender_orientation(user, candidates)

    assert len(filtered) == 2
    assert 1 in filtered['id'].values
    assert 2 in filtered['id'].values


def test_filter_by_language_no_user_languages():
    """If user has no languages, don't filter"""
    user = pd.Series({'languages': []})

    candidates = pd.DataFrame({
        'id': [1, 2],
        'languages': [['english'], ['french']]
    })

    filtered = filter_by_language(user, candidates)

    # Should return all candidates (no filtering)
    assert len(filtered) == 2


def test_filter_by_language_string_input():
    """Handle case where languages is a string instead of list"""
    user = pd.Series({'languages': ['english']})

    candidates = pd.DataFrame({
        'id': [1],
        'languages': ['english']  # String instead of list
    })

    filtered = filter_by_language(user, candidates)

    assert len(filtered) == 1

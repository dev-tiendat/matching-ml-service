"""
Unit tests for preprocessing module (feature encoding).
"""
import pytest
import numpy as np
import pandas as pd
from app.matching.preprocessing import (
    encode_user_profile,
    encode_multiple_profiles,
    apply_feature_scaling,
    preprocess_profiles,
    calculate_interest_similarity,
    validate_profile_data,
    get_feature_names
)
from app.matching.config import CONFIG


def test_encode_user_profile_basic():
    """Test basic user encoding"""
    user = {
        'age': 28,
        'latitude': 40.7128,
        'longitude': -74.0060,
        'interests': ['sports', 'music'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    }

    vector = encode_user_profile(user)

    # Check vector length: 2 (location) + 1 (age) + 15 (interests) + 3 (lifestyle)
    expected_length = CONFIG.get_num_features()
    assert len(vector) == expected_length


def test_encode_user_profile_normalized_ranges():
    """Test that features are normalized to correct ranges"""
    user = {
        'age': 50,
        'latitude': 0.0,  # Equator
        'longitude': 0.0,  # Prime Meridian
        'interests': [],
        'smoking': 'never',
        'drinking': 'never',
        'pets': 'none'
    }

    vector = encode_user_profile(user)

    # Latitude normalized: (0 + 90) / 180 = 0.5
    assert abs(vector[0] - 0.5) < 0.001

    # Longitude normalized: (0 + 180) / 360 = 0.5
    assert abs(vector[1] - 0.5) < 0.001

    # Age normalized with min-max scaling: (50 - 18) / (100 - 18) = 32/82 ≈ 0.39
    # Using proper min-max scaling instead of simple division by 100
    expected_age_normalized = (50 - 18) / (100 - 18)  # MIN_AGE=18, MAX_AGE=100 from CONFIG
    assert abs(vector[2] - expected_age_normalized) < 0.001


def test_encode_interests_multi_hot():
    """Test interest encoding is multi-hot"""
    user = {
        'age': 25,
        'latitude': 0,
        'longitude': 0,
        'interests': ['sports', 'gaming'],
        'smoking': 'never',
        'drinking': 'never',
        'pets': 'none'
    }

    vector = encode_user_profile(user)

    # Interests start at index 3
    interest_start = 3
    interest_end = 3 + len(CONFIG.INTEREST_LIST)
    interest_vector = vector[interest_start:interest_end]

    # Should be binary (0 or 1)
    assert all(val in [0, 1] for val in interest_vector)

    # Should have exactly 2 interests encoded
    assert sum(interest_vector) == 2


def test_encode_lifestyle_ordinal():
    """Test lifestyle encoding uses ordinal values"""
    user = {
        'age': 25,
        'latitude': 0,
        'longitude': 0,
        'interests': [],
        'smoking': 'regularly',  # Should be 1.0
        'drinking': 'socially',  # Should be 0.5
        'pets': 'none'  # Should be 0.0
    }

    vector = encode_user_profile(user)

    # Lifestyle features are last 3
    smoking = vector[-3]
    drinking = vector[-2]
    pets = vector[-1]

    assert smoking == 1.0
    assert drinking == 0.5
    assert pets == 0.0


def test_encode_missing_required_field():
    """Should raise KeyError if required field missing"""
    user = {'age': 25}  # Missing many required fields

    with pytest.raises(KeyError):
        encode_user_profile(user)


def test_encode_multiple_profiles():
    """Test encoding multiple profiles at once"""
    profiles = pd.DataFrame({
        'age': [28, 32],
        'latitude': [40.7, 34.0],
        'longitude': [-74.0, -118.2],
        'interests': [['sports'], ['music', 'travel']],
        'smoking': ['never', 'sometimes'],
        'drinking': ['socially', 'rarely'],
        'pets': ['dogs', 'none']
    })

    encoded = encode_multiple_profiles(profiles)

    assert encoded.shape[0] == 2  # 2 users
    assert encoded.shape[1] == CONFIG.get_num_features()


def test_encode_multiple_profiles_empty():
    """Empty DataFrame should return empty with correct columns"""
    profiles = pd.DataFrame()
    encoded = encode_multiple_profiles(profiles)

    assert encoded.empty
    assert encoded.shape[1] == CONFIG.get_num_features()


def test_apply_feature_scaling():
    """Test feature scaling applies correct ranges"""
    # Create dummy features
    features = pd.DataFrame(np.random.rand(10, CONFIG.get_num_features()))

    scaled = apply_feature_scaling(features)

    # Location features should be scaled to (0, 4.0) - allow small floating point tolerance
    assert scaled.iloc[:, 0].max() <= 4.0 + 1e-10
    assert scaled.iloc[:, 1].max() <= 4.0 + 1e-10

    # Age feature should be scaled to (0, 2.0)
    assert scaled.iloc[:, 2].max() <= 2.0 + 1e-10


def test_preprocess_profiles_complete():
    """Test complete preprocessing pipeline"""
    profiles = pd.DataFrame({
        'age': [28, 32],
        'latitude': [40.7, 34.0],
        'longitude': [-74.0, -118.2],
        'interests': [['sports'], ['music']],
        'smoking': ['never', 'sometimes'],
        'drinking': ['socially', 'rarely'],
        'pets': ['dogs', 'none']
    })

    preprocessed = preprocess_profiles(profiles, apply_scaling=True)

    assert preprocessed.shape[0] == 2
    assert preprocessed.shape[1] == CONFIG.get_num_features()


def test_calculate_interest_similarity_identical():
    """Identical interests should score 1.0"""
    interests = ['sports', 'music', 'travel']
    similarity = calculate_interest_similarity(interests, interests)

    assert similarity == 1.0


def test_calculate_interest_similarity_no_overlap():
    """No shared interests should score 0.0"""
    similarity = calculate_interest_similarity(['sports'], ['cooking'])

    assert similarity == 0.0


def test_calculate_interest_similarity_partial():
    """Partial overlap should give Jaccard score"""
    user_interests = ['sports', 'music', 'travel']
    candidate_interests = ['music', 'travel', 'cooking']

    similarity = calculate_interest_similarity(user_interests, candidate_interests)

    # Intersection: {music, travel} = 2
    # Union: {sports, music, travel, cooking} = 4
    # Jaccard: 2/4 = 0.5
    assert similarity == 0.5


def test_calculate_interest_similarity_both_empty():
    """Both empty should score 1.0 (perfect match)"""
    similarity = calculate_interest_similarity([], [])
    assert similarity == 1.0


def test_validate_profile_data_valid():
    """Valid profile should pass validation"""
    profile = {
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    }

    assert validate_profile_data(profile) is True


def test_validate_profile_data_invalid_age():
    """Invalid age should fail validation"""
    profile = {
        'age': 150,  # Invalid
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    }

    assert validate_profile_data(profile) is False


def test_validate_profile_data_invalid_coordinates():
    """Invalid coordinates should fail validation"""
    profile = {
        'age': 28,
        'latitude': 100.0,  # Invalid (> 90)
        'longitude': -74.0,
        'interests': ['sports'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    }

    assert validate_profile_data(profile) is False


def test_validate_profile_data_invalid_smoking():
    """Invalid smoking value should fail validation"""
    profile = {
        'age': 28,
        'latitude': 40.7,
        'longitude': -74.0,
        'interests': ['sports'],
        'smoking': 'always',  # Invalid (not in SMOKING_MAP)
        'drinking': 'socially',
        'pets': 'dogs'
    }

    assert validate_profile_data(profile) is False


def test_get_feature_names():
    """Test feature name generation"""
    names = get_feature_names()

    assert len(names) == CONFIG.get_num_features()
    assert names[0] == 'latitude'
    assert names[1] == 'longitude'
    assert names[2] == 'age'
    assert 'interest_sports' in names
    assert 'smoking' in names
    assert 'drinking' in names
    assert 'pets' in names


def test_encode_user_profile_from_series():
    """Test encoding from pandas Series (not just dict)"""
    user = pd.Series({
        'age': 28,
        'latitude': 40.7128,
        'longitude': -74.0060,
        'interests': ['sports', 'music'],
        'smoking': 'never',
        'drinking': 'socially',
        'pets': 'dogs'
    })

    vector = encode_user_profile(user)

    assert len(vector) == CONFIG.get_num_features()
    assert isinstance(vector, np.ndarray)

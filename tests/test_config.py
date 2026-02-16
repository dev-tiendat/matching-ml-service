"""
Unit tests for matching configuration module.
"""
import pytest
from app.matching.config import MatchingConfig, CONFIG


def test_config_weights_sum_to_one():
    """Test that feature weights sum to 1.0"""
    config = MatchingConfig()
    weights = config.get_feature_weights()
    total = sum(weights.values())

    assert abs(total - 1.0) < 0.001, f"Weights must sum to 1.0, got {total}"


def test_config_validation():
    """Test weight validation method"""
    config = MatchingConfig()
    assert config.validate_weights() is True


def test_config_feature_weights():
    """Test individual feature weights are correct"""
    config = MatchingConfig()
    weights = config.get_feature_weights()

    assert weights['location'] == 0.4
    assert weights['interests'] == 0.25
    assert weights['age'] == 0.2
    assert weights['lifestyle'] == 0.15


def test_config_interest_list():
    """Test interest list is initialized"""
    config = MatchingConfig()

    assert config.INTEREST_LIST is not None
    assert len(config.INTEREST_LIST) > 0
    assert 'sports' in config.INTEREST_LIST
    assert 'music' in config.INTEREST_LIST


def test_config_num_features():
    """Test feature count calculation"""
    config = MatchingConfig()
    num_features = config.get_num_features()

    # 2 (location) + 1 (age) + len(interests) + 3 (lifestyle)
    expected = 2 + 1 + len(config.INTEREST_LIST) + 3

    assert num_features == expected


def test_config_scale_ranges():
    """Test feature scaling ranges are positive"""
    config = MatchingConfig()

    assert config.LOCATION_SCALE_RANGE[0] == 0
    assert config.LOCATION_SCALE_RANGE[1] > 0

    assert config.AGE_SCALE_RANGE[0] == 0
    assert config.AGE_SCALE_RANGE[1] > 0

    assert config.INTERESTS_SCALE_RANGE[0] == 0
    assert config.INTERESTS_SCALE_RANGE[1] > 0

    assert config.LIFESTYLE_SCALE_RANGE[0] == 0
    assert config.LIFESTYLE_SCALE_RANGE[1] > 0


def test_global_config_instance():
    """Test global CONFIG instance is valid"""
    assert CONFIG is not None
    assert CONFIG.validate_weights() is True


def test_config_thresholds():
    """Test threshold values are sensible"""
    config = MatchingConfig()

    assert config.MAX_DISTANCE_KM > 0
    assert config.MAX_AGE_DIFFERENCE > 0
    assert config.MIN_INTEREST_OVERLAP >= 0
    assert 0 <= config.MIN_MATCH_SCORE <= 1.0
    assert config.KNN_NEIGHBORS > 0

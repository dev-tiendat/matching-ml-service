"""
Unit tests for location module (Haversine distance and filtering).
"""
import pytest
import pandas as pd
from app.matching.location import (
    haversine_distance,
    calculate_location_score,
    filter_by_location_radius,
    add_distance_column,
    normalize_coordinates,
    denormalize_coordinates
)


def test_haversine_same_point():
    """Same point should have 0 distance"""
    dist = haversine_distance(40.7128, -74.0060, 40.7128, -74.0060)
    assert dist == 0.0


def test_haversine_known_cities():
    """NYC to LA approximately 3936 km"""
    nyc_lat, nyc_lng = 40.7128, -74.0060
    la_lat, la_lng = 34.0522, -118.2437

    dist = haversine_distance(nyc_lat, nyc_lng, la_lat, la_lng)

    # Allow 5% tolerance
    assert 3700 < dist < 4100, f"Expected ~3936 km, got {dist}"


def test_haversine_symmetry():
    """Distance should be same regardless of order"""
    dist1 = haversine_distance(40.7, -74.0, 34.0, -118.2)
    dist2 = haversine_distance(34.0, -118.2, 40.7, -74.0)

    assert abs(dist1 - dist2) < 0.01


def test_location_score_same_location():
    """Same location should score 1.0"""
    score = calculate_location_score(
        (40.7, -74.0),
        (40.7, -74.0),
        max_distance_km=50
    )
    assert score == 1.0


def test_location_score_max_distance():
    """Distance >= max should score 0.0"""
    score = calculate_location_score(
        (40.7, -74.0),
        (34.0, -118.2),
        max_distance_km=50
    )
    assert score == 0.0


def test_location_score_halfway():
    """25km distance with 50km max should score ~0.5"""
    # Create two points roughly 25km apart
    # 1 degree latitude ≈ 111 km, so ~0.225 degrees ≈ 25 km
    score = calculate_location_score(
        (40.0, -74.0),
        (40.225, -74.0),
        max_distance_km=50
    )

    assert 0.45 < score < 0.55, f"Expected ~0.5, got {score}"


def test_filter_by_location_radius_empty():
    """Empty DataFrame should return empty"""
    candidates = pd.DataFrame()
    filtered = filter_by_location_radius(40.7, -74.0, candidates, radius_km=50)

    assert filtered.empty


def test_filter_by_location_radius():
    """Filter candidates within radius"""
    candidates = pd.DataFrame({
        'id': [1, 2, 3],
        'latitude': [40.7, 40.8, 45.0],  # First two close, third far
        'longitude': [-74.0, -74.1, -80.0]
    })

    filtered = filter_by_location_radius(40.7, -74.0, candidates, radius_km=50)

    # Should keep first two, exclude third
    assert len(filtered) == 2
    assert 1 in filtered['id'].values
    assert 2 in filtered['id'].values
    assert 3 not in filtered['id'].values


def test_filter_by_location_radius_missing_columns():
    """Should raise KeyError if lat/lng columns missing"""
    candidates = pd.DataFrame({'id': [1, 2]})

    with pytest.raises(KeyError):
        filter_by_location_radius(40.7, -74.0, candidates, radius_km=50)


def test_add_distance_column():
    """Add distance_km column to DataFrame"""
    candidates = pd.DataFrame({
        'id': [1, 2],
        'latitude': [40.7, 40.8],
        'longitude': [-74.0, -74.1]
    })

    with_distance = add_distance_column(40.7, -74.0, candidates)

    assert 'distance_km' in with_distance.columns
    assert with_distance.loc[0, 'distance_km'] == 0.0  # Same as user
    assert with_distance.loc[1, 'distance_km'] > 0  # Different location


def test_add_distance_column_empty():
    """Empty DataFrame should return empty with distance column"""
    candidates = pd.DataFrame()
    with_distance = add_distance_column(40.7, -74.0, candidates)

    assert with_distance.empty
    assert 'distance_km' in with_distance.columns


def test_normalize_coordinates_equator():
    """Equator at Prime Meridian should be (0.5, 0.5)"""
    norm_lat, norm_lng = normalize_coordinates(0.0, 0.0)

    assert norm_lat == 0.5
    assert norm_lng == 0.5


def test_normalize_coordinates_poles():
    """North Pole should be (1.0, _)"""
    norm_lat, _ = normalize_coordinates(90.0, 0.0)
    assert norm_lat == 1.0

    norm_lat, _ = normalize_coordinates(-90.0, 0.0)
    assert norm_lat == 0.0


def test_normalize_coordinates_dateline():
    """International Date Line should be (_, 1.0) or (_, 0.0)"""
    _, norm_lng = normalize_coordinates(0.0, 180.0)
    assert norm_lng == 1.0

    _, norm_lng = normalize_coordinates(0.0, -180.0)
    assert norm_lng == 0.0


def test_denormalize_coordinates_inverse():
    """Denormalize should be inverse of normalize"""
    original_lat, original_lng = 40.7128, -74.0060

    norm_lat, norm_lng = normalize_coordinates(original_lat, original_lng)
    restored_lat, restored_lng = denormalize_coordinates(norm_lat, norm_lng)

    assert abs(restored_lat - original_lat) < 0.0001
    assert abs(restored_lng - original_lng) < 0.0001


def test_normalize_coordinates_range():
    """Normalized coordinates should be in [0, 1] range"""
    test_coords = [
        (0, 0),
        (90, 180),
        (-90, -180),
        (40.7, -74.0),
        (-33.9, 151.2)  # Sydney
    ]

    for lat, lng in test_coords:
        norm_lat, norm_lng = normalize_coordinates(lat, lng)

        assert 0 <= norm_lat <= 1, f"lat {lat} normalized to {norm_lat}"
        assert 0 <= norm_lng <= 1, f"lng {lng} normalized to {norm_lng}"

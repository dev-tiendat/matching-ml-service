"""
Location-based filtering and distance calculation using Haversine formula.

This module provides utilities for calculating distances between geographic coordinates
and filtering candidates based on proximity to a user's location.

Key Concepts:
- Haversine formula: Calculates great-circle distance between two points on a sphere
- Used for accurate distance calculations on Earth's surface
- More accurate than simple lat/lng Euclidean distance for larger distances
"""
from math import radians, sin, cos, sqrt, atan2, asin
from typing import Tuple, Optional
import pandas as pd


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate distance between two points using Haversine formula.

    The Haversine formula determines the great-circle distance between two points
    on a sphere given their longitudes and latitudes. This is more accurate than
    Euclidean distance for geographic coordinates.

    Formula explanation:
    - a = sin²(Δlat/2) + cos(lat1) * cos(lat2) * sin²(Δlon/2)
    - c = 2 * atan2(√a, √(1−a))
    - distance = R * c (where R is Earth's radius)

    Args:
        lat1: Latitude of first point in degrees (-90 to 90)
        lon1: Longitude of first point in degrees (-180 to 180)
        lat2: Latitude of second point in degrees (-90 to 90)
        lon2: Longitude of second point in degrees (-180 to 180)

    Returns:
        Distance in kilometers (float)

    Raises:
        ValueError: If latitude or longitude values are out of valid ranges

    Example:
        >>> haversine_distance(40.7128, -74.0060, 34.0522, -118.2437)
        3936.04  # NYC to LA distance in km
    """
    # Validate latitude ranges
    if not (-90 <= lat1 <= 90):
        raise ValueError(f"Latitude must be in range [-90, 90], got lat1={lat1}")
    if not (-90 <= lat2 <= 90):
        raise ValueError(f"Latitude must be in range [-90, 90], got lat2={lat2}")

    # Validate longitude ranges
    if not (-180 <= lon1 <= 180):
        raise ValueError(f"Longitude must be in range [-180, 180], got lon1={lon1}")
    if not (-180 <= lon2 <= 180):
        raise ValueError(f"Longitude must be in range [-180, 180], got lon2={lon2}")

    # Earth's radius in kilometers
    R = 6371.0

    # Convert degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])

    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    distance = R * c

    return distance


def calculate_location_score(
    user_coords: Tuple[float, float],
    candidate_coords: Tuple[float, float],
    max_distance_km: float = 50
) -> float:
    """
    Calculate location similarity score (0.0 to 1.0) based on distance.

    Uses linear decay: closer candidates score higher.
    - Same location (0 km) = 1.0
    - Max distance (e.g., 50 km) = 0.0
    - Distances beyond max_distance also score 0.0

    Args:
        user_coords: (latitude, longitude) of user
        candidate_coords: (latitude, longitude) of candidate
        max_distance_km: Maximum distance for 0.0 score (default: 50)

    Returns:
        Score between 0.0 and 1.0 (1.0 = closest match)

    Example:
        >>> calculate_location_score((40.7, -74.0), (40.8, -74.0), max_distance_km=50)
        0.78  # ~11 km apart = 78% location score
    """
    distance = haversine_distance(
        user_coords[0], user_coords[1],
        candidate_coords[0], candidate_coords[1]
    )

    # Linear decay: closer = higher score
    # Clamp to [0.0, 1.0] range
    score = max(0.0, 1.0 - (distance / max_distance_km))

    return score


def filter_by_location_radius(
    user_lat: float,
    user_lng: float,
    candidates: pd.DataFrame,
    radius_km: float = 50
) -> pd.DataFrame:
    """
    Filter candidates within radius of user location.

    This is a hard filter applied before KNN matching to reduce the search space
    and ensure all matches are within acceptable proximity.

    Args:
        user_lat: User's latitude
        user_lng: User's longitude
        candidates: DataFrame with 'latitude' and 'longitude' columns
        radius_km: Maximum distance in kilometers (default: 50)

    Returns:
        Filtered DataFrame with only candidates within radius

    Raises:
        KeyError: If 'latitude' or 'longitude' columns missing from DataFrame

    Example:
        >>> candidates = pd.DataFrame({
        ...     'id': [1, 2, 3],
        ...     'latitude': [40.7, 40.8, 45.0],
        ...     'longitude': [-74.0, -74.1, -80.0]
        ... })
        >>> filtered = filter_by_location_radius(40.7, -74.0, candidates, radius_km=50)
        >>> len(filtered)
        2  # Only first two candidates within 50km
    """
    if candidates.empty:
        return candidates

    # Validate required columns
    if 'latitude' not in candidates.columns or 'longitude' not in candidates.columns:
        raise KeyError("DataFrame must contain 'latitude' and 'longitude' columns")

    def within_radius(row):
        """Helper function to check if candidate is within radius"""
        try:
            distance = haversine_distance(
                user_lat, user_lng,
                row['latitude'], row['longitude']
            )
            return distance <= radius_km
        except (ValueError, TypeError):
            # Invalid coordinates, exclude this candidate
            return False

    # Apply filter
    filtered_candidates = candidates[candidates.apply(within_radius, axis=1)]

    return filtered_candidates


def add_distance_column(
    user_lat: float,
    user_lng: float,
    candidates: pd.DataFrame
) -> pd.DataFrame:
    """
    Add 'distance_km' column to candidates DataFrame.

    Calculates distance from user to each candidate and adds as a new column.
    Useful for sorting matches by proximity or displaying distance to user.

    Args:
        user_lat: User's latitude
        user_lng: User's longitude
        candidates: DataFrame with 'latitude' and 'longitude' columns

    Returns:
        Copy of DataFrame with added 'distance_km' column

    Raises:
        KeyError: If 'latitude' or 'longitude' columns missing

    Example:
        >>> candidates = pd.DataFrame({
        ...     'id': [1, 2],
        ...     'latitude': [40.7, 40.8],
        ...     'longitude': [-74.0, -74.1]
        ... })
        >>> with_distance = add_distance_column(40.7, -74.0, candidates)
        >>> with_distance['distance_km'].tolist()
        [0.0, 11.12]
    """
    if candidates.empty:
        candidates = candidates.copy()
        candidates['distance_km'] = []
        return candidates

    # Validate required columns
    if 'latitude' not in candidates.columns or 'longitude' not in candidates.columns:
        raise KeyError("DataFrame must contain 'latitude' and 'longitude' columns")

    # Create copy to avoid modifying original
    candidates = candidates.copy()

    # Calculate distance for each candidate
    candidates['distance_km'] = candidates.apply(
        lambda row: haversine_distance(
            user_lat, user_lng,
            row['latitude'], row['longitude']
        ),
        axis=1
    )

    return candidates


def normalize_coordinates(lat: float, lng: float) -> Tuple[float, float]:
    """
    Normalize latitude and longitude to [0, 1] range for feature encoding.

    Normalization formula:
    - Latitude: (lat + 90) / 180  (range: -90 to 90 → 0 to 1)
    - Longitude: (lng + 180) / 360  (range: -180 to 180 → 0 to 1)

    Args:
        lat: Latitude in degrees (-90 to 90)
        lng: Longitude in degrees (-180 to 180)

    Returns:
        Tuple of (normalized_lat, normalized_lng) in range [0, 1]

    Example:
        >>> normalize_coordinates(0, 0)
        (0.5, 0.5)  # Equator at Prime Meridian
        >>> normalize_coordinates(90, 180)
        (1.0, 1.0)  # North Pole at International Date Line
    """
    normalized_lat = (lat + 90) / 180
    normalized_lng = (lng + 180) / 360

    return normalized_lat, normalized_lng


def denormalize_coordinates(norm_lat: float, norm_lng: float) -> Tuple[float, float]:
    """
    Convert normalized coordinates back to degrees.

    Inverse of normalize_coordinates().

    Args:
        norm_lat: Normalized latitude in range [0, 1]
        norm_lng: Normalized longitude in range [0, 1]

    Returns:
        Tuple of (latitude, longitude) in degrees

    Example:
        >>> denormalize_coordinates(0.5, 0.5)
        (0.0, 0.0)  # Equator at Prime Meridian
    """
    lat = (norm_lat * 180) - 90
    lng = (norm_lng * 360) - 180

    return lat, lng

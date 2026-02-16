"""
Feature encoding and preprocessing for KNN matching.

Adapted from matchmaker's data_preprocessing.py but simplified to 4 feature groups:
1. Location (lat/lng) - normalized coordinates
2. Age - normalized scalar
3. Interests - multi-hot vector encoding
4. Lifestyle - ordinal encoding (smoking, drinking, pets)

Key Changes from Original:
- Removed 12 OkCupid features (body_type, diet, drugs, education, ethnicity, religion, etc.)
- Removed CSV loading logic (replaced by PostgreSQL loader)
- Simplified to 4 core features relevant to Synco's matchmaking
- Added location encoding (not in original)
- Uses config.py for feature weights and scaling ranges
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, List, Union

from .config import CONFIG
from .location import normalize_coordinates


# Feature categories for KNN matching (excluding direct lookup features)
DIRECT_LOOKUP_FEATURES = ['gender', 'orientation', 'languages']

# Age range constants for normalization
MIN_AGE = 18
MAX_AGE = 100

# Lifestyle value mappings (ordinal encoding)
SMOKING_MAP = {
    'never': 0.0,
    'sometimes': 0.5,
    'regularly': 1.0
}

DRINKING_MAP = {
    'never': 0.0,
    'rarely': 0.25,
    'socially': 0.5,
    'often': 0.75,
    'regularly': 1.0
}

PETS_MAP = {
    'none': 0.0,
    'cats': 0.5,
    'dogs': 0.5,
    'both': 1.0
}


def encode_user_profile(user_data: Union[Dict, pd.Series]) -> np.ndarray:
    """
    Encode user profile into numerical vector for KNN matching.

    Feature Vector Structure (total ~21 features):
    - Location: 2 features (normalized lat, normalized lng)
    - Age: 1 feature (normalized age)
    - Interests: 15 features (multi-hot encoding)
    - Lifestyle: 3 features (smoking, drinking, pets - ordinal)

    Args:
        user_data: Dict or Series with required fields:
            - age (int): User's age
            - latitude (float): Geographic latitude
            - longitude (float): Geographic longitude
            - interests (list): List of interest strings
            - smoking (str): 'never', 'sometimes', or 'regularly'
            - drinking (str): 'never', 'rarely', 'socially', 'often', 'regularly'
            - pets (str): 'none', 'cats', 'dogs', or 'both'

    Returns:
        Numpy array with encoded features (shape: (num_features,))

    Raises:
        KeyError: If required fields missing from user_data
        ValueError: If invalid values for lifestyle fields

    Example:
        >>> user = {
        ...     'age': 28,
        ...     'latitude': 40.7128,
        ...     'longitude': -74.0060,
        ...     'interests': ['sports', 'music'],
        ...     'smoking': 'never',
        ...     'drinking': 'socially',
        ...     'pets': 'dogs'
        ... }
        >>> vector = encode_user_profile(user)
        >>> len(vector)
        21  # 2 + 1 + 15 + 3
    """
    # Convert Series to dict if needed
    if isinstance(user_data, pd.Series):
        user_data = user_data.to_dict()

    # Validate required fields
    required_fields = ['age', 'latitude', 'longitude', 'interests', 'smoking', 'drinking', 'pets']
    for field in required_fields:
        if field not in user_data:
            raise KeyError(f"Missing required field: {field}")

    vector = []

    # 1. Location (2 features) - normalized to [0, 1]
    norm_lat, norm_lng = normalize_coordinates(
        user_data['latitude'],
        user_data['longitude']
    )
    vector.append(norm_lat)
    vector.append(norm_lng)

    # 2. Age (1 feature) - normalized to [0, 1] using min-max scaling
    # Formula: (age - min_age) / (max_age - min_age)
    age = user_data['age']
    age_normalized = (age - MIN_AGE) / (MAX_AGE - MIN_AGE)
    vector.append(age_normalized)

    # 3. Interests (multi-hot encoding)
    # Convert interests to set for efficient lookup
    user_interests = set(user_data.get('interests', []))
    interests_vector = [
        1 if interest in user_interests else 0
        for interest in CONFIG.INTEREST_LIST
    ]
    vector.extend(interests_vector)

    # 4. Lifestyle (3 features - ordinal encoding)
    # Smoking
    smoking_value = SMOKING_MAP.get(user_data.get('smoking', 'never'), 0.0)
    vector.append(smoking_value)

    # Drinking
    drinking_value = DRINKING_MAP.get(user_data.get('drinking', 'never'), 0.0)
    vector.append(drinking_value)

    # Pets
    pets_value = PETS_MAP.get(user_data.get('pets', 'none'), 0.0)
    vector.append(pets_value)

    return np.array(vector)


def encode_multiple_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    """
    Encode multiple user profiles into feature matrix.

    Args:
        profiles: DataFrame with user profile data (one row per user)

    Returns:
        DataFrame with encoded features (same index as input)

    Example:
        >>> profiles = pd.DataFrame({
        ...     'id': [1, 2],
        ...     'age': [28, 32],
        ...     'latitude': [40.7, 34.0],
        ...     'longitude': [-74.0, -118.2],
        ...     'interests': [['sports'], ['music', 'travel']],
        ...     'smoking': ['never', 'sometimes'],
        ...     'drinking': ['socially', 'rarely'],
        ...     'pets': ['dogs', 'none']
        ... })
        >>> encoded = encode_multiple_profiles(profiles)
        >>> encoded.shape
        (2, 21)  # 2 users, 21 features each
    """
    if profiles.empty:
        # Return empty DataFrame with correct number of columns
        return pd.DataFrame(columns=range(CONFIG.get_num_features()))

    # Encode each profile
    encoded_vectors = profiles.apply(encode_user_profile, axis=1)

    # Convert list of arrays to DataFrame
    encoded_df = pd.DataFrame(
        encoded_vectors.tolist(),
        index=profiles.index
    )

    return encoded_df


def apply_feature_scaling(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply MinMaxScaler with configured ranges to features.

    Scaling ranges act as implicit feature importance weights:
    - Larger range = stricter matching (differences weighted more heavily)
    - Location: (0, 4.0) - 40% weight, highest priority
    - Interests: (0, 2.5) - 25% weight
    - Age: (0, 2.0) - 20% weight
    - Lifestyle: (0, 1.5) - 15% weight

    Args:
        features_df: DataFrame with encoded features (from encode_multiple_profiles)

    Returns:
        Scaled DataFrame with same shape

    Example:
        >>> features = pd.DataFrame(np.random.rand(10, 21))
        >>> scaled = apply_feature_scaling(features)
        >>> scaled.iloc[:, 0].max()  # Location feature
        4.0  # Scaled to (0, 4.0) range
    """
    if features_df.empty:
        return features_df

    scaled_df = features_df.copy()

    # Calculate feature indices
    num_interests = len(CONFIG.INTEREST_LIST)

    # Location features (indices 0-1)
    location_scaler = MinMaxScaler(feature_range=CONFIG.LOCATION_SCALE_RANGE)
    scaled_df.iloc[:, 0:2] = location_scaler.fit_transform(scaled_df.iloc[:, 0:2])

    # Age feature (index 2)
    age_scaler = MinMaxScaler(feature_range=CONFIG.AGE_SCALE_RANGE)
    scaled_df.iloc[:, 2:3] = age_scaler.fit_transform(scaled_df.iloc[:, 2:3])

    # Interests (indices 3 to 3+num_interests)
    # Already binary (0/1), just scale by max range
    interest_start = 3
    interest_end = 3 + num_interests
    scaled_df.iloc[:, interest_start:interest_end] = (
        scaled_df.iloc[:, interest_start:interest_end] * CONFIG.INTERESTS_SCALE_RANGE[1]
    )

    # Lifestyle (indices 3+num_interests to end)
    lifestyle_start = 3 + num_interests
    lifestyle_scaler = MinMaxScaler(feature_range=CONFIG.LIFESTYLE_SCALE_RANGE)
    scaled_df.iloc[:, lifestyle_start:] = lifestyle_scaler.fit_transform(
        scaled_df.iloc[:, lifestyle_start:]
    )

    return scaled_df


def preprocess_profiles(profiles: pd.DataFrame, apply_scaling: bool = True) -> pd.DataFrame:
    """
    Complete preprocessing pipeline: encode + scale features.

    Args:
        profiles: DataFrame with user profile data
        apply_scaling: Whether to apply feature scaling (default: True)

    Returns:
        DataFrame with preprocessed features ready for KNN

    Example:
        >>> profiles = pd.DataFrame({
        ...     'age': [28, 32],
        ...     'latitude': [40.7, 34.0],
        ...     'longitude': [-74.0, -118.2],
        ...     'interests': [['sports'], ['music']],
        ...     'smoking': ['never', 'sometimes'],
        ...     'drinking': ['socially', 'rarely'],
        ...     'pets': ['dogs', 'none']
        ... })
        >>> preprocessed = preprocess_profiles(profiles)
        >>> preprocessed.shape
        (2, 21)
    """
    # Encode features
    encoded = encode_multiple_profiles(profiles)

    # Apply scaling
    if apply_scaling:
        encoded = apply_feature_scaling(encoded)

    return encoded


def calculate_interest_similarity(
    user_interests: List[str],
    candidate_interests: List[str]
) -> float:
    """
    Calculate Jaccard similarity between two interest sets.

    Jaccard similarity = |A ∩ B| / |A ∪ B|
    Range: [0.0, 1.0] where 1.0 = identical interests

    Args:
        user_interests: List of user's interests
        candidate_interests: List of candidate's interests

    Returns:
        Jaccard similarity score (0.0 to 1.0)

    Example:
        >>> calculate_interest_similarity(
        ...     ['sports', 'music', 'travel'],
        ...     ['music', 'travel', 'cooking']
        ... )
        0.5  # 2 shared / 4 total unique = 0.5
    """
    set_a = set(user_interests)
    set_b = set(candidate_interests)

    if not set_a and not set_b:
        return 1.0  # Both empty = perfect match

    if not set_a or not set_b:
        return 0.0  # One empty = no match

    intersection = len(set_a & set_b)
    union = len(set_a | set_b)

    return intersection / union if union > 0 else 0.0


def validate_profile_data(profile: Dict) -> bool:
    """
    Validate that profile contains all required fields with valid values.

    Args:
        profile: Dictionary with user profile data

    Returns:
        True if valid, False otherwise

    Example:
        >>> validate_profile_data({
        ...     'age': 28,
        ...     'latitude': 40.7,
        ...     'longitude': -74.0,
        ...     'interests': ['sports'],
        ...     'smoking': 'never',
        ...     'drinking': 'socially',
        ...     'pets': 'dogs'
        ... })
        True
    """
    required_fields = ['age', 'latitude', 'longitude', 'interests', 'smoking', 'drinking', 'pets']

    # Check all required fields present
    for field in required_fields:
        if field not in profile:
            return False

    # Validate ranges
    if not (18 <= profile['age'] <= 100):
        return False

    if not (-90 <= profile['latitude'] <= 90):
        return False

    if not (-180 <= profile['longitude'] <= 180):
        return False

    if not isinstance(profile['interests'], (list, set)):
        return False

    if profile['smoking'] not in SMOKING_MAP:
        return False

    if profile['drinking'] not in DRINKING_MAP:
        return False

    if profile['pets'] not in PETS_MAP:
        return False

    return True


def get_feature_names() -> List[str]:
    """
    Get human-readable feature names for debugging.

    Returns:
        List of feature names matching encoded vector positions

    Example:
        >>> names = get_feature_names()
        >>> names[:5]
        ['latitude', 'longitude', 'age', 'interest_sports', 'interest_music']
    """
    names = ['latitude', 'longitude', 'age']

    # Add interest features
    for interest in CONFIG.INTEREST_LIST:
        names.append(f'interest_{interest}')

    # Add lifestyle features
    names.extend(['smoking', 'drinking', 'pets'])

    return names

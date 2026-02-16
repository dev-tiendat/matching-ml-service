"""
Feature weight configuration for KNN matching.
Weights MUST sum to 1.0 to maintain balanced scoring.

This module defines the configurable parameters for the matchmaking algorithm,
including feature weights, thresholds, and scaling ranges.
"""
from dataclasses import dataclass
from typing import Dict
import os


@dataclass
class MatchingConfig:
    """Configurable matching weights and thresholds for KNN algorithm"""

    # Feature weights (must sum to 1.0)
    # Higher weight = more influence on match similarity
    LOCATION_WEIGHT: float = 0.4    # Highest priority - proximity matters
    INTERESTS_WEIGHT: float = 0.25  # Shared hobbies/activities
    AGE_WEIGHT: float = 0.2         # Age compatibility
    LIFESTYLE_WEIGHT: float = 0.15  # Habits (smoking, drinking, pets)

    # Direct filter constraints (hard requirements)
    MAX_DISTANCE_KM: int = int(os.getenv('MAX_DISTANCE_KM', '50'))  # Default location radius
    MAX_AGE_DIFFERENCE: int = int(os.getenv('MAX_AGE_DIFFERENCE', '20'))  # Max age gap
    MIN_INTEREST_OVERLAP: int = 1    # Min shared interests required

    # KNN algorithm parameters
    KNN_NEIGHBORS: int = 5           # Retrieve 5x candidates for post-filtering
    MIN_MATCH_SCORE: float = 0.5     # Minimum acceptable match score (0.0-1.0)

    # Feature scaling ranges for MinMaxScaler
    # Larger range = stricter matching (differences weighted more heavily)
    # These ranges act as implicit feature importance weights in Euclidean distance
    LOCATION_SCALE_RANGE: tuple = (0, 4.0)   # 40% weight - strict proximity
    AGE_SCALE_RANGE: tuple = (0, 2.0)        # 20% weight - moderate flexibility
    INTERESTS_SCALE_RANGE: tuple = (0, 2.5)  # 25% weight - shared interests important
    LIFESTYLE_SCALE_RANGE: tuple = (0, 1.5)  # 15% weight - lifestyle compatibility

    # Interest taxonomy (extendable list)
    INTEREST_LIST: list = None  # Will be set in __post_init__

    def __post_init__(self):
        """Initialize interest list after dataclass creation"""
        if self.INTEREST_LIST is None:
            self.INTEREST_LIST = [
                'sports', 'music', 'movies', 'travel', 'food',
                'reading', 'gaming', 'art', 'photography', 'fitness',
                'cooking', 'hiking', 'dancing', 'tech', 'fashion'
            ]

    def get_feature_weights(self) -> Dict[str, float]:
        """
        Return feature weights as dictionary.

        Returns:
            Dict mapping feature names to their weights
        """
        return {
            'location': self.LOCATION_WEIGHT,
            'interests': self.INTERESTS_WEIGHT,
            'age': self.AGE_WEIGHT,
            'lifestyle': self.LIFESTYLE_WEIGHT
        }

    def validate_weights(self) -> bool:
        """
        Ensure weights sum to 1.0 (within floating point tolerance).

        Raises:
            AssertionError: If weights don't sum to 1.0

        Returns:
            True if validation passes
        """
        total = sum(self.get_feature_weights().values())
        assert abs(total - 1.0) < 0.001, f"Weights must sum to 1.0, got {total}"
        return True

    def get_num_features(self) -> int:
        """
        Calculate total number of features in encoded vector.

        Returns:
            Total feature count: 2 (location) + 1 (age) + len(interests) + 3 (lifestyle)
        """
        return 2 + 1 + len(self.INTEREST_LIST) + 3


# Global singleton config instance
CONFIG = MatchingConfig()

# Validate on module load
CONFIG.validate_weights()

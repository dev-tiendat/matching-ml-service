"""
Direct lookup filters for mandatory compatibility constraints.

These are hard filters applied before KNN matching to eliminate incompatible candidates.
Unlike similarity-based KNN features, these use exact boolean logic.

Filter Categories:
1. Gender + Sexual Orientation: Ensures mutual attraction compatibility
2. Language: Requires at least 1 shared language for communication
"""
import pandas as pd
from typing import Set, List


def apply_direct_lookups(user: pd.Series, candidates: pd.DataFrame) -> pd.DataFrame:
    """
    Apply hard requirement filters before KNN matching.

    Filters are applied in sequence to progressively reduce candidate pool:
    1. Gender + sexual orientation compatibility
    2. Language overlap (at least 1 common language)

    Args:
        user: Series with user profile data (must include: gender, orientation, languages)
        candidates: DataFrame with candidate profiles

    Returns:
        Filtered DataFrame with compatible candidates only

    Raises:
        KeyError: If required columns missing from user or candidates

    Example:
        >>> user = pd.Series({
        ...     'gender': 'male',
        ...     'orientation': 'straight',
        ...     'languages': ['english', 'spanish']
        ... })
        >>> candidates = pd.DataFrame({
        ...     'id': [1, 2, 3],
        ...     'gender': ['female', 'female', 'male'],
        ...     'orientation': ['straight', 'gay', 'straight'],
        ...     'languages': [['english'], ['english'], ['french']]
        ... })
        >>> filtered = apply_direct_lookups(user, candidates)
        >>> filtered['id'].tolist()
        [1]  # Only straight female with English matches
    """
    if candidates.empty:
        return candidates

    # Validate required columns
    required_user_fields = ['gender', 'orientation', 'languages']
    required_candidate_fields = ['gender', 'orientation', 'languages']

    for field in required_user_fields:
        if field not in user.index:
            raise KeyError(f"User profile missing required field: {field}")

    for field in required_candidate_fields:
        if field not in candidates.columns:
            raise KeyError(f"Candidates DataFrame missing required column: {field}")

    filtered = candidates.copy()

    # Apply gender + orientation filter
    filtered = filter_by_gender_orientation(user, filtered)

    # Apply language filter
    filtered = filter_by_language(user, filtered)

    return filtered


def filter_by_gender_orientation(user: pd.Series, candidates: pd.DataFrame) -> pd.DataFrame:
    """
    Filter candidates by gender and sexual orientation compatibility.

    Compatibility Rules:
    - Straight users: Match opposite gender (straight or bisexual)
    - Gay users: Match same gender (gay or bisexual)
    - Bisexual users: Match both genders with appropriate orientations

    Args:
        user: Series with 'gender' and 'orientation' fields
        candidates: DataFrame with 'gender' and 'orientation' columns

    Returns:
        Filtered DataFrame with compatible candidates

    Example:
        Straight male seeks: straight/bisexual females
        Gay female seeks: gay/bisexual females
        Bisexual male seeks: gay/bisexual males OR straight/bisexual females
    """
    if candidates.empty:
        return candidates

    user_gender = user['gender']
    user_orientation = user['orientation']

    # Straight users: opposite gender with straight/bisexual orientation
    if user_orientation == 'straight':
        opposite_gender = 'female' if user_gender == 'male' else 'male'
        filtered = candidates[
            (candidates['gender'] == opposite_gender) &
            (candidates['orientation'].isin(['straight', 'bisexual']))
        ]

    # Gay users: same gender with gay/bisexual orientation
    elif user_orientation == 'gay':
        filtered = candidates[
            (candidates['gender'] == user_gender) &
            (candidates['orientation'].isin(['gay', 'bisexual']))
        ]

    # Bisexual users: complex logic for both genders
    elif user_orientation == 'bisexual':
        # Same gender: gay or bisexual
        same_gender_matches = candidates[
            (candidates['gender'] == user_gender) &
            (candidates['orientation'].isin(['gay', 'bisexual']))
        ]

        # Opposite gender: straight or bisexual
        opposite_gender = 'female' if user_gender == 'male' else 'male'
        opposite_gender_matches = candidates[
            (candidates['gender'] == opposite_gender) &
            (candidates['orientation'].isin(['straight', 'bisexual']))
        ]

        # Combine both result sets
        filtered = pd.concat([same_gender_matches, opposite_gender_matches])

    else:
        # Unknown orientation, exclude all candidates
        filtered = candidates.iloc[0:0]  # Empty DataFrame with same structure

    return filtered


def filter_by_language(user: pd.Series, candidates: pd.DataFrame) -> pd.DataFrame:
    """
    Filter candidates by language overlap (at least 1 shared language).

    Communication is essential for matchmaking. This filter ensures
    user and candidate share at least one common language.

    Args:
        user: Series with 'languages' field (list of language strings)
        candidates: DataFrame with 'languages' column (list of language strings per row)

    Returns:
        Filtered DataFrame with candidates sharing at least 1 language

    Example:
        >>> user = pd.Series({'languages': ['english', 'spanish']})
        >>> candidates = pd.DataFrame({
        ...     'id': [1, 2, 3],
        ...     'languages': [['english'], ['french'], ['spanish', 'french']]
        ... })
        >>> filtered = filter_by_language(user, candidates)
        >>> filtered['id'].tolist()
        [1, 3]  # Candidates with English or Spanish
    """
    if candidates.empty:
        return candidates

    # Get user's languages as a set for efficient lookup
    user_languages: Set[str] = set(user.get('languages', []))

    # If user has no languages, no filtering (edge case)
    if not user_languages:
        return candidates

    def has_language_overlap(row) -> bool:
        """Check if candidate shares at least 1 language with user"""
        candidate_languages = row.get('languages', [])

        # Handle various data types (list, set, string)
        if isinstance(candidate_languages, str):
            candidate_languages = [candidate_languages]
        elif candidate_languages is None:
            candidate_languages = []

        candidate_lang_set = set(candidate_languages)

        # Return True if intersection is non-empty
        return bool(user_languages & candidate_lang_set)

    # Apply filter
    filtered = candidates[candidates.apply(has_language_overlap, axis=1)]

    return filtered


def filter_by_age_range(
    user_age: int,
    candidates: pd.DataFrame,
    max_age_difference: int = 20
) -> pd.DataFrame:
    """
    Filter candidates by age range (optional hard filter).

    While age is also a KNN feature, some applications may want to enforce
    a hard age limit (e.g., no matches >20 years apart).

    Args:
        user_age: User's age in years
        candidates: DataFrame with 'age' column
        max_age_difference: Maximum acceptable age gap (default: 20)

    Returns:
        Filtered DataFrame with candidates within age range

    Example:
        >>> user_age = 30
        >>> candidates = pd.DataFrame({'id': [1, 2, 3], 'age': [28, 45, 55]})
        >>> filtered = filter_by_age_range(user_age, candidates, max_age_difference=20)
        >>> filtered['id'].tolist()
        [1, 2]  # 55-year-old excluded (25 years apart)
    """
    if candidates.empty:
        return candidates

    if 'age' not in candidates.columns:
        raise KeyError("Candidates DataFrame missing 'age' column")

    # Calculate age difference and filter
    filtered = candidates[
        abs(candidates['age'] - user_age) <= max_age_difference
    ]

    return filtered


def count_shared_interests(
    user_interests: List[str],
    candidate_interests: List[str]
) -> int:
    """
    Count number of shared interests between user and candidate.

    Utility function for interest-based filtering or scoring.

    Args:
        user_interests: List of user's interests
        candidate_interests: List of candidate's interests

    Returns:
        Count of shared interests (integer)

    Example:
        >>> count_shared_interests(
        ...     ['sports', 'music', 'travel'],
        ...     ['music', 'travel', 'cooking']
        ... )
        2  # 'music' and 'travel' shared
    """
    user_set = set(user_interests)
    candidate_set = set(candidate_interests)

    return len(user_set & candidate_set)


def filter_by_minimum_interests(
    user: pd.Series,
    candidates: pd.DataFrame,
    min_shared_interests: int = 1
) -> pd.DataFrame:
    """
    Filter candidates by minimum number of shared interests.

    Optional filter to ensure baseline compatibility in hobbies/activities.

    Args:
        user: Series with 'interests' field (list of interest strings)
        candidates: DataFrame with 'interests' column
        min_shared_interests: Minimum shared interests required (default: 1)

    Returns:
        Filtered DataFrame with candidates meeting interest threshold

    Example:
        >>> user = pd.Series({'interests': ['sports', 'music', 'travel']})
        >>> candidates = pd.DataFrame({
        ...     'id': [1, 2, 3],
        ...     'interests': [['sports', 'gaming'], ['cooking'], ['music', 'travel']]
        ... })
        >>> filtered = filter_by_minimum_interests(user, candidates, min_shared_interests=2)
        >>> filtered['id'].tolist()
        [3]  # Only candidate 3 has 2+ shared interests
    """
    if candidates.empty:
        return candidates

    user_interests = user.get('interests', [])

    def meets_interest_threshold(row) -> bool:
        """Check if candidate meets minimum shared interest requirement"""
        candidate_interests = row.get('interests', [])
        shared_count = count_shared_interests(user_interests, candidate_interests)
        return shared_count >= min_shared_interests

    filtered = candidates[candidates.apply(meets_interest_threshold, axis=1)]

    return filtered

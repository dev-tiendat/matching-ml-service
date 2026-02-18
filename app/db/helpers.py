"""
Database helper functions for PostgreSQL compatibility.

Provides utility functions for date calculations and UUID validation
to support the migrated PostgreSQL schema.
"""
from datetime import date, datetime
from typing import Union
import re
import logging

logger = logging.getLogger(__name__)


def calculate_age(date_of_birth: Union[date, str, datetime]) -> int:
    """
    Calculate age from date of birth.

    Args:
        date_of_birth: Date object, ISO date string (YYYY-MM-DD), or datetime

    Returns:
        Age in years (rounded down)

    Raises:
        ValueError: If date_of_birth cannot be parsed or is in the future

    Examples:
        >>> calculate_age("1995-06-15")
        30  # As of 2025 (age depends on current date)
        >>> calculate_age(date(2000, 1, 1))
        25  # As of 2025
    """
    if isinstance(date_of_birth, str):
        try:
            date_of_birth = date.fromisoformat(date_of_birth)
        except ValueError as e:
            raise ValueError(f"Invalid date format: {date_of_birth}. Expected YYYY-MM-DD.") from e
    elif isinstance(date_of_birth, datetime):
        date_of_birth = date_of_birth.date()

    if not isinstance(date_of_birth, date):
        raise ValueError(f"Invalid date type: {type(date_of_birth)}")

    today = date.today()

    # Validate date is not in the future
    if date_of_birth > today:
        raise ValueError(f"Date of birth cannot be in the future: {date_of_birth}")

    age = today.year - date_of_birth.year

    # Adjust if birthday hasn't occurred yet this year
    if (today.month, today.day) < (date_of_birth.month, date_of_birth.day):
        age -= 1

    return max(0, age)  # Ensure non-negative age


def validate_uuid(uuid_string: str) -> bool:
    """
    Validate UUID string format.

    Args:
        uuid_string: String to validate as UUID

    Returns:
        True if valid UUID format, False otherwise

    Examples:
        >>> validate_uuid("550e8400-e29b-41d4-a716-446655440000")
        True
        >>> validate_uuid("not-a-uuid")
        False
    """
    if not isinstance(uuid_string, str):
        return False

    # UUID v4 regex pattern (8-4-4-4-12 hex digits)
    uuid_pattern = re.compile(
        r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
        re.IGNORECASE
    )
    return bool(uuid_pattern.match(uuid_string))


def normalize_profile_data(raw_profile: dict) -> dict:
    """
    Normalize profile data from PostgreSQL query.

    Ensures date_of_birth is converted to age if needed,
    and handles empty arrays from junction table joins.

    Args:
        raw_profile: Raw profile dict from database query

    Returns:
        Normalized profile dict ready for encoding
    """
    profile = raw_profile.copy()

    # Convert date_of_birth to age if present
    if 'date_of_birth' in profile and profile['date_of_birth']:
        profile['age'] = calculate_age(profile['date_of_birth'])
    elif 'age' not in profile:
        # Default age if neither available
        logger.warning("Profile missing both date_of_birth and age, using default")
        profile['age'] = 25  # Reasonable default

    # Ensure interests and languages are lists (handle NULL from COALESCE)
    if 'interests' not in profile or profile['interests'] is None:
        profile['interests'] = []
    elif isinstance(profile['interests'], str):
        # Handle case where single value returned
        profile['interests'] = [profile['interests']]

    if 'languages' not in profile or profile['languages'] is None:
        profile['languages'] = []
    elif isinstance(profile['languages'], str):
        profile['languages'] = [profile['languages']]

    return profile

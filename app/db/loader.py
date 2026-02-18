"""
PostgreSQL user profile loader using asyncpg connection pool.

Updated for PostgreSQL-migrated schema with UUID user IDs,
junction tables for interests/languages, and profile_tags system.
"""
import pandas as pd
from typing import List, Optional
import logging

from app.db.connection import DatabasePool
from app.db.helpers import normalize_profile_data, validate_uuid

logger = logging.getLogger(__name__)


async def load_user_profile(user_id: str) -> Optional[pd.Series]:
    """
    Load single user profile from database.

    Args:
        user_id: User's UUID (string format)

    Returns:
        Pandas Series with user profile data, or None if not found

    Raises:
        RuntimeError: If database pool not initialized

    Example:
        >>> profile = await load_user_profile("550e8400-e29b-41d4-a716-446655440000")
        >>> profile['age']
        28
    """
    # Validate UUID format before query
    if not validate_uuid(user_id):
        raise ValueError(f"Invalid UUID format: {user_id}")

    query = """
        SELECT
            u.id,
            u.user_id,
            u.date_of_birth,
            u.gender,
            u.latitude,
            u.longitude,
            u.bio,
            COALESCE(
                ARRAY_AGG(DISTINCT pt.value) FILTER (WHERE ui.tag_id IS NOT NULL),
                ARRAY[]::TEXT[]
            ) AS interests,
            COALESCE(
                ARRAY_AGG(DISTINCT pt2.value) FILTER (WHERE ul.tag_id IS NOT NULL),
                ARRAY[]::TEXT[]
            ) AS languages,
            smoking.value AS smoking,
            drinking.value AS drinking,
            pets.value AS pets,
            orientation.value AS orientation,
            u.created_at,
            u.updated_at
        FROM users u
        LEFT JOIN user_interests ui ON ui.user_id = u.user_id
        LEFT JOIN profile_tags pt ON pt.id = ui.tag_id AND pt.type = 'interest'
        LEFT JOIN user_languages ul ON ul.user_id = u.user_id
        LEFT JOIN profile_tags pt2 ON pt2.id = ul.tag_id AND pt2.type = 'language'
        LEFT JOIN profile_tags smoking ON smoking.id = u.smoking_id
        LEFT JOIN profile_tags drinking ON drinking.id = u.drinking_id
        LEFT JOIN profile_tags pets ON pets.id = u.pets_id
        LEFT JOIN profile_tags orientation ON orientation.id = u.orientation_id
        WHERE u.user_id = $1
        GROUP BY u.id, u.user_id, u.date_of_birth, u.gender,
                 u.latitude, u.longitude, u.bio,
                 smoking.value, drinking.value, pets.value,
                 orientation.value, u.created_at, u.updated_at
        LIMIT 1
    """

    row = await DatabasePool.fetchrow(query, user_id)

    if row is None:
        logger.warning(f"User not found: {user_id}")
        return None

    # Convert Row to dict, normalize, then to pandas Series
    profile_dict = dict(row)
    normalized = normalize_profile_data(profile_dict)
    profile = pd.Series(normalized)

    return profile


async def load_user_profiles(user_ids: List[str]) -> pd.DataFrame:
    """
    Load multiple user profiles from database.

    Args:
        user_ids: List of user UUIDs (strings) to load

    Returns:
        DataFrame with user profiles (one row per user, indexed by user_id)

    Raises:
        RuntimeError: If database pool not initialized
        ValueError: If no users found

    Example:
        >>> profiles = await load_user_profiles([
        ...     "550e8400-e29b-41d4-a716-446655440000",
        ...     "660e8400-e29b-41d4-a716-446655440001"
        ... ])
        >>> len(profiles)
        2
        >>> profiles['age'].mean()
        29.3
    """
    # Validate UUID formats before query
    if not user_ids:
        raise ValueError("user_ids list cannot be empty")

    for uid in user_ids:
        if not validate_uuid(uid):
            raise ValueError(f"Invalid UUID format: {uid}")

    query = """
        SELECT
            u.id,
            u.user_id,
            u.date_of_birth,
            u.gender,
            u.latitude,
            u.longitude,
            u.bio,
            COALESCE(
                ARRAY_AGG(DISTINCT pt.value) FILTER (WHERE ui.tag_id IS NOT NULL),
                ARRAY[]::TEXT[]
            ) AS interests,
            COALESCE(
                ARRAY_AGG(DISTINCT pt2.value) FILTER (WHERE ul.tag_id IS NOT NULL),
                ARRAY[]::TEXT[]
            ) AS languages,
            smoking.value AS smoking,
            drinking.value AS drinking,
            pets.value AS pets,
            orientation.value AS orientation,
            u.created_at,
            u.updated_at
        FROM users u
        LEFT JOIN user_interests ui ON ui.user_id = u.user_id
        LEFT JOIN profile_tags pt ON pt.id = ui.tag_id AND pt.type = 'interest'
        LEFT JOIN user_languages ul ON ul.user_id = u.user_id
        LEFT JOIN profile_tags pt2 ON pt2.id = ul.tag_id AND pt2.type = 'language'
        LEFT JOIN profile_tags smoking ON smoking.id = u.smoking_id
        LEFT JOIN profile_tags drinking ON drinking.id = u.drinking_id
        LEFT JOIN profile_tags pets ON pets.id = u.pets_id
        LEFT JOIN profile_tags orientation ON orientation.id = u.orientation_id
        WHERE u.user_id = ANY($1::UUID[])
        GROUP BY u.id, u.user_id, u.date_of_birth, u.gender,
                 u.latitude, u.longitude, u.bio,
                 smoking.value, drinking.value, pets.value,
                 orientation.value, u.created_at, u.updated_at
    """

    rows = await DatabasePool.fetch(query, user_ids)

    if not rows:
        raise ValueError(f"No users found for IDs: {user_ids}")

    # Convert to DataFrame
    df = pd.DataFrame([dict(row) for row in rows])

    # Normalize each profile (convert date_of_birth to age, etc.)
    for idx in df.index:
        df.loc[idx] = normalize_profile_data(df.loc[idx].to_dict())

    # Set index to user_id for efficient lookups
    df.set_index('user_id', inplace=True)

    logger.info(f"Loaded {len(df)} user profiles")

    return df

"""
PostgreSQL user profile loader using asyncpg connection pool.

Replaces CSV loading from original matchmaker implementation.
Provides async functions to load user profiles from Synco's database.
"""
import pandas as pd
from typing import List, Optional
import logging

from app.db.connection import DatabasePool

logger = logging.getLogger(__name__)


async def load_user_profile(user_id: int) -> Optional[pd.Series]:
    """
    Load single user profile from database.

    Args:
        user_id: User's unique ID

    Returns:
        Pandas Series with user profile data, or None if not found

    Raises:
        RuntimeError: If database pool not initialized

    Example:
        >>> profile = await load_user_profile(123)
        >>> profile['age']
        28
    """
    query = """
        SELECT
            u.id, u.age, u.gender,
            u.latitude, u.longitude, u.bio,
            COALESCE(
                ARRAY(SELECT p.value FROM profile_options p WHERE p.id = ANY(u.interest_ids)),
                '{}'
            ) AS interests,
            COALESCE(
                ARRAY(SELECT p.value FROM profile_options p WHERE p.id = ANY(u.language_ids)),
                '{}'
            ) AS languages,
            sm.value  AS smoking,
            dk.value  AS drinking,
            pt.value  AS pets,
            ori.value AS orientation,
            u.created_at, u.updated_at
        FROM users u
        LEFT JOIN profile_options sm  ON sm.id  = u.smoking_id
        LEFT JOIN profile_options dk  ON dk.id  = u.drinking_id
        LEFT JOIN profile_options pt  ON pt.id  = u.pets_id
        LEFT JOIN profile_options ori ON ori.id = u.orientation_id
        WHERE u.user_id = $1
        LIMIT 1
    """

    row = await DatabasePool.fetchrow(query, user_id)

    if row is None:
        logger.warning(f"User not found: {user_id}")
        return None

    # Convert Row to pandas Series
    profile = pd.Series(dict(row))

    return profile


async def load_user_profiles(user_ids: List[int]) -> pd.DataFrame:
    """
    Load multiple user profiles from database.

    Args:
        user_ids: List of user IDs to load

    Returns:
        DataFrame with user profiles (one row per user)

    Raises:
        RuntimeError: If database pool not initialized
        ValueError: If no users found

    Example:
        >>> profiles = await load_user_profiles([123, 456, 789])
        >>> len(profiles)
        3
        >>> profiles['age'].mean()
        29.3
    """
    query = """
        SELECT
            u.id, u.age, u.gender,
            u.latitude, u.longitude, u.bio,
            COALESCE(
                ARRAY(SELECT p.value FROM profile_options p WHERE p.id = ANY(u.interest_ids)),
                '{}'
            ) AS interests,
            COALESCE(
                ARRAY(SELECT p.value FROM profile_options p WHERE p.id = ANY(u.language_ids)),
                '{}'
            ) AS languages,
            sm.value  AS smoking,
            dk.value  AS drinking,
            pt.value  AS pets,
            ori.value AS orientation,
            u.created_at, u.updated_at
        FROM users u
        LEFT JOIN profile_options sm  ON sm.id  = u.smoking_id
        LEFT JOIN profile_options dk  ON dk.id  = u.drinking_id
        LEFT JOIN profile_options pt  ON pt.id  = u.pets_id
        LEFT JOIN profile_options ori ON ori.id = u.orientation_id
        WHERE u.user_id = ANY($1::int[])
    """

    rows = await DatabasePool.fetch(query, user_ids)

    if not rows:
        raise ValueError(f"No users found for IDs: {user_ids}")

    # Convert to DataFrame
    df = pd.DataFrame([dict(row) for row in rows])

    # Set index to user ID for efficient lookups
    df.set_index('id', inplace=True)

    logger.info(f"Loaded {len(df)} user profiles")

    return df

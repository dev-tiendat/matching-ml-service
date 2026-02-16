"""
PostgreSQL user profile loader using asyncpg.

Replaces CSV loading from original matchmaker implementation.
Provides async functions to load user profiles from Synco's database.
"""
import os
import asyncpg
import pandas as pd
from typing import List, Optional, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database connection string from environment
# Required - no fallback credentials for security
DATABASE_URL = os.getenv('DATABASE_URL')

if not DATABASE_URL:
    raise EnvironmentError(
        "DATABASE_URL environment variable is required. "
        "Example: postgresql://user:pass@localhost:5432/dbname"
    )


async def get_connection() -> asyncpg.Connection:
    """
    Create database connection.

    Returns:
        asyncpg Connection object

    Raises:
        asyncpg.PostgresError: If connection fails
    """
    try:
        conn = await asyncpg.connect(DATABASE_URL)
        return conn
    except asyncpg.PostgresError as e:
        logger.error(f"Database connection failed: {e}")
        raise


async def load_user_profile(user_id: int) -> Optional[pd.Series]:
    """
    Load single user profile from database.

    Args:
        user_id: User's unique ID

    Returns:
        Pandas Series with user profile data, or None if not found

    Raises:
        asyncpg.PostgresError: If database query fails

    Example:
        >>> profile = await load_user_profile(123)
        >>> profile['age']
        28
    """
    conn = await get_connection()

    try:
        query = """
            SELECT
                id, age, gender, orientation,
                latitude, longitude,
                interests, languages,
                smoking, drinking, pets,
                bio, created_at, updated_at
            FROM users
            WHERE id = $1
            LIMIT 1
        """

        row = await conn.fetchrow(query, user_id)

        if row is None:
            logger.warning(f"User not found: {user_id}")
            return None

        # Convert Row to pandas Series
        profile = pd.Series(dict(row))

        return profile

    finally:
        await conn.close()


async def load_user_profiles(user_ids: List[int]) -> pd.DataFrame:
    """
    Load multiple user profiles from database.

    Args:
        user_ids: List of user IDs to load

    Returns:
        DataFrame with user profiles (one row per user)

    Raises:
        asyncpg.PostgresError: If database query fails
        ValueError: If user_ids is empty

    Example:
        >>> profiles = await load_user_profiles([123, 456, 789])
        >>> len(profiles)
        3
        >>> profiles['age'].mean()
        29.3
    """
    if not user_ids:
        raise ValueError("user_ids cannot be empty")

    conn = await get_connection()

    try:
        query = """
            SELECT
                id, age, gender, orientation,
                latitude, longitude,
                interests, languages,
                smoking, drinking, pets,
                bio, created_at, updated_at
            FROM users
            WHERE id = ANY($1)
        """

        rows = await conn.fetch(query, user_ids)

        if not rows:
            logger.warning(f"No users found for IDs: {user_ids}")
            return pd.DataFrame()

        # Convert to DataFrame
        df = pd.DataFrame([dict(row) for row in rows])

        # Set index to user ID for efficient lookups
        df.set_index('id', inplace=True)

        logger.info(f"Loaded {len(df)} user profiles")

        return df

    finally:
        await conn.close()


async def load_candidate_pool(
    gender: Optional[str] = None,
    orientation: Optional[str] = None,
    min_age: Optional[int] = None,
    max_age: Optional[int] = None,
    max_distance_km: Optional[float] = None,
    user_lat: Optional[float] = None,
    user_lng: Optional[float] = None,
    limit: int = 100
) -> pd.DataFrame:
    """
    Load candidate pool with optional pre-filtering.

    Useful for reducing dataset size before KNN matching.
    Applies database-level filters for efficiency.

    Args:
        gender: Filter by gender ('male', 'female', None for all)
        orientation: Filter by orientation ('straight', 'gay', 'bisexual', None for all)
        min_age: Minimum age (inclusive)
        max_age: Maximum age (inclusive)
        max_distance_km: Maximum distance from user location (requires user_lat/user_lng)
        user_lat: User's latitude (for distance filtering)
        user_lng: User's longitude (for distance filtering)
        limit: Maximum candidates to return (default: 100)

    Returns:
        DataFrame with candidate profiles

    Raises:
        ValueError: If invalid enum values provided for gender or orientation

    Example:
        >>> candidates = await load_candidate_pool(
        ...     gender='female',
        ...     min_age=25,
        ...     max_age=35,
        ...     limit=50
        ... )
        >>> len(candidates)
        50
    """
    # Validate enum values to prevent SQL injection
    ALLOWED_GENDERS = {'male', 'female', 'other'}
    ALLOWED_ORIENTATIONS = {'straight', 'gay', 'bisexual'}

    if gender and gender not in ALLOWED_GENDERS:
        raise ValueError(f"Invalid gender: {gender}. Must be one of {ALLOWED_GENDERS}")

    if orientation and orientation not in ALLOWED_ORIENTATIONS:
        raise ValueError(f"Invalid orientation: {orientation}. Must be one of {ALLOWED_ORIENTATIONS}")

    conn = await get_connection()

    try:
        # Build dynamic query based on filters using parameterized queries
        conditions = []
        params = []
        param_idx = 1

        if gender:
            conditions.append(f"gender = ${param_idx}")
            params.append(gender)
            param_idx += 1

        if orientation:
            conditions.append(f"orientation = ${param_idx}")
            params.append(orientation)
            param_idx += 1

        if min_age is not None:
            conditions.append(f"age >= ${param_idx}")
            params.append(min_age)
            param_idx += 1

        if max_age is not None:
            conditions.append(f"age <= ${param_idx}")
            params.append(max_age)
            param_idx += 1

        # Build WHERE clause (safe after validation)
        where_clause = " AND ".join(conditions) if conditions else "TRUE"

        query = f"""
            SELECT
                id, age, gender, orientation,
                latitude, longitude,
                interests, languages,
                smoking, drinking, pets,
                bio, created_at, updated_at
            FROM users
            WHERE {where_clause}
            LIMIT ${param_idx}
        """
        params.append(limit)

        rows = await conn.fetch(query, *params)

        if not rows:
            logger.warning("No candidates found matching filters")
            return pd.DataFrame()

        # Convert to DataFrame
        df = pd.DataFrame([dict(row) for row in rows])
        df.set_index('id', inplace=True)

        # Post-process: distance filtering (if coordinates provided)
        if max_distance_km and user_lat is not None and user_lng is not None:
            from ..matching.location import filter_by_location_radius
            df = filter_by_location_radius(user_lat, user_lng, df, max_distance_km)

        logger.info(f"Loaded {len(df)} candidates from pool")

        return df

    finally:
        await conn.close()


async def load_users_in_queue(queue_id: int) -> pd.DataFrame:
    """
    Load all users currently in a specific matching queue.

    Synco's matchmaking uses queues to batch users together for matching.

    Args:
        queue_id: ID of the matching queue

    Returns:
        DataFrame with user profiles in the queue

    Example:
        >>> queue_users = await load_users_in_queue(42)
        >>> len(queue_users)
        15  # 15 users waiting in queue
    """
    conn = await get_connection()

    try:
        query = """
            SELECT
                u.id, u.age, u.gender, u.orientation,
                u.latitude, u.longitude,
                u.interests, u.languages,
                u.smoking, u.drinking, u.pets,
                u.bio, u.created_at, u.updated_at
            FROM users u
            INNER JOIN queue_entries qe ON u.id = qe.user_id
            WHERE qe.queue_id = $1
            AND qe.status = 'active'
        """

        rows = await conn.fetch(query, queue_id)

        if not rows:
            logger.warning(f"No users found in queue: {queue_id}")
            return pd.DataFrame()

        df = pd.DataFrame([dict(row) for row in rows])
        df.set_index('id', inplace=True)

        logger.info(f"Loaded {len(df)} users from queue {queue_id}")

        return df

    finally:
        await conn.close()


async def check_database_connection() -> bool:
    """
    Health check: verify database is accessible.

    Returns:
        True if connection successful, False otherwise

    Example:
        >>> healthy = await check_database_connection()
        >>> healthy
        True
    """
    try:
        conn = await get_connection()
        await conn.execute("SELECT 1")
        await conn.close()
        logger.info("Database connection healthy")
        return True
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        return False


# REMOVED: sync_load_user_profiles() wrapper
# This function caused event loop conflicts in async environments (FastAPI, etc.)
# All functions are now async-only. Use await load_user_profiles() directly.
# For testing, use pytest-asyncio or asyncio.run() explicitly in test code.

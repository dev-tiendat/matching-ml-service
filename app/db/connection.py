"""
AsyncPG connection pool manager
"""
import asyncpg
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class DatabasePool:
    """Singleton database connection pool"""

    _pool: Optional[asyncpg.Pool] = None

    @classmethod
    async def initialize(cls, dsn: str, min_size: int = 10, max_size: int = 20, timeout: int = 60):
        """
        Initialize connection pool at startup

        Args:
            dsn: PostgreSQL connection string
            min_size: Minimum pool size
            max_size: Maximum pool size
            timeout: Command timeout in seconds
        """
        if cls._pool is not None:
            logger.warning("Database pool already initialized")
            return

        try:
            cls._pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=min_size,
                max_size=max_size,
                command_timeout=timeout,
                server_settings={'jit': 'off'}  # Disable JIT for better cold start
            )
            logger.info(f"Database pool initialized: min={min_size}, max={max_size}")
        except Exception as e:
            logger.error(f"Failed to initialize database pool: {e}")
            raise

    @classmethod
    async def close(cls):
        """Close connection pool at shutdown"""
        if cls._pool:
            await cls._pool.close()
            cls._pool = None
            logger.info("Database pool closed")

    @classmethod
    async def fetch(cls, query: str, *args) -> list:
        """
        Execute SELECT query and return all rows

        Args:
            query: SQL query
            *args: Query parameters

        Returns:
            List of asyncpg.Record objects
        """
        if cls._pool is None:
            raise RuntimeError("Database pool not initialized")

        async with cls._pool.acquire() as conn:
            return await conn.fetch(query, *args)

    @classmethod
    async def fetchrow(cls, query: str, *args):
        """Fetch single row"""
        if cls._pool is None:
            raise RuntimeError("Database pool not initialized")

        async with cls._pool.acquire() as conn:
            return await conn.fetchrow(query, *args)

    @classmethod
    async def execute(cls, query: str, *args):
        """Execute non-SELECT query"""
        if cls._pool is None:
            raise RuntimeError("Database pool not initialized")

        async with cls._pool.acquire() as conn:
            return await conn.execute(query, *args)

    @classmethod
    async def health_check(cls) -> bool:
        """Check if database is accessible"""
        if cls._pool is None:
            return False

        try:
            async with cls._pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False

"""
Pytest configuration and fixtures
"""
import pytest
import sys
import os

# Add app directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Import modules to ensure they exist before patching
from app.db import connection
from app import config


@pytest.fixture
def client():
    """Test client without database (for validation tests only)"""
    from fastapi.testclient import TestClient
    from unittest.mock import AsyncMock, MagicMock, patch

    # Create mock pool
    mock_pool = MagicMock()
    mock_pool.health_check = AsyncMock(return_value=False)
    mock_pool.fetch = AsyncMock(return_value=[])
    mock_pool.fetchrow = AsyncMock(return_value=None)
    mock_init = AsyncMock()
    mock_close = AsyncMock()

    with patch.object(connection.DatabasePool, '_pool', mock_pool):
        with patch.object(connection.DatabasePool, 'initialize', mock_init):
            with patch.object(connection.DatabasePool, 'close', mock_close):
                with patch.object(connection.DatabasePool, 'health_check', mock_pool.health_check):
                    with patch.object(connection.DatabasePool, 'fetch', mock_pool.fetch):
                        with patch.object(connection.DatabasePool, 'fetchrow', mock_pool.fetchrow):
                            with patch('app.config.get_settings') as mock_settings:
                                settings = MagicMock()
                                settings.APP_NAME = "Matchmaking ML Service"
                                settings.VERSION = "1.0.0"
                                settings.DATABASE_URL = "postgresql://test:test@localhost:5432/test"
                                settings.DB_POOL_MIN_SIZE = 10
                                settings.DB_POOL_MAX_SIZE = 20
                                settings.DB_TIMEOUT = 60
                                settings.LOG_LEVEL = "WARNING"
                                settings.LOG_JSON = False
                                mock_settings.return_value = settings

                                # Force reimport
                                for mod in ['app.main', 'app.api.health', 'app.api.match']:
                                    if mod in sys.modules:
                                        del sys.modules[mod]

                                from app.main import app
                                yield TestClient(app)

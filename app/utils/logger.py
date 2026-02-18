"""
Structured logging configuration
"""
import logging
import sys

try:
    from pythonjsonlogger import jsonlogger
    HAS_JSONLOGGER = True
except ImportError:
    HAS_JSONLOGGER = False


def setup_logging(level: str = "INFO", json_format: bool = True):
    """
    Setup structured logging

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        json_format: Use JSON formatter (True) or plain text (False)
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    # Root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)

    # Console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(log_level)

    if json_format and HAS_JSONLOGGER:
        # JSON formatter for production
        formatter = jsonlogger.JsonFormatter(
            fmt="%(asctime)s %(name)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    else:
        # Plain text formatter for development
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # Silence noisy loggers
    logging.getLogger("asyncpg").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

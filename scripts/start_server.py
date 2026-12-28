#!/usr/bin/env python3
"""Start GPU Utilizer server with proper setup."""

import logging
import sys
from pathlib import Path

import pynvml
import redis
import uvicorn

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpu_utilizer.api.server import create_app
from gpu_utilizer.config.settings import (
    get_settings,
)


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("gpu_utilizer.log"),
        ],
    )


def check_requirements():
    """Check if all requirements are met."""
    try:
        pynvml.nvmlInit()
        try:
            print(f"Found {pynvml.nvmlDeviceGetCount()} NVIDIA GPU(s)")
        finally:
            pynvml.nvmlShutdown()
    except (pynvml.NVMLError, OSError) as exc:
        print(f"NVIDIA GPU check failed: {exc}")
        print("GPU functionality may be limited")

    try:
        with redis.from_url(get_settings().redis_url) as connection:
            connection.ping()
        print("Redis connection successful")
    except (redis.RedisError, OSError, ValueError) as e:
        print(f"✗ Redis connection failed: {e}")
        print("Please ensure Redis is running:")
        print("  - Docker: docker run -d -p 6379:6379 redis:7-alpine")
        print("  - Local: redis-server")
        sys.exit(1)


def main():
    """Main entry point."""
    print("GPU Utilizer Server")
    print("=" * 50)

    # Load settings
    settings = get_settings()

    # Setup logging
    setup_logging(settings.log_level)
    logger = logging.getLogger(__name__)

    # Check requirements
    check_requirements()

    # Create app
    app = create_app()

    print(f"\nStarting server on {settings.host}:{settings.port}")
    print(f"GPU IDs: {settings.gpu_ids}")
    print(f"Max workers: {settings.max_workers}")
    print("=" * 50)

    # Start server
    try:
        uvicorn.run(
            app,
            host=settings.host,
            port=settings.port,
            workers=settings.workers,
            log_level=settings.log_level.lower(),
            reload=settings.reload,
        )
    except KeyboardInterrupt:
        print("\nShutting down server...")
        logger.info("Server shutdown requested")
    except (OSError, RuntimeError, ValueError) as e:
        print(f"Server error: {e}")
        logger.exception("Server error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()

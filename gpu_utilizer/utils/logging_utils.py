"""Logging utilities for GPU Utilizer."""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any, Optional


def error_message(exc: BaseException, *, include_type: bool = False) -> str:
    """Keep broken exception formatting in user handlers from hiding a failure."""
    try:
        message = str(exc)
    except BaseException:
        return f"{type(exc).__name__} (message unavailable)"
    return f"{type(exc).__name__}: {message}" if include_type else message


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: Optional[str] = None,
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
) -> None:
    """Setup logging configuration.

    Args:
        log_level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Log file path (None for stdout only)
        log_format: Log format string
        max_file_size: Maximum log file size in bytes
        backup_count: Number of backup files to keep
    """
    if log_format is None:
        log_format = (
            "%(asctime)s - %(name)s - %(levelname)s - "
            "[%(filename)s:%(lineno)d] - %(message)s"
        )

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter(log_format)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler (if specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=max_file_size, backupCount=backup_count
        )
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Set specific logger levels
    logging.getLogger("gpu_utilizer").setLevel(getattr(logging, log_level.upper()))

    # Reduce noise from external libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.getLogger("fastapi").setLevel(logging.INFO)

    logging.info("Logging configured: level=%s, file=%s", log_level, log_file)


class ContextLogger:
    """Logger with context information."""

    def __init__(self, name: str, context: Optional[dict] = None) -> None:
        """Initialize context logger.

        Args:
            name: Logger name
            context: Context dictionary
        """
        self.logger = logging.getLogger(name)
        self.context = context or {}

    def _format_message(self, message: str) -> str:
        """Format message with context."""
        if not self.context:
            return message

        context_str = " ".join(f"{k}={v}" for k, v in self.context.items())
        return f"[{context_str}] {message}"

    def debug(self, message: str, **kwargs: Any) -> None:
        """Log debug message."""
        self.logger.debug(self._format_message(message), **kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        """Log info message."""
        self.logger.info(self._format_message(message), **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        """Log warning message."""
        self.logger.warning(self._format_message(message), **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        """Log error message."""
        self.logger.error(self._format_message(message), **kwargs)

    def critical(self, message: str, **kwargs: Any) -> None:
        """Log critical message."""
        self.logger.critical(self._format_message(message), **kwargs)

    def with_context(self, **context: Any) -> "ContextLogger":
        """Create new logger with additional context.

        Args:
            **context: Additional context

        Returns:
            New context logger
        """
        new_context = {**self.context, **context}
        return ContextLogger(self.logger.name, new_context)


def get_context_logger(name: str, **context: Any) -> ContextLogger:
    """Get context logger.

    Args:
        name: Logger name
        **context: Context information

    Returns:
        Context logger
    """
    return ContextLogger(name, context)

"""Logging configuration module."""
import logging
import logging.handlers
from datetime import datetime
import os


class LoggerConfig:
    """Centralized logger configuration."""

    LOG_DIR = "logs"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s"
    DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

    @staticmethod
    def setup_logger(name, level=logging.INFO):
        """Set up a logger with file and console handlers."""
        os.makedirs(LoggerConfig.LOG_DIR, exist_ok=True)

        logger = logging.getLogger(name)
        logger.setLevel(level)

        if logger.handlers:
            return logger

        formatter = logging.Formatter(
            LoggerConfig.LOG_FORMAT, datefmt=LoggerConfig.DATE_FORMAT
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        log_file = os.path.join(
            LoggerConfig.LOG_DIR,
            f"automation_{datetime.now().strftime('%Y%m%d')}.log"
        )
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=10485760, backupCount=5
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger


def get_logger(name):
    """Get or create a logger."""
    return LoggerConfig.setup_logger(name)

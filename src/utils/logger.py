"""Structured logging via loguru."""
import sys
from loguru import logger
from pathlib import Path


def get_logger(name: str = "atds", log_file: str = "results/logs/app.log"):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    logger.add(log_file, level="DEBUG", rotation="10 MB", retention="30 days")
    return logger.bind(name=name)

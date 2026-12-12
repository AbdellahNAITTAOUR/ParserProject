import logging

from app.core.config import Settings


def configure_logging(settings: Settings) -> None:
    """Configure a concise structured log format for the application process."""
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

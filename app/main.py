from fastapi import FastAPI

from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.core.config import get_settings
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(settings)

    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Document parsing, indexing, and search service.",
    )
    application.include_router(health_router)
    application.include_router(documents_router)
    return application


app = create_app()

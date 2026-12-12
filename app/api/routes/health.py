from fastapi import APIRouter, status

from app.models.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
def get_health() -> HealthResponse:
    """Report whether the application process is available."""
    return HealthResponse(status="ok")

from fastapi import APIRouter

router = APIRouter()


@router.get("/", summary="Health check")
def health():
    """Simple health endpoint."""
    return {"status": "ok"}

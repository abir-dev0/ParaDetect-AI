from fastapi import APIRouter
from app.core.config import settings
import sys

router = APIRouter()

@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "python_version": sys.version.split()[0],
        "device": "cpu",
        "models": {
            "sbert_model": settings.SBERT_MODEL_NAME,
            "cross_encoder_model": settings.CROSS_ENCODER_MODEL_NAME,
        }
    }

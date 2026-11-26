from fastapi import APIRouter
from app.api.endpoints import (
    health,
    compare,
    documents,
    models_api,
    cross_lingual,
    adversarial,
    evaluation,
    history,
    datasets_api
)

api_router = APIRouter()

api_router.include_router(health.router, tags=["Health"])
api_router.include_router(compare.router, tags=["Text Comparison"])
api_router.include_router(documents.router, tags=["Document Analysis"])
api_router.include_router(models_api.router, tags=["Models Laboratory"])
api_router.include_router(cross_lingual.router, tags=["Cross-Lingual"])
api_router.include_router(adversarial.router, tags=["Adversarial Testing"])
api_router.include_router(evaluation.router, tags=["Evaluation & Research"])
api_router.include_router(history.router, tags=["History"])
api_router.include_router(datasets_api.router, tags=["Datasets"])

from pydantic import BaseModel
from typing import List, Dict, Optional, Any

class ModelInfo(BaseModel):
    id: str
    name: str
    architecture: str
    description: str
    parameters_count: str
    supported_languages: List[str]
    is_loaded: bool
    is_fine_tuned: bool
    status: str  # ready, loading, not_downloaded, error

class ModelLaboratoryComparisonRequest(BaseModel):
    text_1: str
    text_2: str

class SingleModelComparisonResult(BaseModel):
    model_id: str
    model_name: str
    similarity_score: float
    latency_ms: float
    classification: str
    confidence: float
    notes: str

class ModelLaboratoryComparisonResponse(BaseModel):
    results: List[SingleModelComparisonResult]

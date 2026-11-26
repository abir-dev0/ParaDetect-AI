from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class PassageMatch(BaseModel):
    passage_id: int
    passage_text: str
    source_document_name: str
    source_url: Optional[str] = None
    source_type: str = "local"
    matched_source_passage: str
    similarity_score: float
    lexical_similarity: float
    predicted_relationship: str
    decision: str
    confidence: float
    evidence: Optional[Dict[str, Any]] = None

class DocumentAnalysisResponse(BaseModel):
    id: Optional[int] = None
    filename: str
    file_type: str
    total_passages: int
    suspicious_passages_count: int
    max_similarity: float
    avg_similarity: float
    summary_verdict: str  # e.g., "Clean / Independent", "Review Recommended", "High Semantic Reuse"
    web_discovery_enabled: bool = False
    web_sources_found: int = 0
    matches: List[PassageMatch]
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class DocumentUploadResponse(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    extracted_text_preview: str
    total_characters: int
    estimated_passages: int

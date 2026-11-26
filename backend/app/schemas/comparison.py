from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
from datetime import datetime

class SentenceAlignment(BaseModel):
    sentence_1: str
    sentence_2: str
    similarity: float
    alignment_type: str = "direct"  # direct, paraphrase, structural_change, unrelated

class EvidenceBreakdown(BaseModel):
    semantic_similarity: float
    lexical_similarity: float
    concept_preservation_score: float
    structural_similarity: float
    shared_concepts: List[str] = []
    altered_expressions: List[Dict[str, str]] = []  # [{"original": "...", "replacement": "..."}]
    aligned_sentences: List[SentenceAlignment] = []

class TextComparisonRequest(BaseModel):
    text_1: str = Field(..., min_length=5, description="Source or primary text")
    text_2: str = Field(..., min_length=5, description="Compared or suspicious text")
    model_name: Optional[str] = Field("ensemble", description="Model: tfidf, sentence_bert, cross_encoder, or ensemble")
    language_1: Optional[str] = Field(None, description="Language code of text_1 (auto-detected if None)")
    language_2: Optional[str] = Field(None, description="Language code of text_2 (auto-detected if None)")
    sensitivity: Optional[str] = Field("standard", description="Detection threshold: 'tolerant', 'standard', or 'strict'")

class TextComparisonResponse(BaseModel):
    similarity_score: float
    lexical_similarity: float
    predicted_label: int
    predicted_relationship: str
    decision: str  # Likely independent | Potential semantic reuse | Uncertain: human review recommended
    confidence: float
    uncertainty: float
    class_probabilities: Dict[str, float]
    evidence: EvidenceBreakdown
    explanation: str
    language_1: str
    language_2: str
    model_used: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class ComparisonHistoryItem(BaseModel):
    id: int
    created_at: datetime
    text_1_preview: str
    text_2_preview: str
    similarity_score: float
    predicted_relationship: str
    decision: str
    confidence: float

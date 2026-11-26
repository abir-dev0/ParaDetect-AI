import os
import json
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

from app.services.adversarial_engine import AdversarialParaphraseEngine
from app.models.sentence_bert import get_sentence_bert_model
from app.models.source_aware import get_source_aware_model

router = APIRouter()

class TransformRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Passage to transform adversarially")
    original_source_text: Optional[str] = Field(None, description="Optional original source to measure detection against")
    transformation_type: str = Field(
        "all",
        description="synonym_replacement | sentence_restructuring | word_reordering | active_passive | back_translation | ai_generated_rewrite | summarization | all"
    )

class TransformResponse(BaseModel):
    original_text: str
    transformed_text: str
    transformation_type: str
    all_variants: Optional[Dict[str, str]] = None
    similarity_with_source: Optional[float] = None
    source_aware_prediction: Optional[Dict[str, Any]] = None

@router.post("/adversarial/transform", response_model=TransformResponse)
def apply_adversarial_transform(payload: TransformRequest):
    """
    Applies adversarial transformations to test detection model robustness.
    """
    engine = AdversarialParaphraseEngine()
    tt = payload.transformation_type.lower()
    text = payload.text

    all_vars = None
    if tt == "all":
        all_vars = engine.generate_all_adversarial_variants(text)
        transformed = all_vars["ai_generated_rewrite"]
    elif tt == "synonym_replacement":
        transformed = engine.apply_synonym_replacement(text)
    elif tt == "sentence_restructuring":
        transformed = engine.apply_sentence_restructuring(text)
    elif tt == "word_reordering":
        transformed = engine.apply_word_reordering(text)
    elif tt == "active_passive":
        transformed = engine.apply_active_passive_transformation(text)
    elif tt == "back_translation":
        transformed = engine.apply_back_translation_simulation(text)
    elif tt == "ai_generated_rewrite":
        transformed = engine.apply_ai_prompt_rewrite(text)
    elif tt == "summarization":
        transformed = engine.apply_text_summarization(text)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown transformation type: {payload.transformation_type}")

    sim = None
    sa_pred = None
    if payload.original_source_text:
        sbert = get_sentence_bert_model()
        sa_model = get_source_aware_model()
        sim = round(float(sbert.compute_similarity(payload.original_source_text, transformed)), 3)
        sa_pred = sa_model.predict(payload.original_source_text, transformed)

    return TransformResponse(
        original_text=text,
        transformed_text=transformed,
        transformation_type=tt,
        all_variants=all_vars,
        similarity_with_source=sim,
        source_aware_prediction=sa_pred
    )

@router.get("/adversarial/benchmark")
def get_adversarial_benchmark():
    """Returns precomputed adversarial robustness results across models."""
    report_file = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "research", "results", "adversarial_evaluation_report.json")
    )
    if os.path.exists(report_file):
        with open(report_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"message": "Benchmark not generated yet. Run run_adversarial_experiments.py."}

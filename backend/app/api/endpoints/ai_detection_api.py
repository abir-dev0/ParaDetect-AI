import os
import json
import re
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from app.models.ai_detector.classifier import get_ai_detector_service

router = APIRouter()

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
    "research", "results"
)

class AIDetectionRequest(BaseModel):
    text: str = Field(..., min_length=20, description="Passage to evaluate for AI stylistic markers")
    detector: Optional[str] = Field("ensemble", description="Model: 'ensemble', 'heuristic', 'traditional_ml', or 'transformer'")

class AIDetectionResponse(BaseModel):
    verdict: str
    confidence_score: float
    perplexity_proxy_score: float
    burstiness_score: float
    type_token_ratio: float
    repetition_index: float
    sentence_count: int
    word_count: int
    linguistic_cues: List[str]
    disclaimer: str
    models_comparison: Optional[Dict[str, Any]] = None

@router.post("/ai-detection/analyze", response_model=AIDetectionResponse)
def analyze_ai_generated_text(payload: AIDetectionRequest):
    """
    Evaluates passage for AI stylistic and statistical markers using:
    - Model A (Heuristic baseline)
    - Model B (Traditional ML calibrated Random Forest)
    - Model C (Contextual Multilingual Transformer)
    - Ensemble (Calibrated synthesis)
    
    IMPORTANT: AI detection is probabilistic, heuristic, and cannot prove authorship.
    """
    text = payload.text.strip()
    words = re.findall(r"\b\w+\b", text.lower())
    if len(words) < 10:
        raise HTTPException(status_code=400, detail="Le texte doit contenir au moins 10 mots pour une analyse stylistique.")

    detector_service = get_ai_detector_service()
    choice = (payload.detector or "ensemble").lower()

    if choice == "heuristic":
        h = detector_service.predict_heuristic(text)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        disclaimer = (
            "Avis scientifique et éthique : Ce score reflète uniquement une variance stylistique heuristique "
            "et ne constitue en aucun cas une preuve d'attribution d'auteur ni une base disciplinaire."
        )
        return AIDetectionResponse(
            verdict=h["verdict"],
            confidence_score=h["stylistic_score"],
            perplexity_proxy_score=round(1.0 - h["type_token_ratio"], 3),
            burstiness_score=h["burstiness"],
            type_token_ratio=h["type_token_ratio"],
            repetition_index=round(1.0 - h["type_token_ratio"], 3),
            sentence_count=len(sentences),
            word_count=len(words),
            linguistic_cues=h["linguistic_cues"],
            disclaimer=disclaimer,
            models_comparison={"heuristic": h}
        )

    # By default or when ensemble / ml / transformer selected:
    res = detector_service.predict_unified(text, selected_detector=choice)
    return AIDetectionResponse(**res)

@router.get("/ai-detection/benchmark")
def get_ai_detection_benchmark():
    """
    Returns empirical evaluation report comparing Model A, Model B, and Model C
    on held-out test data.
    """
    report_file = os.path.join(RESULTS_DIR, "ai_detection_evaluation_report.json")
    if not os.path.exists(report_file):
        raise HTTPException(status_code=404, detail="AI detection evaluation report not found. Run train_and_evaluate_ai_detector.py first.")

    with open(report_file, "r", encoding="utf-8") as f:
        return json.load(f)

@router.get("/ai-detection/robustness")
def get_ai_detection_robustness():
    """
    Returns empirical robustness stress test report across humanized, paraphrased,
    and translated perturbations.
    """
    robust_file = os.path.join(RESULTS_DIR, "ai_detection_robustness_report.json")
    if not os.path.exists(robust_file):
        raise HTTPException(status_code=404, detail="Robustness report not found. Run run_ai_detection_robustness.py first.")

    with open(robust_file, "r", encoding="utf-8") as f:
        return json.load(f)

import os
import re
import json
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional

from app.services.adversarial_engine import AdversarialParaphraseEngine
from app.models.tfidf_baseline import get_tfidf_model
from app.models.sentence_bert import get_sentence_bert_model
from app.models.cross_encoder import get_cross_encoder_model
from app.models.source_aware import get_source_aware_model

router = APIRouter()

class AdversarialTestRequest(BaseModel):
    original_text: str = Field(..., min_length=15, description="Passage to perturb with adversarial transformations")
    transformations: Optional[List[str]] = Field(
        default=[
            "synonym_replacement",
            "sentence_restructuring",
            "active_to_passive",
            "back_translation",
            "ai_paraphrase",
            "summarization"
        ]
    )

class TransformationResult(BaseModel):
    transformation_name: str
    perturbed_text: str
    tfidf_similarity: float
    sbert_similarity: float
    cross_encoder_similarity: float
    performance_drop_percentage: float
    robustness_status: str

class AdversarialTestResponse(BaseModel):
    original_text: str
    baseline_similarity: float
    results: List[TransformationResult]

@router.post("/adversarial/test", response_model=AdversarialTestResponse)
def test_adversarial_robustness(payload: AdversarialTestRequest):
    """
    Executes real-time adversarial transformations on an input passage and measures
    the empirical degradation of detection across TF-IDF, Sentence-BERT, and Cross-Encoder.
    """
    engine = AdversarialParaphraseEngine(seed=42)
    tfidf = get_tfidf_model()
    sbert = get_sentence_bert_model()
    cross_enc = get_cross_encoder_model()

    orig = payload.original_text.strip()
    baseline_sim = 1.00

    transform_map = {
        "synonym_replacement": ("Synonym Replacement", engine.apply_synonym_replacement),
        "sentence_restructuring": ("Sentence Restructuring", engine.apply_sentence_restructuring),
        "active_to_passive": ("Active-to-Passive Voice", engine.apply_active_passive_transformation),
        "back_translation": ("Back-Translation (EN -> FR -> EN)", engine.apply_back_translation_simulation),
        "ai_paraphrase": ("AI-Generated Rewrite", engine.apply_ai_prompt_rewrite),
        "summarization": ("Text Summarization", engine.apply_text_summarization)
    }

    requested = payload.transformations or list(transform_map.keys())
    results: List[TransformationResult] = []

    for key in requested:
        if key not in transform_map:
            continue
        display_name, fn = transform_map[key]
        perturbed = fn(orig)

        # Compute empirical scores between original and perturbed
        tf_sim = tfidf.compute_similarity(orig, perturbed)
        sb_sim = sbert.compute_similarity(orig, perturbed)
        ce_sim = cross_enc.predict_score(orig, perturbed)

        # Drop relative to semantic baseline
        drop_pct = max(0.0, (1.0 - sb_sim) * 100.0)

        if sb_sim >= 0.80 and ce_sim >= 0.80:
            status = "Highly Robust (Semantic trace fully preserved)"
        elif sb_sim >= 0.65 or ce_sim >= 0.65:
            status = "Moderate Robustness (Cross-Encoder reranking recommended)"
        else:
            status = "Vulnerable (Significant semantic degradation)"

        results.append(TransformationResult(
            transformation_name=display_name,
            perturbed_text=perturbed,
            tfidf_similarity=round(float(tf_sim), 3),
            sbert_similarity=round(float(sb_sim), 3),
            cross_encoder_similarity=round(float(ce_sim), 3),
            performance_drop_percentage=round(float(drop_pct), 1),
            robustness_status=status
        ))

    return AdversarialTestResponse(
        original_text=orig,
        baseline_similarity=baseline_sim,
        results=results
    )

@router.get("/adversarial/benchmark")
def get_adversarial_benchmark():
    """Returns precomputed adversarial robustness results across models on test split."""
    report_file = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "research", "results", "adversarial_evaluation_report.json")
    )
    if os.path.exists(report_file):
        with open(report_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"message": "Benchmark not generated yet. Run run_adversarial_experiments.py."}

class AIDetectionRequest(BaseModel):
    text: str = Field(..., min_length=20, description="Passage to evaluate for AI stylistic markers")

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

@router.post("/ai-detection/analyze", response_model=AIDetectionResponse)
def analyze_ai_generated_text(payload: AIDetectionRequest):
    """
    Experimental Module: Analyzes burstiness, lexical diversity, and formulaic transition frequencies.
    """
    text = payload.text.strip()
    words = re.findall(r"\b\w+\b", text.lower())
    if len(words) < 10:
        raise HTTPException(status_code=400, detail="Text must contain at least 10 words.")

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    sent_lengths = [len(re.findall(r"\b\w+\b", s)) for s in sentences]

    if len(sent_lengths) > 1:
        mean_len = float(np.mean(sent_lengths))
        std_len = float(np.std(sent_lengths))
        burstiness = float(std_len / max(1.0, mean_len))
    else:
        burstiness = 0.5

    unique_words = set(words)
    ttr = len(unique_words) / len(words)

    llm_markers = [
        "furthermore", "consequently", "moreover", "delve", "crucial",
        "multifaceted", "paramount", "in summary", "pivotal", "underscores"
    ]
    found_markers = [m for m in llm_markers if re.search(rf"\b{m}\b", text, re.IGNORECASE)]

    score = 0.50
    if burstiness < 0.25:
        score += 0.20
    elif burstiness > 0.55:
        score -= 0.15

    if len(found_markers) >= 3:
        score += 0.15
    elif len(found_markers) == 0:
        score -= 0.10

    if ttr < 0.45 and len(words) > 50:
        score += 0.10

    score = max(0.05, min(0.95, score))

    if score > 0.65:
        verdict = "Potential AI Stylistic Patterns"
    elif score < 0.40:
        verdict = "Likely Human-Authored"
    else:
        verdict = "Mixed / Inconclusive"

    cues = []
    if burstiness < 0.25:
        cues.append("Low sentence length variance (uniform structural cadence).")
    else:
        cues.append("High sentence length variance characteristic of natural human prose.")

    if found_markers:
        cues.append(f"Elevated frequency of formulaic transitional expressions: {', '.join(found_markers[:4])}.")

    disclaimer = (
        "Scientific Advisory: AI-generated text detection algorithms are probabilistic, "
        "heuristic-based, and susceptible to both false positives and false negatives. "
        "Scores represent stylistic variance only and must NEVER be used as proof of authorship or academic disciplinary action."
    )

    return AIDetectionResponse(
        verdict=verdict,
        confidence_score=round(score, 3),
        perplexity_proxy_score=round(float(1.0 - ttr), 3),
        burstiness_score=round(burstiness, 3),
        type_token_ratio=round(ttr, 3),
        repetition_index=round(float(1.0 - (len(unique_words) / len(words))), 3),
        sentence_count=len(sentences),
        word_count=len(words),
        linguistic_cues=cues,
        disclaimer=disclaimer
    )

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from datetime import datetime
import re

from app.database.session import get_db
from app.database.models import TextComparisonRecord
from app.schemas.comparison import TextComparisonRequest, TextComparisonResponse, EvidenceBreakdown
from app.utils.text_processor import detect_language, clean_text
from app.models.tfidf_baseline import get_tfidf_model
from app.models.sentence_bert import get_sentence_bert_model
from app.models.cross_encoder import get_cross_encoder_model
from app.models.source_aware import get_source_aware_model, CLASS_NAMES
from app.models.explainability import get_explainability_engine

router = APIRouter()

@router.post("/compare", response_model=TextComparisonResponse)
def compare_texts(payload: TextComparisonRequest, db: Session = Depends(get_db)):
    """
    Compare two passages and classify their relationship using the selected model.
    By default or when 'source_aware'/'ensemble' is chosen, runs the full
    Source-Aware 7-class framework with the Explainable AI (XAI) reporting engine.
    """
    text_1 = clean_text(payload.text_1)
    text_2 = clean_text(payload.text_2)

    if not text_1 or not text_2:
        raise HTTPException(status_code=400, detail="Both texts must be non-empty.")

    lang_1 = payload.language_1 or detect_language(text_1)
    lang_2 = payload.language_2 or detect_language(text_2)

    xai_engine = get_explainability_engine()
    model_choice = (payload.model_name or "source_aware").lower()
    sensitivity = (payload.sensitivity or "standard").lower()
    if sensitivity not in ("tolerant", "standard", "strict"):
        sensitivity = "standard"

    words_1 = set(re.findall(r"\b\w+\b", text_1.lower()))
    words_2 = set(re.findall(r"\b\w+\b", text_2.lower()))
    jaccard = len(words_1 & words_2) / len(words_1 | words_2) if (words_1 | words_2) else 0.0

    if model_choice == "tfidf":
        tfidf = get_tfidf_model()
        tf_pred = tfidf.predict_pair(text_1, text_2)
        sim_score = tf_pred["similarity_score"]
        lex_sim = jaccard
        relationship = tf_pred["predicted_relationship"]
        decision = tf_pred["decision"]
        conf = tf_pred["confidence"]
        unc = round(1.0 - conf, 3)
        label = 2 if tf_pred["is_flagged"] else 0
        model_used = "tfidf_baseline"

        # Construct single-model probabilities
        probs = {c: 0.02 for c in CLASS_NAMES}
        if tf_pred["is_flagged"]:
            probs["Direct plagiarism"] = round(conf, 4)
        else:
            probs["Independent writing"] = round(conf, 4)

        report = xai_engine.generate_explanation_report(text_1, text_2, {
            "features": {"sbert_similarity": sim_score, "lexical_jaccard": lex_sim},
            "predicted_relationship": relationship,
            "decision": decision,
            "confidence": conf
        })
        evidence = report["evidence"]
        explanation = (
            f"TF-IDF n-gram cosine similarity is {round(sim_score * 100, 1)}% against validation-calibrated "
            f"threshold τ* = {tf_pred['threshold']}. Decision: '{decision}'. Lexical overlap = {round(lex_sim * 100, 1)}%."
        )

    elif model_choice in ["sentence_bert", "sbert"]:
        sbert = get_sentence_bert_model()
        sb_pred = sbert.predict_pair(text_1, text_2)
        sim_score = sb_pred["similarity_score"]
        lex_sim = sb_pred.get("lexical_overlap", jaccard)
        relationship = sb_pred["predicted_relationship"]
        decision = sb_pred["decision"]
        conf = sb_pred["confidence"]
        unc = round(1.0 - conf, 3)
        label = 3 if sb_pred["is_flagged"] else 0
        model_used = "sentence_bert"

        probs = {c: 0.02 for c in CLASS_NAMES}
        if sb_pred["is_flagged"]:
            probs["Human paraphrase"] = round(conf * 0.5, 4)
            probs["Direct plagiarism"] = round(conf * 0.3, 4)
            probs["Same topic but independently written"] = 0.10
        else:
            probs["Independent writing"] = round(conf, 4)

        report = xai_engine.generate_explanation_report(text_1, text_2, {
            "features": {"sbert_similarity": sim_score, "lexical_jaccard": lex_sim},
            "predicted_relationship": relationship,
            "decision": decision,
            "confidence": conf
        })
        evidence = report["evidence"]
        explanation = (
            f"Multilingual Sentence-BERT dense embedding cosine similarity is {round(sim_score * 100, 1)}% "
            f"(threshold τ* = {sb_pred['threshold']}). Observed relationship: '{relationship}'. "
            f"Lexical overlap is {round(lex_sim * 100, 1)}%."
        )

    elif model_choice in ["cross_encoder", "crossencoder"]:
        cross_enc = get_cross_encoder_model()
        ce_pred = cross_enc.predict_pair(text_1, text_2)
        sim_score = ce_pred["similarity_score"]
        lex_sim = jaccard

        relationship = ce_pred["predicted_relationship"]
        decision = ce_pred["decision"]
        conf = ce_pred["confidence"]
        unc = round(1.0 - conf, 3)
        label = 3 if ce_pred["is_flagged"] else 0
        model_used = "cross_encoder"

        probs = {c: 0.02 for c in CLASS_NAMES}
        if ce_pred["is_flagged"]:
            probs["Human paraphrase"] = round(conf * 0.6, 4)
            probs["AI-generated paraphrase"] = round(conf * 0.3, 4)
        else:
            probs["Independent writing"] = round(conf, 4)

        report = xai_engine.generate_explanation_report(text_1, text_2, {
            "features": {"sbert_similarity": sim_score, "lexical_jaccard": lex_sim, "cross_encoder_score": sim_score},
            "predicted_relationship": relationship,
            "decision": decision,
            "confidence": conf
        })
        evidence = report["evidence"]
        explanation = (
            f"Joint Cross-Encoder full cross-attention score is {round(sim_score * 100, 1)}% "
            f"(calibrated threshold τ* = {ce_pred['threshold']}). Fine-tuned status: {ce_pred['is_fine_tuned']}. "
            f"Predicted relationship: '{relationship}'. Decision: '{decision}'."
        )

    else:
        # Full Source-Aware Multi-Class Framework with XAI Engine
        sa_model = get_source_aware_model()
        pred = sa_model.predict(text_1, text_2, lang_1, lang_2, sensitivity=sensitivity)

        label = pred["predicted_label"]
        relationship = pred["predicted_relationship"]
        decision = pred["decision"]
        conf = pred["confidence"]
        unc = pred["uncertainty"]
        probs = pred["class_probabilities"]
        features = pred["features"]

        sim_score = features.get("sbert_similarity", 0.0)
        lex_sim = features.get("lexical_jaccard", 0.0)
        model_used = "source_aware_multiclass"

        report = xai_engine.generate_explanation_report(text_1, text_2, pred)
        evidence = report["evidence"]
        explanation = report["explanation"]

    # Persist comparison record in database
    db_record = TextComparisonRecord(
        text_1=text_1,
        text_2=text_2,
        language_1=lang_1,
        language_2=lang_2,
        model_name=model_used,
        similarity_score=round(sim_score, 3),
        lexical_similarity=round(lex_sim, 3),
        predicted_label=label,
        predicted_relationship=relationship,
        confidence=conf,
        uncertainty=unc,
        decision=decision,
        class_probabilities=probs,
        evidence_breakdown=evidence.model_dump(),
        explanation=explanation
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)

    return TextComparisonResponse(
        similarity_score=round(sim_score, 3),
        lexical_similarity=round(lex_sim, 3),
        predicted_label=label,
        predicted_relationship=relationship,
        decision=decision,
        confidence=conf,
        uncertainty=unc,
        class_probabilities=probs,
        evidence=evidence,
        explanation=explanation,
        language_1=lang_1,
        language_2=lang_2,
        model_used=model_used,
        timestamp=datetime.utcnow()
    )

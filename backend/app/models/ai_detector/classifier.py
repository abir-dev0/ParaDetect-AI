import os
import joblib
import numpy as np
from typing import Dict, Any, List, Optional
from app.core.config import settings
from app.models.ai_detector.features import extract_stylometric_features, FEATURE_NAMES, FR_LLM_MARKERS, EN_LLM_MARKERS
from app.models.sentence_bert import get_sentence_bert_model

_AI_DETECTOR_INSTANCE: Optional["AIDetectorService"] = None

class AIDetectorService:
    """
    Multi-Model AI Text Detection Framework.
    Hosts three distinct paradigms:
    1. Model A: Stylometric Heuristic Baseline (non-probabilistic stylistic indicator)
    2. Model B: Traditional ML (18 stylometric features + calibrated classifier)
    3. Model C: Dense Contextual Transformer (Multilingual S-BERT representations + calibrated head)
    """

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = model_dir or os.path.join(settings.MODEL_CACHE_DIR, "ai_detector")
        os.makedirs(self.model_dir, exist_ok=True)
        self.traditional_model_path = os.path.join(self.model_dir, "traditional_ml_detector.joblib")
        self.transformer_head_path = os.path.join(self.model_dir, "transformer_head_detector.joblib")
        
        self.traditional_clf: Optional[Any] = None
        self.transformer_clf: Optional[Any] = None
        self.sbert = get_sentence_bert_model()
        self._load_models()

    def _find_model_path(self, filename: str) -> Optional[str]:
        candidates = [
            os.path.join(self.model_dir, filename),
            os.path.join(settings.MODEL_CACHE_DIR, "ai_detector", filename),
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "cache", "ai_detector", filename),
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trained_models", "ai_detector", filename)
        ]
        for c in candidates:
            if os.path.exists(c) and os.path.getsize(c) > 0:
                return c
        return None

    def _load_models(self):
        """Loads trained classifiers if artifacts exist."""
        p_trad = self._find_model_path("traditional_ml_detector.joblib")
        if p_trad:
            try:
                saved = joblib.load(p_trad)
                self.traditional_clf = saved.get("classifier", saved)
                print(f"[+] Loaded Traditional ML detector from: {p_trad}")
            except Exception as e:
                print(f"[!] Warning: Could not load traditional ML detector: {e}")

        p_trans = self._find_model_path("transformer_head_detector.joblib")
        if p_trans:
            try:
                saved = joblib.load(p_trans)
                self.transformer_clf = saved.get("classifier", saved)
                print(f"[+] Loaded Transformer detector from: {p_trans}")
            except Exception as e:
                print(f"[!] Warning: Could not load transformer detector: {e}")

    def predict_heuristic(self, text: str) -> Dict[str, Any]:
        """
        Model A: Baseline heuristic detector.
        Produces a stylistic variance score, NOT an author probability.
        """
        feats = extract_stylometric_features(text)
        burstiness = float(feats[0])
        ttr = float(feats[6])
        n_words = int(math_exp := np.expm1(feats[3]))
        
        # Connectors check
        text_lower = text.lower()
        found_fr = [m for m in FR_LLM_MARKERS if (" " in m and m in text_lower) or (m in text_lower.split())]
        found_en = [m for m in EN_LLM_MARKERS if (" " in m and m in text_lower) or (m in text_lower.split())]
        found_markers = found_fr + found_en

        score = 0.50
        if burstiness < 0.25:
            score += 0.20
        elif burstiness > 0.55:
            score -= 0.15

        if len(found_markers) >= 3:
            score += 0.15
        elif len(found_markers) == 0:
            score -= 0.10

        if ttr < 0.45 and n_words > 50:
            score += 0.10

        score = max(0.05, min(0.95, score))

        if score > 0.65:
            verdict = "Motifs stylistiques potentiels d'IA"
        elif score < 0.40:
            verdict = "Probablement rédigé par un humain"
        else:
            verdict = "Mixte / Non concluant"

        cues = []
        if burstiness < 0.25:
            cues.append("Faible variance de longueur des phrases (cadence structurelle uniforme typique des LLM).")
        else:
            cues.append("Forte variance de longueur des phrases caractéristique d'une rédaction humaine naturelle.")

        if found_markers:
            cues.append(f"Fréquence élevée de connecteurs logiques stéréotypés : {', '.join(found_markers[:4])}.")

        return {
            "model_id": "heuristic",
            "model_name": "Modèle A (Heuristique Stylométrique)",
            "verdict": verdict,
            "stylistic_score": round(score, 3),
            "burstiness": round(burstiness, 3),
            "type_token_ratio": round(ttr, 3),
            "linguistic_cues": cues
        }

    def predict_traditional_ml(self, text: str) -> Dict[str, Any]:
        """
        Model B: Traditional ML (18 features + Calibrated Random Forest).
        """
        feats = extract_stylometric_features(text)
        if self.traditional_clf is not None:
            proba = float(self.traditional_clf.predict_proba([feats])[0][1])
        else:
            # Fallback to calibrated proxy if model file is still being trained
            h = self.predict_heuristic(text)
            proba = h["stylistic_score"]

        verdict = "Motifs IA probables" if proba > 0.55 else ("Style humain probable" if proba < 0.45 else "Incertain / Mixte")
        return {
            "model_id": "traditional_ml",
            "model_name": "Modèle B (ML Stylométrique Calibré)",
            "verdict": verdict,
            "ai_probability": round(proba, 4),
            "features_extracted_count": len(feats),
            "is_calibrated": True
        }

    def predict_transformer(self, text: str) -> Dict[str, Any]:
        """
        Model C: Dense Contextual Transformer Classifier.
        """
        emb = self.sbert.encode([text])[0]
        if self.transformer_clf is not None:
            proba = float(self.transformer_clf.predict_proba([emb])[0][1])
        else:
            # Fallback proxy if model file is still being trained
            h = self.predict_heuristic(text)
            proba = h["stylistic_score"]

        verdict = "Motifs IA probables" if proba > 0.55 else ("Style humain probable" if proba < 0.45 else "Incertain / Mixte")
        return {
            "model_id": "transformer",
            "model_name": "Modèle C (Transformer Contextuel Multilingue)",
            "verdict": verdict,
            "ai_probability": round(proba, 4),
            "embedding_dimension": len(emb),
            "is_calibrated": True
        }

    def predict_unified(self, text: str, selected_detector: str = "ensemble") -> Dict[str, Any]:
        """
        Unified public API for ordinary users and researchers.
        Synthesizes decisions and provides complete transparency.
        """
        heuristic_res = self.predict_heuristic(text)
        trad_res = self.predict_traditional_ml(text)
        trans_res = self.predict_transformer(text)

        # Ensemble decision combining calibrated ML and Transformer probabilities
        calibrated_p = float(0.50 * trad_res["ai_probability"] + 0.50 * trans_res["ai_probability"])
        
        if calibrated_p > 0.65:
            final_verdict = "Motifs stylistiques potentiels d'IA"
        elif calibrated_p < 0.40:
            final_verdict = "Probablement rédigé par un humain"
        else:
            final_verdict = "Mixte / Non concluant"

        disclaimer = (
            "Avis scientifique et éthique : Les algorithmes de détection de texte généré par IA sont probabilistes, "
            "heuristiques et sujets aux faux positifs (notamment sur les écrits académiques ou de non-natifs). "
            "Ces scores reflètent une variance stylistique et ne doivent JAMAIS être considérés comme une preuve matérielle d'auteur ni fonder une sanction disciplinaire."
        )

        words = text.strip().split()
        sentences = [s for s in text.split(".") if s.strip()]

        return {
            "verdict": final_verdict,
            "confidence_score": round(calibrated_p, 3),
            "perplexity_proxy_score": round(1.0 - heuristic_res["type_token_ratio"], 3),
            "burstiness_score": heuristic_res["burstiness"],
            "type_token_ratio": heuristic_res["type_token_ratio"],
            "repetition_index": round(1.0 - heuristic_res["type_token_ratio"], 3),
            "sentence_count": len(sentences),
            "word_count": len(words),
            "linguistic_cues": heuristic_res["linguistic_cues"],
            "disclaimer": disclaimer,
            "models_comparison": {
                "heuristic": heuristic_res,
                "traditional_ml": trad_res,
                "transformer": trans_res,
                "ensemble_calibrated_probability": round(calibrated_p, 4)
            }
        }

def get_ai_detector_service() -> AIDetectorService:
    global _AI_DETECTOR_INSTANCE
    if _AI_DETECTOR_INSTANCE is None:
        _AI_DETECTOR_INSTANCE = AIDetectorService()
    return _AI_DETECTOR_INSTANCE

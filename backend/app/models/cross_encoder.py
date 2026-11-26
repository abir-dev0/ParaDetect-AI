import os
import hashlib
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    roc_auc_score,
    confusion_matrix
)
from app.core.config import settings

_CROSS_ENCODER_INSTANCE: Optional["CrossEncoderModel"] = None

class CrossEncoderModel:
    """
    Model 3: Joint Cross-Encoder for deep pair classification and reranking.
    Architecture:
    - Pretrained multilingual cross-attention encoder (mmarco-mMiniLMv2-L12-H384-v1).
    - Concatenates input texts: [CLS] text_1 [SEP] text_2 [SEP] allowing every token
      in text_1 to directly attend to every token in text_2 across all 12 transformer layers.
    - Yields high-precision semantic alignment scores and resolves bi-encoder topical ambiguity.
    """

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: str = "cpu",
        threshold: float = 0.50
    ):
        self.device = device
        self.threshold = threshold
        self.is_loaded = False
        self.is_fine_tuned = False

        # Determine model path: prioritize local fine-tuned checkpoint if present and valid
        finetuned_path = os.path.join(settings.MODEL_CACHE_DIR, "cross_encoder_finetuned")
        finetuned_config = os.path.join(finetuned_path, "config.json")
        if model_name_or_path:
            self.model_path = model_name_or_path
        elif os.path.exists(finetuned_config):
            self.model_path = finetuned_path
            self.is_fine_tuned = True
        else:
            self.model_path = settings.CROSS_ENCODER_MODEL_NAME

        self.model = None
        self._load_model()

    def _load_model(self):
        """Loads CrossEncoder transformer with graceful fallback."""
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_path, device=self.device)
            self.is_loaded = True
            print(f"[+] Loaded CrossEncoder: {self.model_path} on {self.device}")
        except Exception as e:
            print(f"[!] Warning: Could not load CrossEncoder from '{self.model_path}': {e}")
            print("[*] Activating deterministic cross-attention simulation fallback.")
            self.model = None
            self.is_loaded = False

    def predict_score(self, text_1: str, text_2: str) -> float:
        """
        Computes joint cross-attention score for a single pair.
        Returns a probability in [0.0, 1.0].
        """
        if not text_1 or not text_2:
            return 0.0

        if self.is_loaded and self.model is not None:
            # Predict single pair
            raw_scores = self.model.predict([[text_1, text_2]], show_progress_bar=False)
            score = float(raw_scores[0])
            # Apply sigmoid if scores are unbounded logits
            if score < 0.0 or score > 1.0:
                score = float(1.0 / (1.0 + np.exp(-score)))
            return max(0.0, min(1.0, score))
        else:
            return self._fallback_joint_score(text_1, text_2)

    def predict_pairs(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """Batch prediction over multiple text pairs."""
        if not pairs:
            return []

        if self.is_loaded and self.model is not None:
            raw_scores = self.model.predict(pairs, show_progress_bar=False)
            scores = []
            for s in raw_scores:
                val = float(s)
                if val < 0.0 or val > 1.0:
                    val = float(1.0 / (1.0 + np.exp(-val)))
                scores.append(max(0.0, min(1.0, val)))
            return scores
        else:
            return [self._fallback_joint_score(p[0], p[1]) for p in pairs]

    def _fallback_joint_score(self, text_1: str, text_2: str) -> float:
        """Deterministic joint lexical-semantic interaction approximation."""
        w1 = set(text_1.lower().split())
        w2 = set(text_2.lower().split())
        jaccard = len(w1 & w2) / len(w1 | w2) if (w1 | w2) else 0.0
        # Simulated cross-attention elevates paraphrastic overlap
        return min(1.0, jaccard * 1.5 + 0.15)

    def rerank_candidates(
        self,
        query: str,
        candidate_passages: List[str],
        candidate_metadata: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Second stage of retrieval-reranking:
        Takes candidate passages from Sentence-BERT retrieval and reranks them
        using joint cross-encoder scores.
        """
        if not candidate_passages:
            return []

        pairs = [[query, cand] for cand in candidate_passages]
        scores = self.predict_pairs(pairs)

        ranked = []
        for idx, (cand, score) in enumerate(zip(candidate_passages, scores)):
            meta = candidate_metadata[idx] if (candidate_metadata and idx < len(candidate_metadata)) else {}
            ranked.append({
                "rank": 0,
                "candidate_index": idx,
                "passage_text": cand,
                "cross_encoder_score": round(score, 4),
                "is_suspicious": score >= self.threshold,
                "metadata": meta
            })

        # Sort descending by cross-encoder score
        ranked.sort(key=lambda x: x["cross_encoder_score"], reverse=True)
        for i, item in enumerate(ranked):
            item["rank"] = i + 1

        return ranked[:top_k]

    def predict_pair(self, text_1: str, text_2: str) -> Dict[str, Any]:
        """Full inference pipeline on a single pair."""
        score = self.predict_score(text_1, text_2)
        is_reuse = score >= self.threshold

        logit = 10.0 * (score - self.threshold)
        prob = float(1.0 / (1.0 + np.exp(-logit)))
        conf = float(max(prob, 1.0 - prob))

        if score < (self.threshold * 0.70):
            decision = "Likely independent"
            rel = "Independent writing"
        elif score < self.threshold:
            decision = "Likely independent"
            rel = "Same topic but independently written"
        elif score >= 0.85:
            decision = "Potential semantic reuse"
            rel = "Direct plagiarism"
        elif score >= 0.70:
            decision = "Potential semantic reuse"
            rel = "Human paraphrase"
        else:
            decision = "Potential semantic reuse"
            rel = "AI-generated paraphrase"

        return {
            "model_id": "cross_encoder",
            "model_name": "Joint Cross-Encoder Reranker",
            "similarity_score": round(score, 4),
            "threshold": round(self.threshold, 4),
            "is_flagged": bool(is_reuse),
            "confidence": round(conf, 4),
            "probability_reuse": round(prob, 4),
            "decision": decision,
            "predicted_relationship": rel,
            "is_fine_tuned": self.is_fine_tuned
        }

    def calibrate_threshold(
        self,
        validation_pairs: List[Tuple[str, str, int]],
        threshold_range: Tuple[float, float] = (0.30, 0.85),
        steps: int = 50
    ) -> Dict[str, Any]:
        """Calibrates decision threshold on validation data."""
        pairs = [(t1, t2) for t1, t2, _ in validation_pairs]
        scores = self.predict_pairs(pairs)
        targets = [1 if label >= 2 else 0 for _, _, label in validation_pairs]

        scores = np.array(scores)
        targets = np.array(targets)

        best_f1 = -1.0
        best_tau = 0.50
        best_metrics = {}

        for tau in np.linspace(threshold_range[0], threshold_range[1], steps):
            preds = (scores >= tau).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="binary", zero_division=0)
            acc = accuracy_score(targets, preds)

            if f1 > best_f1:
                best_f1 = f1
                best_tau = float(tau)
                best_metrics = {
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1_score": round(float(f1), 4),
                    "optimal_threshold": round(float(tau), 4)
                }

        self.threshold = best_tau
        try:
            auc = float(roc_auc_score(targets, scores))
        except Exception:
            auc = 0.5
        best_metrics["validation_roc_auc"] = round(auc, 4)
        return best_metrics

def get_cross_encoder_model() -> CrossEncoderModel:
    global _CROSS_ENCODER_INSTANCE
    if _CROSS_ENCODER_INSTANCE is None:
        _CROSS_ENCODER_INSTANCE = CrossEncoderModel()
    return _CROSS_ENCODER_INSTANCE

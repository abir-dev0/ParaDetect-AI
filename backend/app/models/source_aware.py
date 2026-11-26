import os
import re
import joblib
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from app.core.config import settings
from app.utils.text_processor import detect_language, split_into_sentences
from app.models.sentence_bert import get_sentence_bert_model
from app.models.cross_encoder import get_cross_encoder_model

CLASS_NAMES = [
    "Independent writing",
    "Same topic but independently written",
    "Direct plagiarism",
    "Human paraphrase",
    "AI-generated paraphrase",
    "Cross-lingual paraphrase",
    "Summarized or structurally modified source"
]

DECISION_LIKELY_INDEPENDENT = "Likely independent"
DECISION_POTENTIAL_REUSE = "Potential semantic reuse"
DECISION_UNCERTAIN_REVIEW = "Uncertain: human review recommended"

_SOURCE_AWARE_INSTANCE: Optional["SourceAwareModel"] = None

class SourceAwareModel:
    """
    Core Research Contribution: Source-Aware Semantic Plagiarism Detection Framework.
    
    Distinguishes genuine textual reuse from independently written texts discussing the same topic.
    Extracts multi-faceted linguistic and semantic features:
    1. Semantic dense similarity (S-BERT)
    2. Joint cross-attention interaction (Cross-Encoder)
    3. Lexical Jaccard overlap
    4. Character 3-gram overlap
    5. Longest Common Subsequence (LCS) ratio
    6. Lexical-Semantic Divergence (Semantic Sim - Lexical Overlap)
    7. Length and structural compression ratio
    8. Sentence count ratio
    9. Cross-lingual flag (Language delta)
    10. Concept & Entity preservation ratio
    11. Mean sentence alignment score
    12. Maximum sentence alignment score
    
    Outputs calibrated posterior probabilities across all 7 taxonomic classes.
    """

    FEATURE_NAMES = [
        "sbert_similarity",
        "cross_encoder_score",
        "lexical_jaccard",
        "ngram_overlap_3",
        "lcs_ratio",
        "lexical_semantic_divergence",
        "length_ratio",
        "sentence_count_ratio",
        "is_cross_lingual",
        "concept_overlap_ratio",
        "sentence_align_mean",
        "sentence_align_max"
    ]

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or os.path.join(settings.MODEL_CACHE_DIR, "source_aware_classifier.joblib")
        self.sbert = get_sentence_bert_model()
        self.cross_enc = get_cross_encoder_model()
        self.classifier: Optional[Any] = None
        self.is_trained = False
        self._load_classifier()

    def _load_classifier(self):
        """Loads trained multi-class classifier if exists."""
        if os.path.exists(self.model_path):
            try:
                saved = joblib.load(self.model_path)
                self.classifier = saved["classifier"]
                self.is_trained = True
                print(f"[+] Loaded Source-Aware multi-class classifier from: {self.model_path}")
            except Exception as e:
                print(f"[!] Warning: Could not load Source-Aware model: {e}")
                self.classifier = None
                self.is_trained = False
        else:
            self.classifier = None
            self.is_trained = False

    def extract_features(
        self,
        text_1: str,
        text_2: str,
        lang_1: Optional[str] = None,
        lang_2: Optional[str] = None
    ) -> np.ndarray:
        """
        Extracts 12-dimensional academic feature vector for a text pair.
        """
        if not text_1 or not text_2:
            return np.zeros(len(self.FEATURE_NAMES), dtype=float)

        l1 = lang_1 or detect_language(text_1)
        l2 = lang_2 or detect_language(text_2)
        is_cross_lingual = 1.0 if l1 != l2 else 0.0

        # 1. Semantic similarities
        sbert_sim = float(self.sbert.compute_similarity(text_1, text_2))
        ce_score = float(self.cross_enc.predict_score(text_1, text_2))

        # 2. Lexical & character n-gram overlap
        words_1 = [w.lower() for w in re.findall(r"\b\w+\b", text_1)]
        words_2 = [w.lower() for w in re.findall(r"\b\w+\b", text_2)]
        set_1, set_2 = set(words_1), set(words_2)

        jaccard = len(set_1 & set_2) / len(set_1 | set_2) if (set_1 | set_2) else 0.0

        # Character 3-grams
        def get_char_ngrams(t: str, n: int = 3) -> set:
            clean = re.sub(r"\s+", " ", t.lower().strip())
            return {clean[i:i+n] for i in range(max(0, len(clean) - n + 1))}

        ng1 = get_char_ngrams(text_1, 3)
        ng2 = get_char_ngrams(text_2, 3)
        ngram_overlap = len(ng1 & ng2) / len(ng1 | ng2) if (ng1 | ng2) else 0.0

        # 3. Longest Common Subsequence of words
        lcs_len = self._compute_lcs_length(words_1[:80], words_2[:80])
        min_words = min(len(words_1), len(words_2))
        lcs_ratio = (lcs_len / min_words) if min_words > 0 else 0.0

        # 4. Lexical-Semantic Divergence
        # Crucial indicator: high divergence = semantic paraphrasing or cross-lingual reuse
        # low divergence with high sim = direct plagiarism; low divergence with low sim = independent
        divergence = max(0.0, sbert_sim - jaccard)

        # 5. Length & structural ratios
        len1, len2 = len(text_1), len(text_2)
        length_ratio = (min(len1, len2) / max(len1, len2)) if max(len1, len2) > 0 else 1.0

        sents_1 = split_into_sentences(text_1)
        sents_2 = split_into_sentences(text_2)
        n_s1, n_s2 = max(1, len(sents_1)), max(1, len(sents_2))
        sent_count_ratio = min(n_s1, n_s2) / max(n_s1, n_s2)

        # 6. Concept / Keyword Preservation
        concepts_1 = {w for w in words_1 if len(w) > 4}
        concepts_2 = {w for w in words_2 if len(w) > 4}
        concept_overlap = len(concepts_1 & concepts_2) / len(concepts_1 | concepts_2) if (concepts_1 | concepts_2) else 0.0

        # 7. Sentence Alignment Metrics
        align_mean, align_max = self._compute_sentence_alignments(sents_1, sents_2, self.sbert)

        features = np.array([
            sbert_sim,
            ce_score,
            jaccard,
            ngram_overlap,
            lcs_ratio,
            divergence,
            length_ratio,
            sent_count_ratio,
            is_cross_lingual,
            concept_overlap,
            align_mean,
            align_max
        ], dtype=float)

        return features

    def _compute_lcs_length(self, seq1: List[str], seq2: List[str]) -> int:
        """DP computation of LCS for word sequences (bounded to first 80 tokens)."""
        m, n = len(seq1), len(seq2)
        if m == 0 or n == 0:
            return 0
        dp = [0] * (n + 1)
        for i in range(1, m + 1):
            prev = 0
            for j in range(1, n + 1):
                temp = dp[j]
                if seq1[i - 1] == seq2[j - 1]:
                    dp[j] = prev + 1
                else:
                    dp[j] = max(dp[j], dp[j - 1])
                prev = temp
        return dp[n]

    def _compute_sentence_alignments(
        self,
        sents_1: List[str],
        sents_2: List[str],
        sbert_model: Any
    ) -> Tuple[float, float]:
        """Calculates mean and max sentence alignment scores between passages."""
        if not sents_1 or not sents_2:
            return 0.0, 0.0

        if len(sents_1) == 1 and len(sents_2) == 1:
            sim = float(sbert_model.compute_similarity(sents_1[0], sents_2[0]))
            return sim, sim

        # Compute pairwise matrix
        matrix = sbert_model.compute_passage_similarities(sents_1, sents_2)
        if matrix.size == 0:
            return 0.0, 0.0

        # Best match for each sentence in sents_1
        best_per_s1 = matrix.max(axis=1) if matrix.ndim == 2 else np.array([float(matrix)])
        align_mean = float(np.mean(best_per_s1))
        align_max = float(np.max(matrix))
        return align_mean, align_max

    def train(
        self,
        train_pairs: List[Tuple[str, str, int, Optional[str], Optional[str]]],
        val_pairs: List[Tuple[str, str, int, Optional[str], Optional[str]]],
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Trains calibrated multi-class classifier on extracted feature vectors.
        Uses Random Forest with Platt probability calibration.
        """
        target_path = save_path or self.model_path
        os.makedirs(os.path.dirname(target_path), exist_ok=True)

        print(f"[*] Extracting features for {len(train_pairs)} training pairs...")
        X_train = np.array([self.extract_features(p[0], p[1], p[3], p[4]) for p in train_pairs])
        y_train = np.array([p[2] for p in train_pairs], dtype=int)

        print(f"[*] Extracting features for {len(val_pairs)} validation pairs...")
        X_val = np.array([self.extract_features(p[0], p[1], p[3], p[4]) for p in val_pairs])
        y_val = np.array([p[2] for p in val_pairs], dtype=int)

        base_rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=6,
            min_samples_split=3,
            random_state=42,
            class_weight="balanced"
        )
        base_rf.fit(X_train, y_train)

        # Calibrate classifier probabilities using cross-validation
        calibrated_clf = CalibratedClassifierCV(estimator=base_rf, method="sigmoid", cv=3)
        calibrated_clf.fit(X_train, y_train)

        self.classifier = calibrated_clf
        self.is_trained = True

        # Validation evaluation
        val_preds = calibrated_clf.predict(X_val)
        val_acc = accuracy_score(y_val, val_preds)
        _, _, val_macro_f1, _ = precision_recall_fscore_support(y_val, val_preds, average="macro", zero_division=0)

        # Feature importances from base estimator
        importances = dict(zip(self.FEATURE_NAMES, [round(float(v), 4) for v in base_rf.feature_importances_]))

        save_dict = {
            "classifier": calibrated_clf,
            "feature_names": self.FEATURE_NAMES,
            "classes": CLASS_NAMES,
            "val_accuracy": round(float(val_acc), 4),
            "val_macro_f1": round(float(val_macro_f1), 4),
            "feature_importances": importances
        }
        joblib.dump(save_dict, target_path)
        print(f"[+] Saved Source-Aware classifier to: {target_path}")

        return {
            "validation_accuracy": round(float(val_acc), 4),
            "validation_macro_f1": round(float(val_macro_f1), 4),
            "feature_importances": importances
        }

    # Sensitivity level → confidence threshold override
    SENSITIVITY_THRESHOLDS = {
        "tolerant": 0.30,   # harder to flag; needs higher confidence to avoid false positives
        "standard": 0.40,   # default
        "strict":   0.50,   # flags more aggressively
    }

    def predict(
        self,
        text_1: str,
        text_2: str,
        lang_1: Optional[str] = None,
        lang_2: Optional[str] = None,
        sensitivity: str = "standard"
    ) -> Dict[str, Any]:
        """
        Inference: Predicts 7-class relationship, calibrated probabilities,
        entropy uncertainty, and 3-way decision outcome.
        """
        features = self.extract_features(text_1, text_2, lang_1, lang_2)
        feature_dict = dict(zip(self.FEATURE_NAMES, [round(float(v), 4) for v in features]))

        is_cross = bool(features[8] > 0.5)

        if self.is_trained and self.classifier is not None:
            raw_probs = self.classifier.predict_proba([features])[0]
            # Ensure 7 classes are mapped
            classes = self.classifier.classes_
            probs_full = np.zeros(7, dtype=float)
            for c_idx, p in zip(classes, raw_probs):
                if 0 <= c_idx < 7:
                    probs_full[c_idx] = float(p)
        else:
            # Deterministic heuristic fallback using source-aware feature geometry
            probs_full = self._heuristic_feature_probabilities(features)

        # Cross-lingual paraphrase (class 5) is only valid when the two texts have different primary languages
        if not is_cross:
            probs_full[5] = 0.0

        # Normalize posterior probabilities across valid classes
        if np.sum(probs_full) > 0:
            probs_full = probs_full / np.sum(probs_full)
        else:
            probs_full[0] = 1.0

        pred_label = int(np.argmax(probs_full))
        confidence = float(np.max(probs_full))

        # Sort probabilities to compute margin
        sorted_probs = np.sort(probs_full)[::-1]
        top1, top2 = sorted_probs[0], sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        margin = float(top1 - top2)

        # Normalized Shannon entropy as uncertainty metric (H / log2(7))
        valid_p = probs_full[probs_full > 1e-7]
        entropy = float(-np.sum(valid_p * np.log2(valid_p)))
        norm_entropy = float(min(1.0, entropy / np.log2(7.0)))

        # 3-Way Decision Outcome (sensitivity-aware)
        conf_threshold = self.SENSITIVITY_THRESHOLDS.get(sensitivity, 0.40)
        if confidence < conf_threshold or margin < 0.12 or norm_entropy > 0.82:
            decision = DECISION_UNCERTAIN_REVIEW
        elif pred_label in [0, 1]:
            decision = DECISION_LIKELY_INDEPENDENT
        else:
            decision = DECISION_POTENTIAL_REUSE

        probabilities_dict = {
            CLASS_NAMES[i]: round(float(probs_full[i]), 4)
            for i in range(7)
        }

        return {
            "predicted_label": pred_label,
            "predicted_relationship": CLASS_NAMES[pred_label],
            "decision": decision,
            "confidence": round(confidence, 4),
            "uncertainty": round(norm_entropy, 4),
            "margin": round(margin, 4),
            "class_probabilities": probabilities_dict,
            "features": feature_dict,
            "is_cross_lingual": bool(features[8] > 0.5)
        }

    def _heuristic_feature_probabilities(self, feat: np.ndarray) -> np.ndarray:
        """
        Deterministic, rule-calibrated fallback when trained classifier artifact is absent.
        Leverages empirical feature thresholds.
        """
        sbert_sim = feat[0]
        ce_score = feat[1]
        jaccard = feat[2]
        divergence = feat[5]
        length_ratio = feat[6]
        is_cross = feat[8]
        concept_overlap = feat[9]
        align_mean = feat[10]

        probs = np.zeros(7, dtype=float)

        if is_cross > 0.5 and sbert_sim > 0.60:
            probs[5] = 0.85
            probs[1] = 0.10
            probs[0] = 0.05
        elif jaccard >= 0.65 and sbert_sim >= 0.80:
            probs[2] = 0.88  # Direct plagiarism
            probs[3] = 0.08
            probs[1] = 0.04
        elif length_ratio < 0.55 and sbert_sim >= 0.70:
            probs[6] = 0.80  # Summarized or structurally modified
            probs[3] = 0.15
            probs[1] = 0.05
        elif sbert_sim >= 0.72 and divergence >= 0.45:
            # High semantic similarity but very low lexical overlap
            # Distinguishes AI-generated paraphrase vs Human paraphrase
            if jaccard < 0.20:
                probs[4] = 0.72  # AI-generated paraphrase
                probs[3] = 0.18
                probs[1] = 0.10
            else:
                probs[3] = 0.70  # Human paraphrase
                probs[4] = 0.20
                probs[1] = 0.10
        elif sbert_sim >= 0.42 or concept_overlap >= 0.25:
            # Same topic but independently written!
            probs[1] = 0.76
            probs[0] = 0.15
            probs[3] = 0.09
        else:
            probs[0] = 0.85  # Independent writing
            probs[1] = 0.12
            probs[3] = 0.03

        return probs / np.sum(probs)

def get_source_aware_model() -> SourceAwareModel:
    global _SOURCE_AWARE_INSTANCE
    if _SOURCE_AWARE_INSTANCE is None:
        _SOURCE_AWARE_INSTANCE = SourceAwareModel()
    return _SOURCE_AWARE_INSTANCE

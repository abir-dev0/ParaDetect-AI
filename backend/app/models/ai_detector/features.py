import re
import math
import numpy as np
from typing import List, Dict, Any, Optional

EN_LLM_MARKERS = [
    "furthermore", "consequently", "moreover", "delve", "crucial",
    "multifaceted", "paramount", "in summary", "pivotal", "underscores",
    "it is important to note", "plays a crucial role", "in conclusion",
    "on the other hand", "testament to", "foster", "intricate", "shed light on"
]

FR_LLM_MARKERS = [
    "par ailleurs", "en outre", "il convient de noter", "en conclusion",
    "force est de constater", "néanmoins", "cependant", "à cet égard",
    "il est important de souligner", "en résumé", "ainsi", "toutefois",
    "il importe de", "dans ce contexte", "il y a lieu de", "joue un rôle crucial",
    "au sein de", "dans cette optique", "d'une part", "d'autre part"
]

FEATURE_NAMES = [
    "burstiness",
    "mean_sentence_length",
    "std_sentence_length",
    "word_count_log",
    "mean_word_length",
    "std_word_length",
    "type_token_ratio",
    "hapax_legomena_ratio",
    "repetition_index",
    "comma_frequency",
    "semicolon_frequency",
    "colon_frequency",
    "hyphen_frequency",
    "parenthesis_frequency",
    "fr_connector_freq",
    "en_connector_freq",
    "total_connector_per_sentence",
    "shannon_entropy"
]

def extract_stylometric_features(text: str) -> np.ndarray:
    """
    Extracts an 18-dimensional vector of linguistic, statistical,
    and stylometric features from a raw text passage.
    """
    cleaned = text.strip()
    words = re.findall(r"\b\w+\b", cleaned.lower())
    n_words = len(words)
    if n_words == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=float)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    n_sents = max(1, len(sentences))
    sent_lengths = [len(re.findall(r"\b\w+\b", s)) for s in sentences]
    if len(sent_lengths) > 1:
        mean_sent_len = float(np.mean(sent_lengths))
        std_sent_len = float(np.std(sent_lengths))
        burstiness = float(std_sent_len / max(1.0, mean_sent_len))
    else:
        mean_sent_len = float(n_words)
        std_sent_len = 0.0
        burstiness = 0.50

    word_lens = [len(w) for w in words]
    mean_word_len = float(np.mean(word_lens))
    std_word_len = float(np.std(word_lens))

    unique_words = set(words)
    ttr = len(unique_words) / float(n_words)
    
    # Word frequency map
    freq: Dict[str, int] = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    
    hapax_count = sum(1 for w, c in freq.items() if c == 1)
    hapax_ratio = hapax_count / float(n_words)
    repetition_index = 1.0 - ttr

    # Punctuation frequencies relative to word count
    comma_freq = cleaned.count(",") / float(n_words)
    semicolon_freq = cleaned.count(";") / float(n_words)
    colon_freq = cleaned.count(":") / float(n_words)
    hyphen_freq = (cleaned.count("-") + cleaned.count("—") + cleaned.count("–")) / float(n_words)
    parenthesis_freq = (cleaned.count("(") + cleaned.count(")")) / float(n_words)

    # Connector counts
    text_lower = cleaned.lower()
    fr_connectors = sum(
        1 for m in FR_LLM_MARKERS 
        if (" " in m and m in text_lower) or (re.search(rf"\b{re.escape(m)}\b", text_lower))
    )
    en_connectors = sum(
        1 for m in EN_LLM_MARKERS 
        if (" " in m and m in text_lower) or (re.search(rf"\b{re.escape(m)}\b", text_lower))
    )
    total_connectors = fr_connectors + en_connectors
    fr_conn_freq = fr_connectors / float(n_words)
    en_conn_freq = en_connectors / float(n_words)
    conn_per_sent = total_connectors / float(n_sents)

    # Shannon Entropy of token distribution
    entropy = 0.0
    for count in freq.values():
        p = count / float(n_words)
        entropy -= p * math.log2(p)

    features = [
        burstiness,
        mean_sent_len,
        std_sent_len,
        float(math.log1p(n_words)),
        mean_word_len,
        std_word_len,
        ttr,
        hapax_ratio,
        repetition_index,
        comma_freq,
        semicolon_freq,
        colon_freq,
        hyphen_freq,
        parenthesis_freq,
        fr_conn_freq,
        en_conn_freq,
        conn_per_sent,
        entropy
    ]
    return np.array(features, dtype=float)

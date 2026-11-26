import pytest
from app.utils.text_processor import (
    clean_text,
    detect_language,
    split_into_sentences,
    generate_sliding_window_passages,
    LANG_EN,
    LANG_FR,
    LANG_AR
)

def test_clean_text():
    raw = "   This   is   a    messy \n\n text.   "
    assert clean_text(raw) == "This is a messy text."

def test_detect_language():
    en_sample = "Deep neural networks learn representations of data with multiple levels of abstraction."
    fr_sample = "L'apprentissage automatique et les réseaux de neurones transforment la recherche scientifique."
    ar_sample = "يعتبر التعلم العميق أحد فروع الذكاء الاصطناعي الحديثة."

    assert detect_language(en_sample) == LANG_EN
    assert detect_language(fr_sample) == LANG_FR
    assert detect_language(ar_sample) == LANG_AR

def test_split_into_sentences():
    text = "First sentence here. Second sentence follows! Is this the third? Yes, it is."
    sentences = split_into_sentences(text)
    assert len(sentences) == 4
    assert sentences[0] == "First sentence here."

def test_generate_sliding_window_passages():
    sentences = [f"Sentence {i}." for i in range(1, 9)]
    passages = generate_sliding_window_passages(sentences, window_size=4, overlap=1)
    assert len(passages) >= 2
    # First passage should contain sentence 1 to 4
    assert "Sentence 1." in passages[0]
    assert "Sentence 4." in passages[0]

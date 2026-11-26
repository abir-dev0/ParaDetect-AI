import pytest
from app.api.endpoints.ai_detection_api import analyze_ai_generated_text, AIDetectionRequest

def test_ai_detection_french_formulaic_text():
    text = (
        "En outre, il convient de noter que l'intégration des technologies émergentes joue un rôle crucial. "
        "Par ailleurs, force est de constater que ces avancées permettent d'optimiser l'ensemble des processus. "
        "En conclusion, il est important de souligner que cette dynamique novatrice façonne durablement l'avenir."
    )
    req = AIDetectionRequest(text=text)
    resp = analyze_ai_generated_text(req)
    
    assert resp.word_count > 10
    assert resp.sentence_count >= 3
    assert resp.confidence_score > 0.60
    assert "Motifs stylistiques" in resp.verdict
    assert len(resp.linguistic_cues) > 0
    assert "Avis scientifique" in resp.disclaimer

def test_ai_detection_natural_human_text():
    text = (
        "Hier soir j'ai regardé les étoiles depuis mon balcon. C'était calme. "
        "Soudain, une chauve-souris a frôlé le store, me faisant sursauter de surprise ! "
        "J'ai ensuite bu un thé à la menthe avant d'aller me coucher tranquillement."
    )
    req = AIDetectionRequest(text=text)
    resp = analyze_ai_generated_text(req)
    
    assert resp.word_count > 10
    assert resp.confidence_score < 0.60
    assert "Avis scientifique" in resp.disclaimer

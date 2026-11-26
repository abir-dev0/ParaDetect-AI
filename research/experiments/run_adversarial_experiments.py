import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

# Ensure backend app is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.services.dataset_manager import DatasetManager
from app.services.adversarial_engine import AdversarialParaphraseEngine
from app.models.tfidf_baseline import get_tfidf_model
from app.models.sentence_bert import get_sentence_bert_model
from app.models.cross_encoder import get_cross_encoder_model
from app.models.source_aware import get_source_aware_model

def main():
    manager = DatasetManager()
    test_items = manager.load_jsonl(os.path.join(manager.custom_dir, "test.jsonl"))

    # Select reuse pairs (classes 2-6) to test evasion attack degradation
    reuse_pairs = [it for it in test_items if it.label >= 2]
    print(f"[*] Testing adversarial robustness on {len(reuse_pairs)} positive plagiarism pairs...")

    engine = AdversarialParaphraseEngine(seed=42)
    tfidf = get_tfidf_model()
    sbert = get_sentence_bert_model()
    cross_enc = get_cross_encoder_model()
    sa_model = get_source_aware_model()

    attacks = [
        "baseline_clean",
        "synonym_replacement",
        "sentence_restructuring",
        "word_reordering",
        "active_passive",
        "back_translation",
        "ai_generated_rewrite",
        "summarization"
    ]

    results = {
        attack: {
            "tfidf_recall": 0.0,
            "sbert_recall": 0.0,
            "cross_encoder_recall": 0.0,
            "source_aware_recall": 0.0,
            "average_similarity_drop": 0.0
        }
        for attack in attacks
    }

    n_pairs = len(reuse_pairs)

    for attack in attacks:
        tf_detected = 0
        sb_detected = 0
        ce_detected = 0
        sa_detected = 0
        sim_drops = []

        for item in reuse_pairs:
            t1 = item.text_1
            t2 = item.text_2

            if attack == "synonym_replacement":
                t2_mod = engine.apply_synonym_replacement(t2)
            elif attack == "sentence_restructuring":
                t2_mod = engine.apply_sentence_restructuring(t2)
            elif attack == "word_reordering":
                t2_mod = engine.apply_word_reordering(t2)
            elif attack == "active_passive":
                t2_mod = engine.apply_active_passive_transformation(t2)
            elif attack == "back_translation":
                t2_mod = engine.apply_back_translation_simulation(t2)
            elif attack == "ai_generated_rewrite":
                t2_mod = engine.apply_ai_prompt_rewrite(t2)
            elif attack == "summarization":
                t2_mod = engine.apply_text_summarization(t2)
            else:
                t2_mod = t2

            # 1. TF-IDF
            tf_pred = tfidf.predict_pair(t1, t2_mod)
            if tf_pred["is_flagged"]:
                tf_detected += 1

            # 2. S-BERT
            sb_pred = sbert.predict_pair(t1, t2_mod)
            if sb_pred["is_flagged"]:
                sb_detected += 1

            # 3. Cross-Encoder
            ce_score = cross_enc.predict_score(t1, t2_mod)
            if ce_score >= cross_enc.threshold:
                ce_detected += 1

            # 4. Source-Aware Framework
            sa_pred = sa_model.predict(t1, t2_mod)
            if sa_pred["decision"] != "Likely independent":
                sa_detected += 1

            orig_sim = sbert.compute_similarity(t1, t2)
            mod_sim = sbert.compute_similarity(t1, t2_mod)
            sim_drops.append(orig_sim - mod_sim)

        results[attack]["tfidf_recall"] = round(tf_detected / n_pairs, 3)
        results[attack]["sbert_recall"] = round(sb_detected / n_pairs, 3)
        results[attack]["cross_encoder_recall"] = round(ce_detected / n_pairs, 3)
        results[attack]["source_aware_recall"] = round(sa_detected / n_pairs, 3)
        results[attack]["average_similarity_drop"] = round(float(np.mean(sim_drops)), 3)

    print("\n[+] Adversarial Paraphrase Attack Results:")
    print(json.dumps(results, indent=2))

    # Save results
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    figures_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    report_path = os.path.join(results_dir, "adversarial_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[+] Saved adversarial evaluation report to: {report_path}")

    # Plot Robustness Drop
    attack_labels = [
        "Clean Baseline",
        "Synonym Repl.",
        "Restructuring",
        "Word Swap",
        "Passive Voice",
        "Back-Transl.",
        "AI Rewrite",
        "Summarization"
    ]
    tf_recs = [results[a]["tfidf_recall"] for a in attacks]
    sb_recs = [results[a]["sbert_recall"] for a in attacks]
    ce_recs = [results[a]["cross_encoder_recall"] for a in attacks]
    sa_recs = [results[a]["source_aware_recall"] for a in attacks]

    x = np.arange(len(attack_labels))
    width = 0.20

    plt.figure(figsize=(12, 6))
    plt.bar(x - 1.5 * width, tf_recs, width, label="TF-IDF Baseline", color="#94a3b8")
    plt.bar(x - 0.5 * width, sb_recs, width, label="Sentence-BERT", color="#3b82f6")
    plt.bar(x + 0.5 * width, ce_recs, width, label="Cross-Encoder", color="#8b5cf6")
    plt.bar(x + 1.5 * width, sa_recs, width, label="Source-Aware (Ours)", color="#10b981")

    plt.ylabel("Plagiarism Detection Recall [0.0 - 1.0]", fontsize=11, fontweight="bold")
    plt.title("Model Robustness Under Adversarial Paraphrase Attacks (N=12)", fontsize=13, fontweight="bold")
    plt.xticks(x, attack_labels, rotation=25, ha="right", fontsize=9)
    plt.ylim([0.0, 1.15])
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()

    fig_path = os.path.join(figures_dir, "adversarial_robustness_drop.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[+] Saved adversarial robustness figure to: {fig_path}")

if __name__ == "__main__":
    main()

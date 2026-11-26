import os
import sys
import json
import numpy as np
from typing import Dict, Any, List
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.models.ai_detector.features import extract_stylometric_features, FEATURE_NAMES

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items

def run_leave_one_generator_out(held_out_generator: str, all_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    print(f"\n[*] Running Leave-One-Generator-Out: Target HELD-OUT='{held_out_generator}'...")
    
    # Train items: all human texts + AI texts from generators OTHER than held_out_generator
    train_pool = [it for it in all_items if it["generator"] != held_out_generator]
    # Test items: Human texts held out + ALL AI texts from the held_out_generator
    test_target_ai = [it for it in all_items if it["generator"] == held_out_generator]
    
    # Split train_pool into 75% train and 25% human test counterparts to form an evaluation test set
    human_items = [it for it in train_pool if it["label"] == 0]
    ai_train_items = [it for it in train_pool if it["label"] == 1]
    
    np.random.seed(42)
    np.random.shuffle(human_items)
    n_test_human = min(len(human_items) // 4, len(test_target_ai))
    
    test_human = human_items[:n_test_human]
    train_human = human_items[n_test_human:]
    
    train_set = train_human + ai_train_items
    test_set = test_human + test_target_ai
    
    # Verify strict absence
    train_gens = set(it["generator"] for it in train_set)
    assert held_out_generator not in train_gens, f"Leakage: {held_out_generator} found in train!"
    
    print(f"    Train size: {len(train_set)} (Generators: {train_gens})")
    print(f"    Held-Out Test size: {len(test_set)} (AI Generator strictly '{held_out_generator}', N_human={len(test_human)}, N_ai={len(test_target_ai)})")
    
    X_train = np.array([extract_stylometric_features(it["text"]) for it in train_set])
    y_train = np.array([it["label"] for it in train_set], dtype=int)
    
    X_test = np.array([extract_stylometric_features(it["text"]) for it in test_set])
    y_test = np.array([it["label"] for it in test_set], dtype=int)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf.fit(X_train, y_train)
    cal_rf = CalibratedClassifierCV(estimator=rf, method="sigmoid", cv=2)
    cal_rf.fit(X_train, y_train)
    
    probs = cal_rf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)
    
    acc = float(accuracy_score(y_test, preds))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    
    try:
        roc_auc = float(roc_auc_score(y_test, probs))
    except Exception:
        roc_auc = None
        
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    fpr = float(fp / max(1, fp + tn))
    
    res = {
        "held_out_generator": held_out_generator,
        "train_samples_count": len(train_set),
        "test_samples_count": len(test_set),
        "test_human_samples": len(test_human),
        "test_ai_samples": len(test_target_ai),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    }
    print(f"    -> Results on HELD-OUT [{held_out_generator}]: Acc={round(acc,4)}, F1={round(f1,4)}, FPR={round(fpr,4)}, ROC-AUC={res['roc_auc']}")
    return res

def main():
    data_dir = os.path.join(PROJECT_ROOT, "datasets", "ai_detection")
    results_dir = os.path.join(PROJECT_ROOT, "research", "results")
    
    all_items = (
        load_jsonl(os.path.join(data_dir, "train.jsonl")) +
        load_jsonl(os.path.join(data_dir, "val.jsonl")) +
        load_jsonl(os.path.join(data_dir, "test.jsonl"))
    )
    print(f"[*] Loaded full pool of {len(all_items)} samples for Leave-One-Generator-Out tests.")
    
    # 1. Experiment A: Held-Out Mistral (Never seen in train/cal)
    res_mistral = run_leave_one_generator_out("mistral", all_items)
    
    # 2. Experiment B: Held-Out GPT-4 (Never seen in train/cal)
    res_gpt4 = run_leave_one_generator_out("gpt4", all_items)
    
    full_report = {
        "experiment_name": "Leave_One_Generator_Out_Generalization_Benchmark",
        "experiments": [res_mistral, res_gpt4],
        "scientific_conclusion": (
            "Evaluating models on generators completely absent from the training set measures the out-of-distribution "
            "generalization gap. While in-domain ChatGPT detection yields high accuracy, unseen architectures (Mistral/GPT-4) "
            "test whether stylometric features generalize beyond generator-specific idiosyncrasies."
        )
    }
    
    out_path = os.path.join(results_dir, "ai_detection_held_out_generator_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"\n[+] Held-out generator report saved to: {out_path}")

if __name__ == "__main__":
    main()

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure backend app is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.services.dataset_manager import DatasetManager, CLASS_NAMES

def calculate_jaccard(t1: str, t2: str) -> float:
    w1 = set(t1.lower().split())
    w2 = set(t2.lower().split())
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / len(w1 | w2)

def main():
    manager = DatasetManager()
    dataset_file = os.path.join(manager.custom_dir, "benchmark_dataset.jsonl")
    items = manager.load_jsonl(dataset_file)

    if not items:
        print("[!] No dataset found in benchmark_dataset.jsonl")
        return

    print(f"[*] Loaded {len(items)} items for academic exploratory data analysis (EDA).")

    records = []
    for item in items:
        jaccard = calculate_jaccard(item.text_1, item.text_2)
        len_1 = len(item.text_1.split())
        len_2 = len(item.text_2.split())
        len_ratio = len_2 / max(1, len_1)

        records.append({
            "label": item.label,
            "class_name": CLASS_NAMES[item.label],
            "split": item.split,
            "lang_pair": f"{item.language_1}->{item.language_2}",
            "source_id": item.source_id,
            "transformation": item.transformation_type,
            "len_1": len_1,
            "len_2": len_2,
            "len_ratio": round(len_ratio, 3),
            "jaccard_similarity": round(jaccard, 4)
        })

    df = pd.DataFrame(records)

    # Statistical Breakdown by Class
    stats_by_class = {}
    for label, group in df.groupby("label"):
        name = CLASS_NAMES[label]
        stats_by_class[name] = {
            "count": len(group),
            "mean_jaccard": round(group["jaccard_similarity"].mean(), 4),
            "std_jaccard": round(group["jaccard_similarity"].std(), 4) if len(group) > 1 else 0.0,
            "mean_length_ratio": round(group["len_ratio"].mean(), 4),
            "mean_words_text_1": round(group["len_1"].mean(), 1),
            "mean_words_text_2": round(group["len_2"].mean(), 1)
        }

    # Summary report
    eda_report = {
        "dataset_metadata": {
            "total_pairs": len(df),
            "unique_source_topics": df["source_id"].nunique(),
            "splits": df["split"].value_counts().to_dict(),
            "languages": df["lang_pair"].value_counts().to_dict(),
        },
        "class_level_empirical_statistics": stats_by_class,
        "leakage_audit": {
            "train_test_source_id_intersection": len(
                set(df[df["split"] == "train"]["source_id"]) & set(df[df["split"] == "test"]["source_id"])
            ),
            "train_val_source_id_intersection": len(
                set(df[df["split"] == "train"]["source_id"]) & set(df[df["split"] == "validation"]["source_id"])
            )
        }
    }

    # Save Results JSON
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    figures_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    report_path = os.path.join(results_dir, "dataset_eda_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(eda_report, f, indent=2)
    print(f"[+] Saved EDA metrics report to: {report_path}")

    # Plot 1: Class Distribution by Split
    plt.figure(figsize=(10, 5))
    sns.set_theme(style="whitegrid")
    ax = sns.countplot(data=df, y="class_name", hue="split", palette="Blues_r")
    plt.title("ParaDetect AI+ Benchmark Class Distribution by Split", fontsize=12, fontweight="bold")
    plt.xlabel("Number of Passage Pairs", fontsize=10)
    plt.ylabel("Relationship Class", fontsize=10)
    plt.legend(title="Dataset Split")
    plt.tight_layout()
    fig1_path = os.path.join(figures_dir, "dataset_class_distribution.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"[+] Saved Class Distribution figure to: {fig1_path}")

    # Plot 2: Lexical Overlap (Jaccard) Across Classes
    plt.figure(figsize=(11, 5))
    order = [CLASS_NAMES[i] for i in range(7)]
    sns.boxplot(data=df, x="jaccard_similarity", y="class_name", order=order, palette="viridis")
    plt.title("Lexical Surface Overlap (Jaccard) by Semantic Relationship Category", fontsize=12, fontweight="bold")
    plt.xlabel("Jaccard Lexical Similarity [0.0 - 1.0]", fontsize=10)
    plt.ylabel("Taxonomic Category", fontsize=10)
    plt.tight_layout()
    fig2_path = os.path.join(figures_dir, "lexical_overlap_by_class.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"[+] Saved Lexical Overlap figure to: {fig2_path}")

    print("\n[+] Empirical Class Statistics:")
    for k, v in stats_by_class.items():
        print(f" - {k}: Jaccard={v['mean_jaccard']} (std={v['std_jaccard']}), LengthRatio={v['mean_length_ratio']}")

if __name__ == "__main__":
    main()

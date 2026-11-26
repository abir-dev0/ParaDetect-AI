import json
import os
import hashlib
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from sklearn.model_selection import GroupShuffleSplit
import pandas as pd

# 7-Class Taxonomic Label Definitions
CLASS_NAMES = {
    0: "Independent writing",
    1: "Same topic but independently written",
    2: "Direct plagiarism",
    3: "Human paraphrase",
    4: "AI-generated paraphrase",
    5: "Cross-lingual paraphrase",
    6: "Summarized or structurally modified source"
}

@dataclass
class DatasetItem:
    text_1: str
    text_2: str
    label: int
    language_1: str
    language_2: str
    transformation_type: str
    source_id: str
    split: str = "train"
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if not self.metadata:
            d["metadata"] = {}
        return d

    def pair_hash(self) -> str:
        """Normalized hash to detect and prevent duplicate pairs."""
        norm_1 = " ".join(self.text_1.lower().split())
        norm_2 = " ".join(self.text_2.lower().split())
        return hashlib.sha256(f"{norm_1}|||{norm_2}".encode("utf-8")).hexdigest()

class DatasetManager:
    """
    Manages dataset loading, validation, leakage-free group splitting,
    and deduplication across academic paraphrase and plagiarism corpora.
    """

    def __init__(self, base_dir: Optional[str] = None):
        if base_dir is None:
            # Default to <project_root>/datasets
            self.base_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                "datasets"
            )
        else:
            self.base_dir = base_dir

        self.raw_dir = os.path.join(self.base_dir, "raw")
        self.processed_dir = os.path.join(self.base_dir, "processed")
        self.custom_dir = os.path.join(self.base_dir, "custom")

        for d in [self.raw_dir, self.processed_dir, self.custom_dir]:
            os.makedirs(d, exist_ok=True)

    def validate_item(self, item: DatasetItem) -> bool:
        """Ensure item complies with required format and constraints."""
        if not item.text_1 or not item.text_2:
            return False
        if len(item.text_1.strip()) < 10 or len(item.text_2.strip()) < 10:
            return False
        if item.label not in CLASS_NAMES:
            return False
        if item.language_1 not in ["en", "fr", "ar", "es", "de"]:
            return False
        if item.language_2 not in ["en", "fr", "ar", "es", "de"]:
            return False
        if not item.source_id:
            return False
        return True

    def deduplicate(self, items: List[DatasetItem]) -> List[DatasetItem]:
        """Filters out duplicate pairs using deterministic pair hashes."""
        seen_hashes: Set[str] = set()
        unique_items: List[DatasetItem] = []
        for item in items:
            h = item.pair_hash()
            if h not in seen_hashes:
                seen_hashes.add(h)
                unique_items.append(item)
        return unique_items

    def split_by_source_leakage_free(
        self,
        items: List[DatasetItem],
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_state: int = 42
    ) -> Tuple[List[DatasetItem], List[DatasetItem], List[DatasetItem]]:
        """
        Splits dataset by `source_id` using GroupShuffleSplit.
        GUARANTEES that no source document or topic appears in both train and test splits,
        preventing experimental data leakage.
        """
        assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"

        groups = [item.source_id for item in items]
        df_indices = list(range(len(items)))

        # First split: Train vs (Val + Test)
        temp_ratio = val_ratio + test_ratio
        gss_1 = GroupShuffleSplit(n_splits=1, test_size=temp_ratio, random_state=random_state)
        train_idx, temp_idx = next(gss_1.split(df_indices, groups=groups))

        temp_items = [items[i] for i in temp_idx]
        temp_groups = [groups[i] for i in temp_idx]
        temp_indices = list(range(len(temp_items)))

        # Second split: Val vs Test
        val_share = val_ratio / temp_ratio
        gss_2 = GroupShuffleSplit(n_splits=1, test_size=(1.0 - val_share), random_state=random_state)
        val_sub_idx, test_sub_idx = next(gss_2.split(temp_indices, groups=temp_groups))

        train_items = [items[i] for i in train_idx]
        val_items = [temp_items[i] for i in val_sub_idx]
        test_items = [temp_items[i] for i in test_sub_idx]

        for item in train_items:
            item.split = "train"
        for item in val_items:
            item.split = "validation"
        for item in test_items:
            item.split = "test"

        return train_items, val_items, test_items

    def save_jsonl(self, items: List[DatasetItem], filepath: str):
        """Save dataset items to a newline-delimited JSONL file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    def load_jsonl(self, filepath: str) -> List[DatasetItem]:
        """Load dataset items from a JSONL file."""
        if not os.path.exists(filepath):
            return []
        items = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                items.append(DatasetItem(
                    text_1=d["text_1"],
                    text_2=d["text_2"],
                    label=int(d["label"]),
                    language_1=d.get("language_1", "en"),
                    language_2=d.get("language_2", "en"),
                    transformation_type=d.get("transformation_type", "unknown"),
                    source_id=d.get("source_id", "src_unknown"),
                    split=d.get("split", "train"),
                    metadata=d.get("metadata", {})
                ))
        return items

    def compute_summary_statistics(self, items: List[DatasetItem]) -> Dict[str, Any]:
        """Computes academic statistical breakdown of the dataset."""
        if not items:
            return {"total_count": 0}

        df = pd.DataFrame([item.to_dict() for item in items])
        class_dist = df["label"].value_counts().to_dict()
        class_named = {CLASS_NAMES.get(k, f"Class {k}"): v for k, v in class_dist.items()}
        split_dist = df["split"].value_counts().to_dict()
        lang_dist = df.groupby(["language_1", "language_2"]).size().to_dict()
        lang_named = {f"{k[0]}->{k[1]}": v for k, v in lang_dist.items()}
        unique_sources = df["source_id"].nunique()

        # Check leakage
        train_sources = set(df[df["split"] == "train"]["source_id"])
        test_sources = set(df[df["split"] == "test"]["source_id"])
        val_sources = set(df[df["split"] == "validation"]["source_id"])
        leakage_train_test = len(train_sources.intersection(test_sources))
        leakage_train_val = len(train_sources.intersection(val_sources))

        return {
            "total_pairs": len(items),
            "unique_source_topics": unique_sources,
            "splits": split_dist,
            "class_distribution": class_named,
            "language_distribution": lang_named,
            "leakage_verification": {
                "train_test_source_overlap": leakage_train_test,
                "train_val_source_overlap": leakage_train_val,
                "is_leakage_free": (leakage_train_test == 0 and leakage_train_val == 0)
            }
        }

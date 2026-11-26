import os
import csv
import json
import urllib.request
import tarfile
import zipfile
from typing import List, Dict, Any, Optional
from app.services.dataset_manager import DatasetManager, DatasetItem

class PublicDatasetsConnector:
    """
    Connectors for canonical academic NLP paraphrase benchmarks:
    - STS Benchmark (Semantic Textual Similarity)
    - PAWS (Paraphrase Adversaries from Word Scrambling)
    - MRPC (Microsoft Research Paraphrase Corpus)
    """

    def __init__(self, dataset_manager: Optional[DatasetManager] = None):
        self.manager = dataset_manager or DatasetManager()

    def get_public_datasets_info(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "sts_benchmark",
                "name": "Semantic Textual Similarity Benchmark (STS-B)",
                "domain": "News, Forums, Image Captions",
                "original_task": "Continuous similarity scoring (0.0 to 5.0)",
                "adapted_classes": "Class 0 (<1.5), Class 1 (1.5-3.0), Class 3 (3.0-4.5), Class 2 (>4.5)",
                "languages": ["en"],
                "url": "http://ixa2.si.ehu.es/stswiki/images/4/48/Stsbenchmark.tar.gz",
                "status": "Connector ready"
            },
            {
                "id": "paws",
                "name": "PAWS (Paraphrase Adversaries from Word Scrambling)",
                "domain": "Wikipedia, Quora Question Pairs",
                "original_task": "High lexical overlap with differing semantics",
                "adapted_classes": "Class 1 (High overlap, different meaning) vs Class 3 (True paraphrase)",
                "languages": ["en", "fr (PAWS-X)"],
                "url": "https://storage.googleapis.com/paws/english/paws_wiki_labeled_final.tar.gz",
                "status": "Connector ready"
            },
            {
                "id": "mrpc",
                "name": "Microsoft Research Paraphrase Corpus (MRPC)",
                "domain": "News sources",
                "original_task": "Binary paraphrase classification",
                "adapted_classes": "Class 3 (Paraphrase) and Class 1 (Same news event, independent phrasing)",
                "languages": ["en"],
                "url": "https://raw.githubusercontent.com/wasiahmad/paraphrase_identification/master/dataset/msr-paraphrase-corpus/",
                "status": "Connector ready"
            }
        ]

    def convert_stsb_tsv_to_canonical(self, tsv_path: str, split_name: str = "train") -> List[DatasetItem]:
        """
        Parses STS Benchmark TSV and maps continuous 0-5 scores to discrete taxonomy.
        """
        if not os.path.exists(tsv_path):
            return []

        items = []
        with open(tsv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            for idx, row in enumerate(reader):
                if len(row) < 7:
                    continue
                try:
                    score = float(row[4])
                    s1 = row[5].strip()
                    s2 = row[6].strip()

                    # Map STS score to research taxonomy:
                    if score < 1.5:
                        label = 0
                        trans_type = "independent"
                    elif score < 3.0:
                        label = 1
                        trans_type = "same_topic_independent"
                    elif score < 4.4:
                        label = 3
                        trans_type = "human_paraphrase"
                    else:
                        label = 2
                        trans_type = "direct_plagiarism"

                    items.append(DatasetItem(
                        text_1=s1,
                        text_2=s2,
                        label=label,
                        language_1="en",
                        language_2="en",
                        transformation_type=trans_type,
                        source_id=f"stsb_{split_name}_{idx // 10}",
                        split=split_name,
                        metadata={"original_stsb_score": score, "genre": row[1]}
                    ))
                except Exception:
                    continue
        return items

    def convert_paws_tsv_to_canonical(self, tsv_path: str, split_name: str = "train") -> List[DatasetItem]:
        """
        Parses PAWS TSV:
        Label 0 in PAWS is lexical overlap but non-paraphrase -> maps to Class 1 (Same topic independent).
        Label 1 in PAWS is true paraphrase with high overlap -> maps to Class 3 (Human paraphrase).
        """
        if not os.path.exists(tsv_path):
            return []

        items = []
        with open(tsv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for idx, row in enumerate(reader):
                try:
                    s1 = row.get("sentence1", "").strip()
                    s2 = row.get("sentence2", "").strip()
                    paws_label = int(row.get("label", -1))

                    if not s1 or not s2 or paws_label < 0:
                        continue

                    if paws_label == 1:
                        label = 3
                        trans_type = "paws_adversarial_paraphrase"
                    else:
                        label = 1
                        trans_type = "paws_word_scrambled_non_paraphrase"

                    items.append(DatasetItem(
                        text_1=s1,
                        text_2=s2,
                        label=label,
                        language_1="en",
                        language_2="en",
                        transformation_type=trans_type,
                        source_id=f"paws_{split_name}_{idx // 5}",
                        split=split_name,
                        metadata={"original_paws_label": paws_label}
                    ))
                except Exception:
                    continue
        return items

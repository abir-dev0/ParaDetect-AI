from fastapi import APIRouter
from typing import Dict, Any, List
import os
from app.services.dataset_manager import DatasetManager
from app.services.public_datasets_connector import PublicDatasetsConnector

router = APIRouter()

@router.get("/datasets/summary")
def get_dataset_summary() -> Dict[str, Any]:
    """
    Returns live statistics on the active benchmark dataset, including
    class distributions, language combinations, and leakage verification.
    """
    manager = DatasetManager()
    canonical_file = os.path.join(manager.custom_dir, "benchmark_dataset.jsonl")
    items = manager.load_jsonl(canonical_file)
    if not items:
        return {"status": "empty", "message": "No benchmark dataset loaded yet."}
    return manager.compute_summary_statistics(items)

@router.get("/datasets/public")
def list_public_datasets() -> List[Dict[str, Any]]:
    """
    Returns public academic NLP paraphrase corpora connectors (STS-B, PAWS, MRPC).
    """
    connector = PublicDatasetsConnector()
    return connector.get_public_datasets_info()

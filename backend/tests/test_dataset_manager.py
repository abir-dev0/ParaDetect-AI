import pytest
import os
import tempfile
from app.services.dataset_manager import DatasetManager, DatasetItem, CLASS_NAMES
from app.services.public_datasets_connector import PublicDatasetsConnector

def test_dataset_item_validation():
    manager = DatasetManager()
    valid_item = DatasetItem(
        text_1="This is a sufficiently long reference passage for academic analysis.",
        text_2="This is an altered version discussing the identical concept.",
        label=3,
        language_1="en",
        language_2="en",
        transformation_type="human_paraphrase",
        source_id="topic_sample_01"
    )
    assert manager.validate_item(valid_item) is True

    # Invalid short text
    invalid_short = DatasetItem(
        text_1="Short",
        text_2="Short",
        label=3,
        language_1="en",
        language_2="en",
        transformation_type="human_paraphrase",
        source_id="topic_sample_01"
    )
    assert manager.validate_item(invalid_short) is False

    # Invalid label
    invalid_label = DatasetItem(
        text_1="Valid text length reference passage here.",
        text_2="Valid text length compared passage here.",
        label=99,
        language_1="en",
        language_2="en",
        transformation_type="test",
        source_id="topic_sample_01"
    )
    assert manager.validate_item(invalid_label) is False

def test_deduplication():
    manager = DatasetManager()
    item_a = DatasetItem(
        text_1="Neural networks learn feature representations.",
        text_2="Neural networks learn representations of features.",
        label=3,
        language_1="en",
        language_2="en",
        transformation_type="test",
        source_id="src_01"
    )
    item_duplicate = DatasetItem(
        text_1="  neural networks learn   feature representations.  ",
        text_2="neural networks learn representations of features.",
        label=3,
        language_1="en",
        language_2="en",
        transformation_type="test",
        source_id="src_01"
    )
    item_b = DatasetItem(
        text_1="Different topic on quantum computing algorithms.",
        text_2="Quantum algorithms for integer factorization.",
        label=1,
        language_1="en",
        language_2="en",
        transformation_type="test",
        source_id="src_02"
    )

    deduped = manager.deduplicate([item_a, item_duplicate, item_b])
    assert len(deduped) == 2

def test_leakage_free_group_split():
    manager = DatasetManager()
    # Create items across 6 unique source topics
    items = []
    for topic_idx in range(1, 7):
        src = f"source_topic_{topic_idx}"
        for pair_idx in range(4):
            items.append(DatasetItem(
                text_1=f"Source text for topic {topic_idx} sample {pair_idx}.",
                text_2=f"Compared text for topic {topic_idx} sample {pair_idx}.",
                label=pair_idx % 7,
                language_1="en",
                language_2="en",
                transformation_type="test",
                source_id=src
            ))

    train, val, test = manager.split_by_source_leakage_free(
        items, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, random_state=42
    )

    train_sources = set(item.source_id for item in train)
    val_sources = set(item.source_id for item in val)
    test_sources = set(item.source_id for item in test)

    # CRITICAL: Verify Zero Source Leakage across splits
    assert len(train_sources & test_sources) == 0, "Source leakage detected between train and test!"
    assert len(train_sources & val_sources) == 0, "Source leakage detected between train and val!"
    assert len(val_sources & test_sources) == 0, "Source leakage detected between val and test!"

def test_save_and_load_jsonl():
    manager = DatasetManager()
    item = DatasetItem(
        text_1="Original passage on transformer self-attention.",
        text_2="Paraphrased passage on transformer attention mechanisms.",
        label=4,
        language_1="en",
        language_2="en",
        transformation_type="ai_paraphrase",
        source_id="src_transformers_test"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpfile = os.path.join(tmpdir, "test.jsonl")
        manager.save_jsonl([item], tmpfile)
        loaded = manager.load_jsonl(tmpfile)
        assert len(loaded) == 1
        assert loaded[0].text_1 == item.text_1
        assert loaded[0].label == item.label
        assert loaded[0].source_id == item.source_id

def test_public_datasets_connector_metadata():
    connector = PublicDatasetsConnector()
    info = connector.get_public_datasets_info()
    assert len(info) >= 3
    ids = [d["id"] for d in info]
    assert "sts_benchmark" in ids
    assert "paws" in ids
    assert "mrpc" in ids

import json
from pathlib import Path

import numpy as np


def test_existing_dataset_manifest_records_the_smoke_splits():
    manifest_path = Path("artifacts/data/manifest.json")
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["deduplicated_documents"] == 1
    assert manifest["val_tokens"] >= 0
    assert manifest["test_tokens"] >= 0

import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.model_1b import AstraCoreNova1B


def main():
    model = AstraCoreNova1B(device=torch.device("meta"))
    parameters = model.parameter_count()
    ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    disk_free = shutil.disk_usage(".").free
    fp32_weights_gb = parameters * 4 / 1e9
    bf16_weights_gb = parameters * 2 / 1e9
    adamw_fp32_states_gb = parameters * 12 / 1e9

    report = {
        "profile": "astracorenova-1b",
        "parameter_count": parameters,
        "meets_1b_minimum": parameters >= 1_000_000_000,
        "hardware": {
            "ram_gb": round(ram_bytes / 1e9, 3),
            "disk_free_gb": round(disk_free / 1e9, 3),
            "mps_available": torch.backends.mps.is_available(),
            "torch_version": torch.__version__,
        },
        "memory_estimates": {
            "fp32_weights_gb": round(fp32_weights_gb, 3),
            "bf16_weights_gb": round(bf16_weights_gb, 3),
            "adamw_fp32_master_and_states_gb": round(adamw_fp32_states_gb, 3),
        },
        "allocation_status": "not_allocated",
        "full_training_status": "blocked_pending_lawful_corpus_and_sufficient_compute",
        "checkpoint": None,
    }
    output = Path("artifacts/astracorenova-1b-feasibility.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

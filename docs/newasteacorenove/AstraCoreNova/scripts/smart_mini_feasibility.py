import json
import os
import shutil
import time
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.model_smart import AstraCoreNovaSmartMini


def main():
    model = AstraCoreNovaSmartMini()
    parameters = model.parameter_count()
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ids = torch.randint(4, 8192, (1, 64), dtype=torch.long, device=device)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(ids[:, :-1], ids[:, 1:])
        loss.backward()
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()

    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(ids[:, :-1], ids[:, 1:])
    loss.backward()
    optimizer.step()
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - started

    ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    report = {
        "profile": "astracorenova-smart-mini",
        "parameter_count": parameters,
        "vocab_size": 8192,
        "device": str(device),
        "mps_available": torch.backends.mps.is_available(),
        "ram_gb": round(ram_bytes / 1e9, 3),
        "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 3),
        "benchmark_sequence_length": 64,
        "benchmark_batch_size": 1,
        "one_step_seconds": round(elapsed, 6),
        "one_step_loss": round(float(loss.item()), 6),
        "fp32_weight_gb": round(parameters * 4 / 1e9, 3),
        "fp32_checkpoint_gb": round(parameters * 4 / 1e9, 3),
        "training_status": "genuine_smart_mini_smoke_benchmark",
        "full_corpus_status": "pending_lawful_corpus",
    }
    output = Path("artifacts/astracorenova-smart-mini-benchmark.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

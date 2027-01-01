import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.inference import AstraCoreNovaInference
from astracorenova.tokenizer import EnglishBPETokenizer


def main():
    checkpoint = Path("artifacts/checkpoints/astracorenova-mini.pt")
    if not checkpoint.exists():
        raise SystemExit("Benchmark requires a trained checkpoint")
    tokenizer = EnglishBPETokenizer.load("artifacts/tokenizer")
    engine = AstraCoreNovaInference(str(checkpoint))
    prompt = "AstraCoreNova is"

    start = time.perf_counter()
    pieces = list(engine.generate(tokenizer, prompt, max_tokens=24))
    elapsed = time.perf_counter() - start
    text = "".join(pieces)

    test_path = Path("artifacts/data/test.npy")
    perplexity = None
    if test_path.exists():
        test = np.load(test_path)
        if len(test) > 1:
            ids = torch.as_tensor(test[:512], dtype=torch.long, device=engine.device).unsqueeze(0)
            with torch.inference_mode():
                _, loss = engine.model(ids[:, :-1], ids[:, 1:])
                perplexity = float(torch.exp(loss).item())

    report = {
        "parameter_count": engine.parameter_count,
        "device": str(engine.device),
        "generation_seconds": round(elapsed, 6),
        "generated_tokens": len(pieces),
        "tokens_per_second": round(len(pieces) / elapsed, 3) if elapsed else None,
        "sample_text_ascii_only": text.isascii(),
        "held_out_test_perplexity": perplexity,
        "limitations": [
            "Learning-scale model",
            "Tiny smoke corpus",
            "No claim of factual accuracy or ChatGPT-level knowledge",
        ],
    }
    output = Path("artifacts/benchmark.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

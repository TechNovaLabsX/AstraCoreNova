import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.inference import AstraCoreNovaInference
from astracorenova.tokenizer import EnglishBPETokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/astracorenova-mini.pt")
    parser.add_argument("--data", default="artifacts/data")
    parser.add_argument("--output", default="artifacts/evaluation.json")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit("Checkpoint missing. No fake evaluation was created.")

    engine = AstraCoreNovaInference(str(checkpoint))
    tokenizer = EnglishBPETokenizer.load("artifacts/tokenizer")
    test_path = Path(args.data) / "test.npy"
    if not test_path.exists():
        raise SystemExit("Held-out test data missing")
    test = np.load(test_path)
    if len(test) <= 1:
        raise SystemExit("Held-out test split is too small")

    ids = torch.as_tensor(test[:512], dtype=torch.long, device=engine.device).unsqueeze(0)
    with torch.inference_mode():
        _, loss = engine.model(ids[:, :-1], ids[:, 1:])
    perplexity = float(torch.exp(loss).item())

    prompts = [
        "AstraCoreNova is",
        "The next word after this sentence is",
        "Explain why text can be cleaned.",
    ]
    generations = []
    for prompt in prompts:
        text = "".join(engine.generate(tokenizer, prompt, max_tokens=24, temperature=0.8))
        generations.append({"prompt": prompt, "output": text, "ascii_only": text.isascii()})

    report = {
        "checkpoint": str(checkpoint),
        "parameter_count": engine.parameter_count,
        "device": str(engine.device),
        "test_tokens": len(test),
        "test_cross_entropy": float(loss.item()),
        "test_perplexity": perplexity,
        "generations": generations,
        "limitations": [
            "Learning-scale model",
            "Quality depends on lawful training corpus size",
            "No claim of factual accuracy or commercial-model capability",
        ],
    }
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

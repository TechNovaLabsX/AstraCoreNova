import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.tokenizer import EnglishBPETokenizer


def read_documents(input_directory: Path):
    if not input_directory.exists():
        input_directory.mkdir(parents=True)
    documents = []
    found_seed = False
    for path in sorted(input_directory.iterdir()):
        if path.suffix.lower() in {".txt", ".md"} and path.name.lower() != "provenance.md":
            found_seed = True
    if not found_seed:
        seed_text = (
            "AstraCoreNova is an original English language model. "
            "It learns patterns from text using a small Transformer network. "
            "This seed text is only for a local smoke training run and is not broad knowledge.\n"
            "A computer can learn statistical patterns by predicting the next token. "
            "The loss can decrease even when the generated text remains simple or repetitive.\n"
            "English words, punctuation, and spaces form the text supplied to the tokenizer.\n"
            "The byte pair process starts with small pieces and learns useful combinations.\n"
            "A local checkpoint records model weights, configuration, and training progress.\n"
            "The training script uses cross entropy loss and gradient clipping.\n"
            "A validation split helps measure whether the model fits unseen text.\n"
            "A held out test split remains separate during the smoke run.\n"
            "The web application sends prompts only to this local model server.\n"
            "No external model, model API, or pretrained weight file is used."
        )
        (input_directory / "seed.txt").write_text(seed_text, encoding="utf-8")
        (input_directory / "PROVENANCE.md").write_text(
            "# Data provenance\n\n"
            "seed.txt is original project-generated sample text created for local smoke training.\n"
            "License: project-authored content. No third-party model or external AI data is used.\n",
            encoding="utf-8",
        )
    for path in sorted(input_directory.iterdir()):
        if path.suffix.lower() not in {".txt", ".md", ".jsonl"}:
            continue
        if path.name.upper().startswith("PROVENANCE"):
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if path.suffix.lower() == ".jsonl":
                import json
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        line = value.get("text", "")
                except json.JSONDecodeError:
                    continue
            if line.strip():
                documents.append(line)
    if not documents:
        raise SystemExit("No .txt, .md, or .jsonl documents found")
    return documents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="artifacts/tokenizer")
    args = parser.parse_args()
    documents = read_documents(Path(args.input))
    tokenizer = EnglishBPETokenizer.train(documents)
    tokenizer.save(args.output)
    samples = ["AstraCoreNova is an original local English language model.", "The model learns from text."]
    for sample in samples:
        ids = tokenizer.encode(sample)
        assert tokenizer.decode(ids) == sample
    print(f"Trained tokenizer: 4096 tokens, {len(tokenizer.merges)} merges")
    print(f"Saved: {args.output}/tokenizer.json")
    print("Round-trip checks: passed")


if __name__ == "__main__":
    main()

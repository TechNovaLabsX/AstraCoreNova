import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.tokenizer import EnglishBPETokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="artifacts/tokenizer-1b")
    args = parser.parse_args()

    source = Path(args.input)
    documents = []
    if source.exists():
        for path in sorted(source.iterdir()):
            if path.is_file() and path.suffix.lower() in {".txt", ".md", ".jsonl"}:
                documents.append(path.read_text(encoding="utf-8", errors="replace"))
    if not documents:
        raise SystemExit("No lawful source documents found in data/raw")

    tokenizer = EnglishBPETokenizer.train(documents, vocab_size=32768)
    tokenizer.save(args.output)
    sample = "AstraCoreNova 1B learns from original, licensed English text."
    ids = tokenizer.encode(sample)
    if tokenizer.decode(ids) != sample:
        raise RuntimeError("Tokenizer round-trip verification failed")
    print("Exact 1B vocabulary: 32768")
    print(f"Learned merge count: {len(tokenizer.merges)}")
    print(f"Saved: {args.output}/tokenizer.json")
    print("Round-trip check: passed")


if __name__ == "__main__":
    main()

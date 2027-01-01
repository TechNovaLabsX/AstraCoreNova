import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.tokenizer import EnglishBPETokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="artifacts/tokenizer-smart")
    args = parser.parse_args()

    source = Path(args.input)
    documents = [
        path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(source.iterdir())
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".jsonl"}
    ] if source.exists() else []
    if len(documents) < 3:
        raise SystemExit("Smart Mini tokenizer training needs at least three distinct lawful English source documents")

    tokenizer = EnglishBPETokenizer.train(documents, vocab_size=8192)
    tokenizer.save(args.output)
    sample = "AstraCoreNova Smart Mini is a local English language model."
    ids = tokenizer.encode(sample)
    if tokenizer.decode(ids) != sample:
        raise RuntimeError("Tokenizer round-trip verification failed")
    print("Exact Smart Mini vocabulary: 8192")
    print(f"Learned merge count: {len(tokenizer.merges)}")
    print(f"Saved: {args.output}/tokenizer.json")
    print("Round-trip check: passed")


if __name__ == "__main__":
    main()

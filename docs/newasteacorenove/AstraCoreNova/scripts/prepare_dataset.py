import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.tokenizer import EnglishBPETokenizer


EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\x09\x0A\x20-\x7E]", " ", text)
    text = EMAIL.sub("[email removed]", text)
    text = PHONE.sub("[phone removed]", text)
    text = SSN.sub("[personal number removed]", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_english(text: str) -> bool:
    ascii_chars = sum(ord(char) < 128 for char in text)
    return len(text) > 0 and ascii_chars / len(text) >= 0.98


def read_sources(directory: Path):
    records = []
    if not directory.exists():
        directory.mkdir(parents=True)
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in {".txt", ".md", ".jsonl"}:
            continue
        if path.name.upper().startswith("PROVENANCE"):
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.lower() == ".jsonl":
            for line in content.splitlines():
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        text = value.get("text", "")
                    else:
                        text = str(value)
                except json.JSONDecodeError:
                    continue
                yield str(path), text
        else:
            yield str(path), content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="artifacts/data")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    source_directory = Path(args.input)
    records = list(read_sources(source_directory))
    if not records:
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
        source_directory.mkdir(parents=True, exist_ok=True)
        (source_directory / "seed.txt").write_text(seed_text, encoding="utf-8")
        (source_directory / "PROVENANCE.md").write_text(
            "# Data provenance\n\n"
            "seed.txt is original project-generated sample text created for local smoke training.\n"
            "License: project-authored content. No third-party model or external AI data is used.\n",
            encoding="utf-8",
        )
        records = list(read_sources(source_directory))

    cleaned = []
    seen = set()
    provenance = []
    for source, raw in records:
        text = clean_text(raw)
        if not is_english(text):
            continue
        digest = hashlib.sha256(text.encode("ascii")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        cleaned.append((source, text))
        provenance.append({
            "source": source,
            "sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            "clean_sha256": digest,
            "characters": len(text),
        })

    random.Random(args.seed).shuffle(cleaned)
    tokenizer = EnglishBPETokenizer.load("artifacts/tokenizer")
    if len(cleaned) == 1:
        train_docs = cleaned
        val_docs = []
        test_docs = []
    else:
        train_count = max(1, int(len(cleaned) * 0.8))
        val_count = max(1, int(len(cleaned) * 0.1))
        train_docs = cleaned[:train_count]
        val_docs = cleaned[train_count:train_count + val_count]
        test_docs = cleaned[train_count + val_count:]

    def encode_documents(documents):
        encoded = []
        for _, text in documents:
            encoded.extend(tokenizer.encode(text + "\n", add_eos=True))
        return encoded

    train = np.asarray(encode_documents(train_docs), dtype=np.uint16)
    val = np.asarray(encode_documents(val_docs), dtype=np.uint16)
    test = np.asarray(encode_documents(test_docs), dtype=np.uint16)
    if len(train) < 20 or len(val) == 0 or len(test) == 0:
        raise SystemExit(
            "Prepared data is too small for independent validation and test splits. "
            "Add several distinct lawful English documents to data/raw."
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "train.npy", train)
    np.save(output / "val.npy", val)
    np.save(output / "test.npy", test)
    with (output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "seed": args.seed,
            "train_tokens": len(train),
            "val_tokens": len(val),
            "test_tokens": len(test),
            "deduplicated_documents": len(cleaned),
            "provenance": provenance,
        }, handle, indent=2)
    print(f"Prepared {len(train)} train, {len(val)} val, {len(test)} test tokens")
    print(f"Manifest: {output}/manifest.json")


if __name__ == "__main__":
    main()

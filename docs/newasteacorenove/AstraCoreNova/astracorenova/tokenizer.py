import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


class EnglishBPETokenizer:
    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"
    SPECIALS = [PAD, BOS, EOS, UNK]
    VOCAB_SIZE = 4096
    SPECIAL_OFFSET = 4
    BYTE_OFFSET = 4

    def __init__(self, merges: Dict[Tuple[int, int], int] = None, vocab_size: int = 4096):
        if vocab_size not in {4096, 8192, 32768}:
            raise ValueError("Unsupported AstraCoreNova vocabulary size")
        self.vocab_size = vocab_size
        self.merges = merges or {}
        self.ranks = {pair: rank for rank, (pair) in enumerate(self.merges)}
        self.id_to_bytes = {4 + byte: bytes([byte]) for byte in range(256)}
        for (left, right), token_id in self.merges.items():
            self.id_to_bytes[token_id] = self.id_to_bytes[left] + self.id_to_bytes[right]

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 4096) -> "EnglishBPETokenizer":
        if vocab_size not in {4096, 8192, 32768}:
            raise ValueError("Unsupported AstraCoreNova vocabulary size")
        documents = []
        for text in texts:
            ascii_text = cls._ascii_only(text)
            if ascii_text:
                documents.append(list(ascii_text.encode("ascii")))

        sequences = [[byte + cls.BYTE_OFFSET for byte in document] for document in documents]
        merges: Dict[Tuple[int, int], int] = {}
        next_id = cls.BYTE_OFFSET + 256

        while next_id < cls.VOCAB_SIZE:
            pair_counts: Dict[Tuple[int, int], int] = {}
            for sequence in sequences:
                for left, right in zip(sequence, sequence[1:]):
                    pair_counts[(left, right)] = pair_counts.get((left, right), 0) + 1
            if not pair_counts:
                break
            pair = max(pair_counts, key=lambda candidate: (pair_counts[candidate], candidate))
            merges[pair] = next_id
            left, right = pair
            merged_sequences = []
            for sequence in sequences:
                merged = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                        merged.append(next_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                merged_sequences.append(merged)
            sequences = merged_sequences
            next_id += 1
        return cls(merges, vocab_size)

    @staticmethod
    def _ascii_only(text: str) -> str:
        cleaned = []
        for char in text:
            code = ord(char)
            if code < 128:
                cleaned.append(char)
            else:
                cleaned.append(" ")
        return "".join(cleaned)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        text = self._ascii_only(text)
        ids = [byte + self.BYTE_OFFSET for byte in text.encode("ascii")]
        while len(ids) >= 2:
            pair_candidates = {}
            for index, pair in enumerate(zip(ids, ids[1:])):
                if pair in self.ranks:
                    pair_candidates.setdefault(self.ranks[pair], (pair, index))
            if not pair_candidates:
                break
            _, (pair, _) = min(pair_candidates.items())
            merged = []
            index = 0
            while index < len(ids):
                if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                    merged.append(self.merges[pair])
                    index += 2
                else:
                    merged.append(ids[index])
                    index += 1
            ids = merged

        if add_bos:
            ids.insert(0, 1)
        if add_eos:
            ids.append(2)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        special_ids = {0, 1, 2, 3}
        output = bytearray()
        for token_id in ids:
            if skip_special and token_id in special_ids:
                continue
            if token_id in self.id_to_bytes:
                output.extend(self.id_to_bytes[token_id])
            elif token_id == 3:
                continue
        try:
            return output.decode("ascii")
        except UnicodeDecodeError:
            return output.decode("ascii", errors="replace")

    def save(self, directory: str) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        serializable_merges = [
            {"left": left, "right": right, "id": token_id}
            for (left, right), token_id in sorted(self.merges.items(), key=lambda item: item[1])
        ]
        with (path / "tokenizer.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "type": "EnglishBPETokenizer",
                    "vocab_size": self.vocab_size,
                    "special_tokens": {
                        "pad": 0,
                        "bos": 1,
                        "eos": 2,
                        "unk": 3,
                    },
                    "merges": serializable_merges,
                },
                handle,
                indent=2,
            )

    @classmethod
    def load(cls, directory: str) -> "EnglishBPETokenizer":
        path = Path(directory) / "tokenizer.json"
        with path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        merges = {
            (item["left"], item["right"]): item["id"]
            for item in metadata["merges"]
        }
        return cls(merges, metadata["vocab_size"])

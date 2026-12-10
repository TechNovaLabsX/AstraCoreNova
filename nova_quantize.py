"""Pack and measure the original AstraCoreNova character checkpoint.

INT8 is a storage format here. Inference restores float values; no native
integer kernels, lower memory use or speedup are implied.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from nova_train import Model, evaluate, pairs, read_examples

DEFAULT_FLOAT = Path("models/astracore-nova-char.json")
DEFAULT_INT8 = Path("models/astracore-nova-char-int8.json")
INT8_FORMAT = "astracore-nova-char-int8-v1"
MAX_JSON = 4 * 1024 * 1024


def pack(row):
    scale = (max(map(abs, row)) / 127) or 1.0
    # Round ties toward positive infinity, like JavaScript Math.round.
    integers = [max(-127, min(127, math.floor(value / scale + 0.5))) for value in row]
    return {"scale": scale, "int8": base64.b64encode(bytes(i & 255 for i in integers)).decode("ascii")}


def unpack(row, count):
    if not isinstance(row, dict) or set(row) != {"scale", "int8"}:
        raise ValueError("Invalid INT8 row.")
    scale, encoded = row["scale"], row["int8"]
    if (type(scale) not in (float, int) or not 0 < scale <= 1e6 or
        not isinstance(encoded, str) or len(encoded) != 4 * ((count + 2) // 3)):
        raise ValueError("Invalid INT8 scale or byte count.")
    binary = base64.b64decode(encoded, validate=True)
    if len(binary) != count or 128 in binary:
        raise ValueError("Invalid INT8 bytes.")
    return [(n if n < 128 else n - 256) * scale for n in binary]


def quantize(model):
    return {"format": INT8_FORMAT, "alphabet": model.alphabet, "dim": model.dim, "context": model.context,
            "embeddings": [pack(x) for x in model.e], "weights": [pack(x) for x in model.w],
            "bias": pack(model.b)}


def restore_int8(data):
    if not isinstance(data, dict) or data.get("format") != INT8_FORMAT:
        raise ValueError("Unknown INT8 checkpoint.")
    alphabet, dim, context = data["alphabet"], data["dim"], data["context"]
    if (not isinstance(alphabet, list) or not 3 <= len(alphabet) <= 512 or
        type(dim) is not int or not 1 <= dim <= 128):
        raise ValueError("Invalid INT8 checkpoint dimensions.")
    for key in ("embeddings", "weights"):
        if not isinstance(data[key], list) or len(data[key]) != len(alphabet):
            raise ValueError("Invalid INT8 matrix shape.")
    return Model.restore({"format": "astracore-nova-char-v1", "alphabet": alphabet,
                          "dim": dim, "context": context,
                          "embeddings": [unpack(row, dim) for row in data["embeddings"]],
                          "weights": [unpack(row, dim) for row in data["weights"]],
                          "bias": unpack(data["bias"], len(alphabet))})


def load(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("Checkpoint exceeds 4 MiB.")
    return raw, json.loads(raw)


def benchmark(model, dataset):
    evaluate(model, dataset)  # Warm-up. Timing excludes IO and decoding.
    times = []
    for _ in range(5):
        start = time.perf_counter()
        evaluate(model, dataset)
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--float", type=Path, default=DEFAULT_FLOAT)
    p.add_argument("--int8", type=Path, default=DEFAULT_INT8)
    p.add_argument("--holdout", type=Path, default=Path("data/holdout.json"))
    p.add_argument("--write", action="store_true", help="Write the packed checkpoint to --int8.")
    args = p.parse_args()
    original_bytes, original = load(args.float)
    original_model = Model.restore(original)
    if args.write:
        if args.float.resolve() == args.int8.resolve():
            p.error("--int8 must not overwrite --float")
        packed = json.dumps(quantize(original_model), ensure_ascii=False, separators=(",", ":")) + "\n"
        args.int8.write_text(packed, encoding="utf-8")
    quantized_bytes, quantized = load(args.int8)
    compact = restore_int8(quantized)
    if (compact.alphabet, compact.context, compact.dim) != (
        original_model.alphabet, original_model.context, original_model.dim):
        p.error("Checkpoints must have the same shape and alphabet")
    dataset = pairs(original_model, read_examples(args.holdout))
    result = {"format": INT8_FORMAT, "targets": len(dataset), "float_bytes": len(original_bytes),
              "int8_bytes": len(quantized_bytes),
              "float_sha256": hashlib.sha256(original_bytes).hexdigest(),
              "int8_sha256": hashlib.sha256(quantized_bytes).hexdigest(),
              "float_quality": evaluate(original_model, dataset),
              "int8_quality": evaluate(compact, dataset),
              "float_eval_median_ms": benchmark(original_model, dataset),
              "int8_eval_median_ms": benchmark(compact, dataset),
              "timing_note": "Same float inference path after decode, 5 passes after warmup. Not a speedup claim."}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.model import AstraCoreNovaMini


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def batches(tokens: np.ndarray, batch_size: int, sequence_length: int, seed: int):
    generator = torch.Generator()
    generator.manual_seed(seed)
    count = len(tokens) - sequence_length - 1
    if count < batch_size:
        batch_size = max(1, count)
    while True:
        starts = torch.randint(0, count + 1, (batch_size,), generator=generator)
        for start in starts:
            start = int(start)
            yield torch.as_tensor(tokens[start:start + sequence_length], dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="artifacts/data")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = select_device()
    model = AstraCoreNovaMini()
    exact_parameters = model.parameter_count()
    if exact_parameters <= 1_000_000:
        raise RuntimeError(f"Model is too small: {exact_parameters}")
    model.to(device)

    train_path = Path(args.data) / "train.npy"
    val_path = Path(args.data) / "val.npy"
    if not train_path.exists():
        raise SystemExit("Prepared training data is missing. Run prepare_dataset.py first.")
    train = np.load(train_path)
    val = np.load(val_path) if val_path.exists() else train
    if len(train) <= args.sequence_length:
        raise SystemExit("Not enough training tokens for the requested sequence length")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.steps, 1), eta_min=args.learning_rate * 0.05)

    checkpoint_directory = Path(args.checkpoint)
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_directory / "astracorenova-mini.pt"
    start_step = 0
    best_val = float("inf")
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        best_val = float(checkpoint.get("best_val", float("inf")))
        print(f"Resumed at step {start_step}")

    train_batches = batches(train, args.batch_size, args.sequence_length, args.seed)
    model.train()
    log_path = checkpoint_directory / "training.jsonl"
    start_time = time.time()
    for step in range(start_step + 1, start_step + args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = None
        accumulation = max(1, args.gradient_accumulation)
        for accumulation_index in range(accumulation):
            input_ids = torch.stack([
                next(train_batches) for _ in range(args.batch_size)
            ]).to(device)
            labels = input_ids[:, 1:].contiguous()
            inputs = input_ids[:, :-1]
            _, step_loss = model(inputs, labels)
            (step_loss / accumulation).backward()
            loss = step_loss if loss is None else loss + step_loss
        loss = loss / accumulation
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 5 == 0:
            model.eval()
            with torch.no_grad():
                positions = min(len(val), args.sequence_length)
                if positions > 1:
                    val_ids = torch.as_tensor(val[:positions], dtype=torch.long, device=device).unsqueeze(0)
                    _, val_loss = model(val_ids[:, :-1], val_ids[:, 1:])
                    val_loss_value = float(val_loss.item())
                else:
                    val_loss_value = float(loss.item())
            model.train()
            elapsed = time.time() - start_time
            record = {
                "step": step,
                "train_loss": float(loss.item()),
                "val_loss": val_loss_value,
                "grad_norm": float(grad_norm),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": round(elapsed, 3),
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record))

        if step % 10 == 0 or step == start_step + args.steps:
            val_loss_for_checkpoint = val_loss_value if "val_loss_value" in locals() else float(loss.item())
            if val_loss_for_checkpoint < best_val:
                best_val = val_loss_for_checkpoint
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "best_val": best_val,
                "config": model.config,
                "parameter_count": exact_parameters,
                "seed": args.seed,
                "version": "astracorenova-mini-v1",
            }, checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")

    print(f"Exact parameter count: {exact_parameters:,}")
    print(f"Device: {device}")


if __name__ == "__main__":
    main()

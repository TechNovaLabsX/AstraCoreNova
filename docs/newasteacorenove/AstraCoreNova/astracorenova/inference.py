import math
import threading
from typing import Iterable, Optional

import torch

from .model import AstraCoreNovaMini


class AstraCoreNovaInference:
    def __init__(self, checkpoint_path: str, device: Optional[str] = None):
        self.device = torch.device(
            device or ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.parameter_count = None
        self.version = "astracorenova-mini-v1"
        self.cancel_event = threading.Event()
        self.load()

    def load(self):
        try:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        except FileNotFoundError:
            raise RuntimeError("AstraCoreNova checkpoint is missing. Train the local model first.")
        except Exception as error:
            raise RuntimeError(f"Could not load AstraCoreNova checkpoint: {error}")
        config = checkpoint.get("config", {})
        self.model = AstraCoreNovaMini(
            vocab_size=config.get("vocab_size", 4096),
            dim=config.get("dim", 128),
            heads=config.get("heads", 4),
            ff_dim=config.get("ff_dim", 512),
            blocks=config.get("blocks", 4),
            max_positions=config.get("max_positions", 512),
        )
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device)
        self.model.eval()
        self.parameter_count = checkpoint.get("parameter_count", self.model.parameter_count())
        self.version = checkpoint.get("version", self.version)

    def cancel(self):
        self.cancel_event.set()

    @torch.inference_mode()
    def generate(
        self,
        tokenizer,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> Iterable[str]:
        if self.model is None:
            raise RuntimeError("AstraCoreNova model is not loaded")
        if len(prompt) > 8192:
            raise ValueError("Prompt exceeds 8192 characters")
        if max_tokens < 1 or max_tokens > 256:
            raise ValueError("max_tokens must be from 1 to 256")
        if temperature < 0.05 or temperature > 2.0:
            raise ValueError("temperature must be from 0.05 to 2.0")

        self.cancel_event.clear()
        ids = tokenizer.encode(prompt, add_bos=True)
        ids = ids[-512:]
        input_ids = torch.as_tensor([ids], dtype=torch.long, device=self.device)
        generated = []

        for _ in range(max_tokens):
            if self.cancel_event.is_set():
                break
            if input_ids.size(1) >= 512:
                input_ids = input_ids[:, -512:]
            logits, _ = self.model(input_ids)
            next_logits = logits[0, -1].float()
            # Keep sampling English-ASCII bytes and learned merge tokens.
            next_logits[:4] = float("-inf")
            next_logits[132:260] = float("-inf")
            for token_id in set(generated):
                if next_logits[token_id] > 0:
                    next_logits[token_id] /= repetition_penalty
                else:
                    next_logits[token_id] *= repetition_penalty

            if top_k > 0:
                top_k = min(top_k, next_logits.size(-1))
                threshold = torch.topk(next_logits, top_k).values[-1]
                next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                probabilities = torch.softmax(sorted_logits / temperature, dim=-1)
                cumulative = torch.cumsum(probabilities, dim=-1)
                cutoff = cumulative > top_p
                cutoff[..., 1:] = cutoff[..., :-1].clone()
                cutoff[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
                next_logits = sorted_logits.scatter(0, sorted_indices, sorted_logits)
            else:
                next_logits = next_logits / temperature

            probabilities = torch.softmax(next_logits, dim=-1)
            if not torch.isfinite(probabilities).all():
                raise RuntimeError("Inference produced invalid probabilities")
            next_id = int(torch.multinomial(probabilities, 1).item())
            if next_id in {0, 2}:
                break
            generated.append(next_id)
            input_ids = torch.cat([
                input_ids,
                torch.tensor([[next_id]], dtype=torch.long, device=self.device),
            ], dim=1)
            yield tokenizer.decode([next_id], skip_special=True)

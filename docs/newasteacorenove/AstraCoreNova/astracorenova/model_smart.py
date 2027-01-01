import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


SMART_MINI_CONFIG = {
    "profile": "astracorenova-smart-mini",
    "vocab_size": 8192,
    "blocks": 6,
    "dim": 384,
    "heads": 6,
    "ff_dim": 1024,
    "max_positions": 512,
}


class SmartRotary(nn.Module):
    def __init__(self, head_dim: int, max_positions: int):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_positions, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos_cached", angles.cos())
        self.register_buffer("sin_cached", angles.sin())

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        seq_len = q.size(2)
        cos = self.cos_cached[:seq_len].to(q.dtype)[None, None, :, :]
        sin = self.sin_cached[:seq_len].to(q.dtype)[None, None, :, :]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            paired = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
            cos_full = cos.repeat_interleave(2, dim=-1)
            sin_full = sin.repeat_interleave(2, dim=-1)
            return x * cos_full + paired * sin_full

        return rotate(q), rotate(k)


class SmartBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config["dim"]
        heads = config["heads"]
        head_dim = dim // heads
        ff_dim = config["ff_dim"]
        self.heads = heads
        self.head_dim = head_dim
        self.attention_norm = nn.RMSNorm(dim)
        self.feedforward_norm = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attention_output = nn.Linear(dim, dim, bias=False)
        self.feedforward_gate = nn.Linear(dim, ff_dim, bias=False)
        self.feedforward_up = nn.Linear(dim, ff_dim, bias=False)
        self.feedforward_down = nn.Linear(ff_dim, dim, bias=False)
        self.rope = SmartRotary(head_dim, config["max_positions"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.attention_norm(x)
        batch, seq_len, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
        attended = torch.matmul(F.softmax(scores, dim=-1), v)
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, dim)
        x = residual + self.attention_output(attended)

        residual = x
        x = self.feedforward_norm(x)
        x = F.silu(self.feedforward_gate(x)) * self.feedforward_up(x)
        return residual + self.feedforward_down(x)


class AstraCoreNovaSmartMini(nn.Module):
    def __init__(self, config=None, device=None):
        super().__init__()
        self.config = dict(SMART_MINI_CONFIG if config is None else config)
        dim = self.config["dim"]
        if dim % self.config["heads"] != 0:
            raise ValueError("Model dimension must be divisible by attention heads")
        factory = {"device": device} if device is not None else {}
        self.token_embedding = nn.Embedding(
            self.config["vocab_size"], dim, **factory
        )
        self.layers = nn.ModuleList([
            SmartBlock(self.config).to(device) if device is not None
            else SmartBlock(self.config)
            for _ in range(self.config["blocks"])
        ])
        self.final_norm = nn.RMSNorm(dim, **factory)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        if input_ids.size(1) > self.config["max_positions"]:
            raise ValueError("Sequence length exceeds configured context")
        x = self.token_embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = F.linear(self.final_norm(x), self.token_embedding.weight)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
            )
        return logits, loss

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

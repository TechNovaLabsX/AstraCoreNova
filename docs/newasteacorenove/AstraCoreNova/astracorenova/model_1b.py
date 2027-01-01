import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


ASTRA1B_CONFIG = {
    "profile": "astracorenova-1b",
    "vocab_size": 32768,
    "blocks": 22,
    "dim": 2048,
    "query_heads": 16,
    "kv_heads": 4,
    "head_dim": 128,
    "ff_dim": 5504,
    "max_positions": 2048,
}


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_positions: int):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq)
        positions = torch.arange(max_positions, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos_cached", angles.cos())
        self.register_buffer("sin_cached", angles.sin())

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        seq_len = q.size(2)
        cos = self.cos_cached[:seq_len].to(dtype=q.dtype)[None, None, :, :]
        sin = self.sin_cached[:seq_len].to(dtype=q.dtype)[None, None, :, :]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            paired = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
            cos_full = cos.repeat_interleave(2, dim=-1)
            sin_full = sin.repeat_interleave(2, dim=-1)
            return x * cos_full + paired * sin_full

        return rotate(q), rotate(k)


class AstraCoreNova1BBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config["dim"]
        query_heads = config["query_heads"]
        kv_heads = config["kv_heads"]
        head_dim = config["head_dim"]
        ff_dim = config["ff_dim"]
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.query_projection = nn.Linear(dim, query_heads * head_dim, bias=False)
        self.key_projection = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.value_projection = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.attention_output = nn.Linear(query_heads * head_dim, dim, bias=False)
        self.attention_norm = nn.RMSNorm(dim)
        self.feedforward_norm = nn.RMSNorm(dim)
        self.feedforward_gate = nn.Linear(dim, ff_dim, bias=False)
        self.feedforward_up = nn.Linear(dim, ff_dim, bias=False)
        self.feedforward_down = nn.Linear(ff_dim, dim, bias=False)
        self.rope = RotaryEmbedding(head_dim, config["max_positions"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.attention_norm(x)
        batch, seq_len, _ = x.shape
        query = self.query_projection(x).view(
            batch, seq_len, self.query_heads, self.head_dim
        ).transpose(1, 2)
        key = self.key_projection(x).view(
            batch, seq_len, self.kv_heads, self.head_dim
        ).transpose(1, 2)
        value = self.value_projection(x).view(
            batch, seq_len, self.kv_heads, self.head_dim
        ).transpose(1, 2)
        query, key = self.rope(query, key)

        repeat_factor = self.query_heads // self.kv_heads
        key = key.repeat_interleave(repeat_factor, dim=1)
        value = value.repeat_interleave(repeat_factor, dim=1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal_mask, float("-inf"))
        attended = torch.matmul(F.softmax(scores, dim=-1), value)
        attended = attended.transpose(1, 2).contiguous().view(
            batch, seq_len, self.query_heads * self.head_dim
        )
        x = residual + self.attention_output(attended)

        residual = x
        x = self.feedforward_norm(x)
        x = F.silu(self.feedforward_gate(x)) * self.feedforward_up(x)
        return residual + self.feedforward_down(x)


class AstraCoreNova1B(nn.Module):
    def __init__(self, config=None, device=None):
        super().__init__()
        self.config = dict(ASTRA1B_CONFIG if config is None else config)
        if self.config["dim"] != self.config["query_heads"] * self.config["head_dim"]:
            raise ValueError("Dimensional configuration is inconsistent")
        if self.config["query_heads"] % self.config["kv_heads"] != 0:
            raise ValueError("query_heads must be divisible by kv_heads")
        factory = {"device": device} if device is not None else {}
        self.token_embedding = nn.Embedding(
            self.config["vocab_size"], self.config["dim"], **factory
        )
        self.layers = nn.ModuleList([
            AstraCoreNova1BBlock(self.config).to(device) if device is not None
            else AstraCoreNova1BBlock(self.config)
            for _ in range(self.config["blocks"])
        ])
        self.final_norm = nn.RMSNorm(self.config["dim"], **factory)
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

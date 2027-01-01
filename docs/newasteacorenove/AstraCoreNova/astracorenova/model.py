import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_positions: int = 512):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq)
        positions = torch.arange(max_positions, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos_cached", angles.cos()[None, None, :, :])
        self.register_buffer("sin_cached", angles.sin()[None, None, :, :])

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(2)
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            half = x[..., : x.size(-1) // 2]
            other = x[..., x.size(-1) // 2 :]
            paired = torch.stack((-other, half), dim=-1).flatten(-2)
            cos_full = cos.repeat_interleave(2, dim=-1)
            sin_full = sin.repeat_interleave(2, dim=-1)
            return x * cos_full + paired * sin_full

        return rotate(q), rotate(k)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, max_positions: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.RMSNorm(dim)
        self.norm2 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, ff_dim, bias=False),
            nn.GELU(),
            nn.Linear(ff_dim, dim, bias=False),
        )
        self.rope = RotaryEmbedding(self.head_dim, max_positions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        batch, seq_len, dim = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        attended = torch.matmul(weights, v)
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, dim)
        x = residual + self.attn_out(attended)
        x = x + self.mlp(self.norm2(x))
        return x


class AstraCoreNovaMini(nn.Module):
    def __init__(
        self,
        vocab_size: int = 4096,
        dim: int = 128,
        heads: int = 4,
        ff_dim: int = 512,
        blocks: int = 4,
        max_positions: int = 512,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.config = {
            "vocab_size": vocab_size,
            "dim": dim,
            "heads": heads,
            "ff_dim": ff_dim,
            "blocks": blocks,
            "max_positions": max_positions,
        }
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(dim, heads, ff_dim, max_positions) for _ in range(blocks)]
        )
        self.final_norm = nn.RMSNorm(dim)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        if input_ids.size(1) > self.config["max_positions"]:
            raise ValueError("Sequence length exceeds 512 tokens")
        x = self.token_embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = F.linear(self.final_norm(x), self.token_embedding.weight)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        return logits, loss

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

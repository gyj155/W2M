"""Spatial decoder and low-rank adapters for vision and language layers."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

DEFAULT_HEAD_FFN_WIDTH = 2048


def head_ffn_width(config):
    value = config.get("head_ffn_width", DEFAULT_HEAD_FFN_WIDTH)
    if type(value) is not int or value <= 0:
        raise ValueError("head_ffn_width must be a positive integer")
    return value


def checkpoint_head_ffn_width(parameters):
    """Infer the shared FFN width from the decoder weights."""
    widths = set()
    for block in range(4):
        first = parameters[f"head.blocks.{block}.ffn.0.weight"]
        last = parameters[f"head.blocks.{block}.ffn.2.weight"]
        if first.ndim != 2 or last.ndim != 2 or first.shape != last.shape[::-1]:
            raise ValueError(f"Checkpoint FFN shapes disagree in block {block}")
        widths.add(first.shape[0])
    if len(widths) != 1:
        raise ValueError("Checkpoint FFN widths differ across decoder blocks")
    return widths.pop()


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.A = nn.Parameter(
            torch.empty(
                rank, base.in_features, dtype=torch.float32, device=base.weight.device
            )
        )
        self.B = nn.Parameter(
            torch.zeros(
                base.out_features, rank, dtype=torch.float32, device=base.weight.device
            )
        )
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(
            F.linear(self.dropout(x), self.A), self.B
        )


class SpatialBlock(nn.Module):
    def __init__(self, width, ffn, heads):
        super().__init__()
        self.spatial_norm = nn.LayerNorm(width)
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn), nn.GELU(), nn.Linear(ffn, width)
        )
        self.query_norm = nn.LayerNorm(width)
        self.text_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(
            width, heads, dropout=0.0, batch_first=True
        )

    def forward(self, x, text, text_valid):
        b, n, c = x.shape
        assert n == 1024
        h = self.spatial_norm(x).transpose(1, 2).reshape(b, c, 32, 32)
        x = x + self.spatial(h).flatten(2).transpose(1, 2)
        q, kv = self.query_norm(x), self.text_norm(text)
        x = (
            x
            + self.attention(
                q, kv, kv, key_padding_mask=~text_valid, need_weights=False
            )[0]
        )
        return x + self.ffn(self.norm(x))


class SpatialHead(nn.Module):
    """Four spatial blocks attend to the language states used for each mask."""

    def __init__(
        self,
        width=1024,
        depth=4,
        ffn=2048,
        heads=8,
        image_width=2048,
        local_width=1024,
        readout_hidden=(1024, 512),
    ):
        super().__init__()
        self.local = nn.Sequential(
            nn.LayerNorm(local_width), nn.Linear(local_width, width)
        )
        self.condition = nn.Sequential(
            nn.LayerNorm(image_width), nn.Linear(image_width, width)
        )
        self.blocks = nn.ModuleList(
            [SpatialBlock(width, ffn, heads) for _ in range(depth)]
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, readout_hidden[0]),
            nn.GELU(),
            nn.Linear(readout_hidden[0], readout_hidden[1]),
            nn.GELU(),
            nn.Linear(readout_hidden[1], 1),
        )
        self.use_checkpoint = True

    def forward(self, text, text_valid, fine):
        spatial = self.local(fine).expand(text.shape[0], -1, -1)
        condition = self.condition(text)
        for block in self.blocks:
            if self.training and self.use_checkpoint:
                spatial = checkpoint(
                    block, spatial, condition, text_valid, use_reentrant=False
                )
            else:
                spatial = block(spatial, condition, text_valid)
        return self.readout(spatial).squeeze(-1).float().reshape(-1, 32, 32)

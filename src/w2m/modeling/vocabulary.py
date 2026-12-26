"""Trainable phrase rows at existing or newly appended vocabulary IDs."""

import torch
from torch import nn
from torch.nn import functional as F


def initial_rows(weight, token_ids):
    """Initialize new token rows with the mean pretrained embedding."""
    old_size = weight.shape[0]
    mean = (
        weight.detach().float().mean(0)
        if any(i >= old_size for i in token_ids)
        else None
    )
    return torch.stack(
        [weight[i].detach().float() if i < old_size else mean for i in token_ids]
    ).clone()


class PhraseEmbedding(nn.Module):
    def __init__(self, base, token_ids, vocab_size):
        super().__init__()
        self.base = base
        self.old_size, self.embedding_dim = base.weight.shape
        self.num_embeddings = vocab_size
        lookup = torch.full((vocab_size,), -1, dtype=torch.long)
        lookup[token_ids] = torch.arange(len(token_ids))
        self.register_buffer("row_lookup", lookup, persistent=False)
        self.extra = nn.Parameter(initial_rows(base.weight, token_ids))

    def forward(self, ids):
        rows = self.row_lookup[ids]
        original = self.base(ids.clamp_max(self.old_size - 1))
        selected = F.embedding(rows.clamp_min(0), self.extra).to(original.dtype)
        return torch.where((rows >= 0)[..., None], selected, original)


class PhraseHead(nn.Module):
    def __init__(self, base, token_ids, vocab_size):
        super().__init__()
        if base.bias is not None:
            raise ValueError("PhraseHead requires the native bias-free output head")
        self.base = base.requires_grad_(False)
        self.added = vocab_size - base.weight.shape[0]
        self.register_buffer(
            "row_ids", torch.tensor(token_ids, dtype=torch.long), persistent=False
        )
        self.extra = nn.Parameter(initial_rows(base.weight, token_ids))

    def forward(self, hidden):
        logits = self.base(hidden.to(self.base.weight.dtype))
        if self.added:
            logits = F.pad(logits, (0, self.added))
        selected = F.linear(hidden.to(self.extra.dtype), self.extra).to(logits.dtype)
        return logits.index_copy(-1, self.row_ids, selected)

"""The parts of the Transformer used here, written from the equations in
"Attention Is All You Need" (Vaswani et al., 2017).

Shapes in the comments use B for batch size, T for the number of tokens,
h for the number of heads and C for d_model.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class Config:
    vocab_size: int
    context: int = 64        # longest sequence the model accepts, in tokens
    d_model: int = 128
    heads: int = 4
    layers: int = 4
    d_ff: int = 512          # the paper also uses 4 * d_model
    dropout: float = 0.1
    # Switches used by compare.py to remove one part at a time.
    positions: bool = True
    scale: bool = True


def attention(q, k, v, mask=None, scale=True):
    """Equation 1: softmax(QK^T / sqrt(d_k)) V.

    mask is a boolean tensor that is True where attention is allowed.
    Returns the output and the attention weights.
    """
    scores = q @ k.transpose(-2, -1)
    if scale:
        scores = scores / math.sqrt(k.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


def causal_mask(t, device=None):
    """T x T matrix where row i is True for columns 0..i."""
    return torch.ones(t, t, dtype=torch.bool, device=device).tril()


def positional_encoding(length, d_model):
    """Section 3.5: sine on even dimensions, cosine on odd dimensions."""
    pos = torch.arange(length).float().unsqueeze(1)
    freq = 10000.0 ** (-torch.arange(0, d_model, 2).float() / d_model)
    pe = torch.zeros(length, d_model)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class MultiHeadAttention(nn.Module):
    """Section 3.2.2. One linear layer holds the W^Q (or W^K, W^V) matrices of
    all heads, and its output is reshaped into h pieces of size d_model / h."""

    def __init__(self, d_model, heads, scale=True):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.heads = heads
        self.scale = scale
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def split(self, x):
        b, t, c = x.shape
        return x.view(b, t, self.heads, c // self.heads).transpose(1, 2)  # B h T C/h

    def forward(self, x, mask=None):
        b, t, c = x.shape
        q, k, v = self.split(self.w_q(x)), self.split(self.w_k(x)), self.split(self.w_v(x))
        out, weights = attention(q, k, v, mask, self.scale)
        out = out.transpose(1, 2).reshape(b, t, c)  # concatenate the heads
        return self.w_o(out), weights


class Block(nn.Module):
    """A decoder layer without the encoder-decoder attention, because there is
    no encoder. Each sublayer is wrapped as LayerNorm(x + Dropout(Sublayer(x)))."""

    def __init__(self, cfg):
        super().__init__()
        self.attn = MultiHeadAttention(cfg.d_model, cfg.heads, cfg.scale)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff), nn.ReLU(), nn.Linear(cfg.d_ff, cfg.d_model)
        )
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask):
        a, weights = self.attn(x, mask)
        x = self.norm1(x + self.drop(a))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x, weights


class TinyDecoder(nn.Module):
    """Decoder-only language model: given tokens 0..i, score token i+1."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.register_buffer("pe", positional_encoding(cfg.context, cfg.d_model), persistent=False)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.drop = nn.Dropout(cfg.dropout)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # With this spread, the embeddings have a standard deviation of about 1
        # after forward() multiplies them by sqrt(d_model) (section 3.4).
        nn.init.normal_(self.embed.weight, std=cfg.d_model ** -0.5)

    def forward(self, tokens, return_weights=False):
        t = tokens.shape[1]
        if t > self.cfg.context:
            raise ValueError(f"sequence of {t} tokens is longer than the context of {self.cfg.context}")
        x = self.embed(tokens) * math.sqrt(self.cfg.d_model)
        if self.cfg.positions:
            x = x + self.pe[:t]
        x = self.drop(x)
        mask = causal_mask(t, tokens.device)
        all_weights = []
        for block in self.blocks:
            x, w = block(x, mask)
            all_weights.append(w)
        logits = x @ self.embed.weight.T
        return (logits, all_weights) if return_weights else logits

    @torch.no_grad()
    def generate(self, tokens, n, temperature=0.8, generator=None):
        """Append n tokens, each sampled from the prediction for the last position."""
        self.eval()
        for _ in range(n):
            logits = self(tokens[:, -self.cfg.context:])[:, -1] / temperature
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            tokens = torch.cat([tokens, nxt], dim=1)
        return tokens

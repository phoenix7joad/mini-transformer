"""Character-level data. The first 90% of the text is for training and the last
10% is held out for validation."""
from pathlib import Path

import torch

TEXT = Path(__file__).resolve().parent.parent / "data" / "tinyshakespeare.txt"


class CharData:
    def __init__(self, path=TEXT):
        text = Path(path).read_text(encoding="utf-8")
        self.chars = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.chars)}
        ids = self.encode(text)
        cut = int(0.9 * len(ids))
        self.train, self.val = ids[:cut], ids[cut:]

    def encode(self, s):
        return torch.tensor([self.index[c] for c in s])

    def decode(self, ids):
        return "".join(self.chars[int(i)] for i in ids)


def batch(ids, size, context, generator):
    """Random windows x, and the same windows moved one character ahead as y."""
    starts = torch.randint(len(ids) - context, (size,), generator=generator)
    x = torch.stack([ids[s : s + context] for s in starts])
    y = torch.stack([ids[s + 1 : s + context + 1] for s in starts])
    return x, y


def windows(ids, context):
    """All non-overlapping windows, so validation covers the same text every time."""
    n = (len(ids) - 1) // context
    return ids[: n * context].view(n, context), ids[1 : n * context + 1].view(n, context)


def bigram_loss(data):
    """Validation loss of a count table that sees only the current character.
    Every count starts at 1 so that no pair has probability zero."""
    v = len(data.chars)
    counts = torch.ones(v, v)
    pairs = data.train[:-1] * v + data.train[1:]
    counts += torch.bincount(pairs, minlength=v * v).view(v, v)
    logp = (counts / counts.sum(1, keepdim=True)).log()
    return -logp[data.val[:-1], data.val[1:]].mean().item()

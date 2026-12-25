"""Continue a prompt with a trained checkpoint."""
import argparse
from pathlib import Path

import torch

from .model import Config, TinyDecoder


def load(path):
    ck = torch.load(path, weights_only=True)
    model = TinyDecoder(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.eval(), ck["chars"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("results/model.pt"))
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--length", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    model, chars = load(a.model)
    unknown = set(a.prompt) - set(chars)
    if not a.prompt or unknown:
        p.error(f"the prompt must be non-empty and use only characters from the training text, not {sorted(unknown)}")
    ids = torch.tensor([[chars.index(c) for c in a.prompt]])
    gen = torch.Generator().manual_seed(a.seed)
    out = model.generate(ids, a.length, a.temperature, gen)[0]
    print("".join(chars[int(i)] for i in out))


if __name__ == "__main__":
    main()

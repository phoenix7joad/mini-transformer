"""Train the model and save a checkpoint, a log and a generated sample."""
import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import CharData, batch, bigram_loss, windows
from .model import Config, TinyDecoder


def learning_rate(step, d_model, warmup):
    """Equation 3 of the paper: rise linearly for warmup steps, then fall as 1/sqrt(step)."""
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


@torch.no_grad()
def evaluate(model, ids):
    model.eval()
    xs, ys = windows(ids, model.cfg.context)
    total = 0.0
    for x, y in zip(xs.split(64), ys.split(64)):
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum").item()
    model.train()
    return total / ys.numel()


def train(cfg, data, steps, seed=0, batch_size=32, warmup=400, eval_every=250, log=print):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TinyDecoder(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    history = [{"step": 0, "train": None, "val": evaluate(model, data.val)}]
    log(f"step     0  val {history[0]['val']:.3f}")
    start, running, count = time.time(), 0.0, 0
    model.train()
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, cfg.d_model, warmup)
        x, y = batch(data.train, batch_size, cfg.context, gen)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        running, count = running + loss.item(), count + 1
        if step % eval_every == 0 or step == steps:
            row = {"step": step, "train": running / count, "val": evaluate(model, data.val)}
            history.append(row)
            log(f"step {step:5d}  train {row['train']:.3f}  val {row['val']:.3f}  {time.time() - start:4.0f} s")
            running, count = 0.0, 0
    return model, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    data = CharData()
    cfg = Config(vocab_size=len(data.chars))
    log(f"{len(data.train)} training characters, {len(data.val)} validation characters, "
        f"{len(data.chars)} distinct characters")
    log(f"uniform guess loss {math.log(len(data.chars)):.3f}, bigram table loss {bigram_loss(data):.3f}")
    log(f"{sum(q.numel() for q in TinyDecoder(cfg).parameters())} parameters")
    model, history = train(cfg, data, a.steps, a.seed, log=log)

    torch.save({"config": asdict(cfg), "chars": data.chars, "model": model.state_dict()}, a.out / "model.pt")
    (a.out / "history.json").write_text(json.dumps(history, indent=1))
    (a.out / "train_log.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

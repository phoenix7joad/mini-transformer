"""Train the full model and versions with one part changed, and compare them."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import torch

from .data import CharData
from .model import Config
from .train import train

VARIANTS = {
    "full model": {},
    "one head": {"heads": 1},
    "no division by sqrt(d_k)": {"scale": False},
    "no positional encoding": {"positions": False},
}


def run(job):
    name, seed, steps = job
    torch.set_num_threads(1)  # each process keeps to one CPU core
    data = CharData()
    cfg = Config(vocab_size=len(data.chars), **VARIANTS[name])
    _, history = train(cfg, data, steps, seed, eval_every=steps, log=lambda s: None)
    return history[-1]["val"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--jobs", type=int, default=4, help="trainings to run at the same time")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(name, seed, a.steps) for name in VARIANTS for seed in range(a.seeds)]
    results = {name: [] for name in VARIANTS}
    with ProcessPoolExecutor(a.jobs) as pool:
        for (name, seed, _), loss in zip(jobs, pool.map(run, jobs)):
            results[name].append(loss)
            print(f"{name:26s} seed {seed}  val {loss:.3f}", flush=True)
    print()
    for name, losses in results.items():
        print(f"{name:26s} mean {mean(losses):.3f}  lowest {min(losses):.3f}  highest {max(losses):.3f}")
    (a.out / "compare.json").write_text(json.dumps({"steps": a.steps, "val_loss": results}, indent=1))


if __name__ == "__main__":
    main()

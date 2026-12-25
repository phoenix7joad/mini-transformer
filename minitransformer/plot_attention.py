"""Draw the attention weights of one layer for a short text, one panel per head,
and print how much weight each head puts on the previous character on average."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap

from .data import CharData, windows
from .generate import load

BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("results/model.pt"))
    p.add_argument("--text", default="Speak, speak.")
    p.add_argument("--layer", type=int, default=1, help="1 is the layer closest to the input")
    p.add_argument("--out", type=Path, default=Path("results/attention.png"))
    a = p.parse_args()
    model, chars = load(a.model)
    ids = torch.tensor([[chars.index(c) for c in a.text]])
    with torch.no_grad():
        _, weights = model(ids, return_weights=True)
    w = weights[a.layer - 1][0]
    labels = [{" ": "␣", "\n": "↵"}.get(c, c) for c in a.text]

    fig, axes = plt.subplots(1, len(w), figsize=(3.3 * len(w), 3.9), layout="constrained",
                             facecolor="#ffffff", squeeze=False)
    for i, ax in enumerate(axes[0]):
        im = ax.imshow(w[i], cmap=BLUES, vmin=0, vmax=1)
        ax.set_title(f"Head {i + 1}", fontsize=11, color="#0b0b0b")
        ax.set_xticks(range(len(labels)), labels, fontsize=10, color="#52514e")
        ax.set_yticks(range(len(labels)), labels, fontsize=10, color="#52514e")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_color("#d5d4cf")
        ax.set_xlabel("character attended to", color="#52514e")
    axes[0][0].set_ylabel("character doing the attending", color="#52514e")
    bar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8)
    bar.set_label("attention weight", color="#52514e")
    bar.outline.set_visible(False)
    fig.suptitle(f'Attention weights in layer {a.layer} for "{a.text}"', fontsize=12, color="#0b0b0b")
    fig.savefig(a.out, dpi=130)

    x, _ = windows(CharData().val, model.cfg.context)
    with torch.no_grad():
        _, weights = model(x[:300], return_weights=True)
    print("mean weight on the previous character, over 300 validation windows")
    for i, head in enumerate(weights[a.layer - 1].unbind(1)):
        # The diagonal just below the main one holds row t, column t-1.
        print(f"layer {a.layer} head {i + 1}: {head.diagonal(-1, 1, 2).mean():.2f}")


if __name__ == "__main__":
    main()

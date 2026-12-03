"""Task #4 extension: replay the saved training steps of the softmax classifier.

The starter ships 301 saved states (``data/learning_states.npz``) and one
accuracy row per epoch (``data/learning_history.csv``).  This extension
redraws the three-class decision regions for those states, so the reader can
watch how the straight borders rotate from a poor start into the final
layout instead of only seeing the finished model.

Outputs
-------
outputs/extension_replay.gif        animation over the 301 epochs
outputs/extension_replay_frames.png six snapshots for the written report

Everything is drawn in standardised (petal length, petal width) units,
because that is the space the saved weights were fitted in.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "data" / "learning_states.npz"
HISTORY_FILE = ROOT / "data" / "learning_history.csv"

# Same split and scaler as main.py, so the frames match the reported scores.
SNAPSHOTS = [0, 15, 30, 60, 120, 300]


def load_setup():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    states = np.load(STATE_FILE)
    history = np.genfromtxt(HISTORY_FILE, delimiter=",", names=True)
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 161), np.linspace(-0.1, 2.8, 121))
    grid = scaler.transform(np.c_[xx.ravel(), yy.ravel()])
    return states["weights"], states["biases"], history, scaler.transform(X), y, grid, xx.shape


def main():
    weights, biases, history, Xs, y, grid, shape = load_setup()
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 4.6), layout="constrained")
    fig.set_dpi(110)

    def frame(epoch):
        ax.clear()
        train_acc = history["train_accuracy"][epoch]
        val_acc = history["val_accuracy"][epoch]
        draw_frame(
            ax, (weights[epoch], biases[epoch]), grid, shape, Xs, y,
            title=f"epoch {epoch:3d}   train {train_acc:.3f}   val {val_acc:.3f}",
        )
        return []

    anim = FuncAnimation(fig, frame, frames=range(0, len(weights), 6), interval=140)
    anim.save(out / "extension_replay.gif", writer=PillowWriter(fps=7))
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), layout="constrained")
    for ax, epoch in zip(axes.ravel(), SNAPSHOTS):
        draw_frame(
            ax, (weights[epoch], biases[epoch]), grid, shape, Xs, y,
            title=f"epoch {epoch}   train {history['train_accuracy'][epoch]:.3f}"
                  f"   val {history['val_accuracy'][epoch]:.3f}",
        )
        ax.set_title(ax.get_title(), fontsize=9)
    axes[0, 0].legend(loc="upper left", fontsize=7, framealpha=0.9)
    fig.savefig(out / "extension_replay_frames.png", dpi=170)
    print("SAVED", out / "extension_replay.gif")
    print("SAVED", out / "extension_replay_frames.png")
    print("epochs:", len(weights), "final val accuracy:", history["val_accuracy"][-1])
    print("best val accuracy:", history["val_accuracy"].max(),
          "at epoch", int(history["val_accuracy"].argmax()))


if __name__ == "__main__":
    main()

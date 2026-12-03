"""Project 2 --- classifier visualization.

The four required plotting functions from the starter, plus the optional
saved-state helpers used by ``extension.py``.  Fitting stays in ``main.py``:
every function below only draws what it is handed.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

SPECIES = ("setosa", "versicolor", "virginica")
REGION_COLORS = ("#f8ddc4", "#c3ddf2", "#c6e8c6")
POINT_COLORS = ("#d9822b", "#2b7bba", "#2e8b57")
BINARY_COLORS = ("#d9822b", "#2aa198")


# ---------------------------------------------------------------- Task #1
def plot_regions(ax, xx, yy, region, X, y):
    """Filled predicted-class regions with the measured flowers on top.

    ``region`` holds class labels on the same grid as ``xx``/``yy``; ``X``
    is in centimetres (petal length, petal width) and ``y`` holds the
    matching species index.
    """
    ax.contourf(
        xx,
        yy,
        region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=REGION_COLORS,
    )
    # The lines at 0.5 and 1.5 are the class borders of the fitted model.
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="0.25", linewidths=0.8)

    for k, name in enumerate(SPECIES):
        rows = y == k
        ax.scatter(
            X[rows, 0],
            X[rows, 1],
            s=24,
            facecolor=POINT_COLORS[k],
            edgecolor="k",
            linewidth=0.4,
            label=name,
            zorder=3,
        )

    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")
    ax.set_title("Predicted class regions")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """One probability panel per species, all on the same 0--1 scale."""
    levels = np.linspace(0.0, 1.0, 11)
    for k, ax in enumerate(axes):
        panel = ax.contourf(
            xx,
            yy,
            probabilities[..., k],
            levels=levels,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.contour(xx, yy, probabilities[..., k], levels=[0.5], colors="w", linewidths=0.8)
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=9)
        ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=9)
        ax.set_title(f"P({class_names[k]})", fontsize=11)
        ax.tick_params(labelsize=8)
        ax.figure.colorbar(
            panel,
            ax=ax,
            ticks=[0.0, 0.5, 1.0],
            label="probability",
            fraction=0.046,
            pad=0.03,
        )


# ---------------------------------------------------------------- Task #2
def plot_boundary_3d(ax, model, X, y):
    raise NotImplementedError("TODO C: 3D decision boundary")


# ---------------------------------------------------------------- Task #3
def plot_probability_3d(ax, model, X, y):
    raise NotImplementedError("TODO D: 3D probability view")


# ---------------------------------------------------------------- Task #4
def draw_frame(ax, state, grid, shape, X, y, title=None):
    raise NotImplementedError("Optional TODO: learning animation")

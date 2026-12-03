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
    """Observed flowers plus the plane where P(virginica) = 0.5.

    ``X`` columns are sepal width ``x2``, petal length ``x3`` and petal
    width ``x4`` in raw centimetres, which is also the space the supplied
    binary model was fitted in.
    """
    w = np.asarray(model.coef_[0], dtype=float)
    b = float(np.ravel(model.intercept_)[0])

    x2 = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, 40)
    x3 = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, 40)
    S, P = np.meshgrid(x2, x3)

    # w0*x2 + w1*x3 + w2*x4 + b = 0  ->  solve for x4.
    if abs(w[2]) > 1e-9:
        plane = -(b + w[0] * S + w[1] * P) / w[2]
    else:  # almost vertical in x4: draw it as a function of x3 instead.
        plane = -(b + w[0] * S + w[2] * P) / w[1]

    z_lo, z_hi = X[:, 2].min() - 0.1, X[:, 2].max() + 0.1
    # Clip instead of masking: the plane runs out of the box on two sides and
    # clipping gives a clean edge there, while masking leaves a ragged border.
    plane = np.clip(plane, z_lo, z_hi)
    ax.plot_surface(S, P, plane, color="0.6", alpha=0.35, linewidth=0, antialiased=True, shade=False)

    for k, (name, colour) in enumerate(zip(("versicolor", "virginica"), BINARY_COLORS)):
        rows = y == k + 1
        ax.scatter(
            X[rows, 0],
            X[rows, 1],
            X[rows, 2],
            s=20,
            c=colour,
            edgecolor="k",
            linewidth=0.3,
            label=name,
            depthshade=True,
        )

    ax.set_xlim(x2.min(), x2.max())
    ax.set_ylim(x3.min(), x3.max())
    ax.set_zlim(z_lo, z_hi)
    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=6)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=6)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=6)
    ax.set_title("Plane where P(virginica) = 0.5")
    ax.view_init(elev=22, azim=-58)
    ax.legend(loc="upper left", fontsize=9)


# ---------------------------------------------------------------- Task #3
def plot_probability_3d(ax, model, X, y):
    """A 3-D probe grid coloured by P(virginica), with the flowers on top.

    The probes are synthetic model inputs, not data: each square is the
    model's answer at that point of the (sepal width, petal length, petal
    width) box.
    """
    grid_x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    grid_x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 11)
    grid_x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 7)
    G2, G3, G4 = np.meshgrid(grid_x2, grid_x3, grid_x4, indexing="ij")
    probes = np.column_stack([G2.ravel(), G3.ravel(), G4.ravel()])

    # Binary model: classes_ == [1, 2], so column 1 is P(virginica).
    prob = model.predict_proba(probes)[:, 1]
    scatter = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=prob,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=12,
        marker="s",
        alpha=0.75,
        depthshade=False,
    )

    for k, (name, colour) in enumerate(zip(("versicolor", "virginica"), BINARY_COLORS)):
        rows = y == k + 1
        ax.scatter(
            X[rows, 0],
            X[rows, 1],
            X[rows, 2],
            s=22,
            c=colour,
            edgecolor="k",
            linewidth=0.3,
            label=name,
            depthshade=True,
        )

    ax.set_xlim(grid_x2.min(), grid_x2.max())
    ax.set_ylim(grid_x3.min(), grid_x3.max())
    ax.set_zlim(grid_x4.min(), grid_x4.max())
    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=6)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=6)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=6)
    ax.set_title("P(virginica) on a 3-D probe grid")
    ax.view_init(elev=20, azim=-58)
    ax.legend(loc="upper left", fontsize=9)

    bar = ScalarMappable(norm=Normalize(0.0, 1.0), cmap="viridis")
    ax.figure.colorbar(bar, ax=ax, shrink=0.65, label="P(virginica)")


# ---------------------------------------------------------------- Task #4
def draw_frame(ax, state, grid, shape, X, y, title=None):
    """Draw one saved training step for the optional replay extension.

    ``state`` is a ``(W, b)`` pair with ``W`` of shape ``(2, 3)``; ``grid``
    holds standardised (petal length, petal width) probes and ``shape`` is
    the mesh shape to restore.  ``X`` must be standardised the same way.
    Used by ``extension.py`` only.
    """
    weights, bias = state
    logits = grid @ weights + bias
    logits -= logits.max(axis=1, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(axis=1, keepdims=True)
    region = prob.argmax(axis=1).reshape(shape)

    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], colors=REGION_COLORS)
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="0.25", linewidths=0.7)

    for k, name in enumerate(SPECIES):
        rows = y == k
        ax.scatter(
            X[rows, 0], X[rows, 1], s=18,
            facecolor=POINT_COLORS[k], edgecolor="k", linewidth=0.35, label=name,
        )

    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel("Petal length (standardised)")
    ax.set_ylabel("Petal width (standardised)")
    if title:
        ax.set_title(title, fontsize=9)
    return region

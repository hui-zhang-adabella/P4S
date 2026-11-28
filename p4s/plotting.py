"""Plot loss curves in the style of the paper figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FONT_SIZE = 16


def plot_loss_curves(results_csv, runs, out_path, markevery=15, legend_loc="upper right",
                     legend_fontsize=11, spline=False):
    """Plot RMSE per communication round for every run in `runs`.

    Each run in `runs` needs `label`, `color` and optionally `marker`. The same
    color and marker are used for the curve and its legend entry.
    """
    data = pd.read_csv(results_csv)
    fig, ax = plt.subplots(figsize=(10, 5))
    handles = []

    for run in runs:
        label, color, marker = run["label"], run["color"], run.get("marker", "")
        y = data[data["Setting"] == label].sort_values("Round")["RMSE"].to_numpy()
        if len(y) == 0:
            continue
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, "-", color=color, linewidth=1.5 if spline else 2)
        if marker:
            ax.plot(x[::markevery], y[::markevery], linestyle="None", marker=marker,
                    color=color, markerfacecolor="none", markersize=6, markeredgewidth=2)
        if spline and run.get("probs") is not None and len(y) > 3:
            from scipy.interpolate import UnivariateSpline

            xs = np.linspace(1, len(y), 300)
            ax.plot(xs, UnivariateSpline(x, y)(xs), linestyle=run.get("spline_style", "--"),
                    color=color, alpha=0.5, linewidth=2)
        handles.append(plt.Line2D([0], [0], color=color, lw=2, linestyle="-", marker=marker,
                                  markerfacecolor="none", markersize=6, markeredgewidth=2,
                                  label=label))

    ax.set_xlabel("Communication Round", fontsize=FONT_SIZE)
    ax.set_ylabel("Loss Value", fontsize=FONT_SIZE)
    ax.tick_params(labelsize=FONT_SIZE)
    ax.legend(handles=handles, loc=legend_loc, fontsize=legend_fontsize)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

os.makedirs("results", exist_ok=True)

COLORS = {
    "teal":   "#1D9E75",
    "purple": "#7F77DD",
    "coral":  "#D85A30",
    "amber":  "#BA7517",
    "blue":   "#378ADD",
    "gray":   "#888780",
}


def set_style():
    plt.rcParams.update({
        "font.family":     "sans-serif",
        "font.size":       11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid":       True,
        "grid.alpha":      0.3,
        "grid.linestyle":  "--",
        "figure.dpi":      150,
        "savefig.dpi":     200,
        "savefig.bbox":    "tight",
    })


def plot_soh_prediction(y_true, y_pred, cell_id="B0018", save=True):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(f"PULSE — SOH Prediction (Test Cell: {cell_id})", fontsize=13, fontweight="bold")
    cycles = np.arange(len(y_true))

    ax = axes[0]
    ax.plot(cycles, y_true, color=COLORS["teal"],   lw=2.0, label="Ground truth")
    ax.plot(cycles, y_pred, color=COLORS["purple"], lw=1.5, ls="--", label="PULSE prediction")
    ax.fill_between(cycles, y_true, y_pred, alpha=0.15, color=COLORS["purple"])
    ax.axhline(0.80, color=COLORS["coral"], lw=1.0, ls=":", label="EOL threshold (80%)")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("SOH")
    ax.set_ylim(0.5, 1.05)
    ax.legend(fontsize=9)
    ax.set_title("SOH trajectory")

    ax = axes[1]
    errors = y_pred - y_true
    ax.hist(errors, bins=25, color=COLORS["purple"], alpha=0.75, edgecolor="white")
    ax.axvline(0, color=COLORS["coral"], lw=1.5, ls="--")
    ax.axvline(errors.mean(), color=COLORS["teal"], lw=1.5, label=f"Mean: {errors.mean():.4f}")
    ax.set_xlabel("Prediction error")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Error distribution (MAE={np.abs(errors).mean():.4f})")
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = "results/soh_prediction.png"
    if save:
        plt.savefig(path)
        print(f"  Saved: {path}")
    plt.close()
    return path


def plot_training_history(history, save=True):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("PULSE Training History", fontsize=13, fontweight="bold")
    epochs = range(1, len(history["total_loss"]) + 1)

    ax = axes[0]
    ax.plot(epochs, history["data_loss"],  color=COLORS["teal"],   lw=1.5, label="Data loss")
    ax.plot(epochs, history["tco_loss"],   color=COLORS["coral"],  lw=1.5, label="TCO penalty")
    ax.plot(epochs, history["total_loss"], color=COLORS["purple"], lw=2.0, label="Total loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss convergence")
    ax.legend(fontsize=9)
    ax.set_yscale("log")

    ax = axes[1]
    ax.plot(epochs, history["val_mae_soh"], color=COLORS["teal"],  lw=2.0, label="Val SOH MAE")
    ax.plot(epochs, history["val_mae_rul"], color=COLORS["amber"], lw=2.0, label="Val RUL MAE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE")
    ax.set_title("Validation metrics")
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = "results/training_history.png"
    if save:
        plt.savefig(path)
        print(f"  Saved: {path}")
    plt.close()
    return path


def plot_degradation_modes(y_true, y_pred, save=True):
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Degradation Mode Identification", fontsize=13, fontweight="bold")
    mode_names  = ["SEI fraction", "LLI fraction", "LAM fraction"]
    mode_colors = [COLORS["teal"], COLORS["amber"], COLORS["coral"]]
    indices     = [2, 3, 4]

    for i, (name, color, idx) in enumerate(zip(mode_names, mode_colors, indices)):
        ax     = axes[i]
        cycles = np.arange(len(y_true))
        ax.plot(cycles, y_true[:, idx], color=color, lw=2.0, label="True")
        ax.plot(cycles, y_pred[:, idx], color=color, lw=1.5, ls="--", alpha=0.8, label="Predicted")
        ax.fill_between(cycles, y_true[:, idx], y_pred[:, idx], alpha=0.12, color=color)
        mae = np.mean(np.abs(y_pred[:, idx] - y_true[:, idx]))
        ax.set_title(f"{name}\nMAE={mae:.4f}")
        ax.set_xlabel("Cycle")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = "results/degradation_modes.png"
    if save:
        plt.savefig(path)
        print(f"  Saved: {path}")
    plt.close()
    return path
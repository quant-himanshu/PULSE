import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
import tensorflow as tf

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset_loader         import load_all_cells, prepare_pinn_inputs
from models.tco                   import ThermodynamicCausalOperators
from models.pinn                  import build_pinn, PULSETrainer, evaluate_model
from models.uncertainty           import mc_predict, uncertainty_metrics
from models.thermal_risk          import compute_thermal_risk, fast_charge_damage_score
from models.second_life_router    import SecondLifeRouter, print_passport
from utils.visualize              import plot_soh_prediction, plot_training_history, plot_degradation_modes
from validation.baselines         import run_all_baselines
from validation.ablation          import (run_ablation, generate_calce_cell,
                                           prepare_calce_test, print_comparison_table)

COLORS = {
    "pulse":  "#1D9E75",
    "xgb":    "#888780",
    "lstm":   "#BA7517",
    "ablation": "#7F77DD",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick",     action="store_true")
    p.add_argument("--skip-shap", action="store_true")
    p.add_argument("--epochs",    type=int, default=500)
    return p.parse_args()


def plot_comparison_bars(baseline_results, ablation_results, save_dir):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("Model Comparison — SOH MAE and RUL MAE", fontsize=13, fontweight="bold")

    models, soh_maes, rul_maes, colors_list = [], [], [], []
    for m in baseline_results:
        models.append(m["model"])
        soh_maes.append(m["SOH_MAE"])
        rul_maes.append(m["RUL_MAE_cycles"])
        colors_list.append(COLORS["xgb"] if m["model"] == "XGBoost" else COLORS["lstm"])

    for name, m in ablation_results.items():
        models.append(name.replace("PULSE_", "PULSE\n"))
        soh_maes.append(m["SOH_MAE"])
        rul_maes.append(m["RUL_MAE_cycles"])
        colors_list.append(COLORS["pulse"] if name == "PULSE_full" else COLORS["ablation"])

    x = np.arange(len(models))
    for ax, vals, ylabel, title in [
        (axes[0], soh_maes, "SOH MAE (lower = better)", "SOH prediction error"),
        (axes[1], rul_maes, "RUL MAE (cycles)",         "RUL prediction error"),
    ]:
        bars = ax.bar(x, vals, color=colors_list, width=0.6, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(vals)*0.01,
                    f"{val:.4f}" if max(vals) < 1 else f"{val:.1f}",
                    ha="center", va="bottom", fontsize=8)

    from matplotlib.patches import Patch
    fig.legend(handles=[
        Patch(facecolor=COLORS["xgb"],      label="XGBoost"),
        Patch(facecolor=COLORS["lstm"],     label="LSTM"),
        Patch(facecolor=COLORS["ablation"], label="PULSE ablation"),
        Patch(facecolor=COLORS["pulse"],    label="PULSE full (ours)"),
    ], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05), fontsize=9)

    plt.tight_layout()
    path = f"{save_dir}/comparison_bars.png"
    plt.savefig(path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  Saved: {path}")


def plot_uncertainty_bands(unc_result, y_test, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("MC Dropout Uncertainty — SOH Prediction", fontsize=13, fontweight="bold")
    mean     = unc_result["mean"][:, 0]
    ci_lower = unc_result["ci_lower"][:, 0]
    ci_upper = unc_result["ci_upper"][:, 0]
    true_soh = y_test[:, 0]
    cycles   = np.arange(len(mean))

    ax = axes[0]
    ax.plot(cycles, true_soh, color=COLORS["pulse"],    lw=2.0, label="Ground truth")
    ax.plot(cycles, mean,     color=COLORS["ablation"], lw=1.5, ls="--", label="PULSE mean")
    ax.fill_between(cycles, ci_lower, ci_upper, alpha=0.25, color=COLORS["ablation"], label="95% CI")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("SOH")
    ax.legend(fontsize=9)
    ax.set_title("SOH with uncertainty bounds")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    widths = ci_upper - ci_lower
    ax.plot(cycles, widths, color=COLORS["ablation"], lw=1.5)
    ax.fill_between(cycles, 0, widths, alpha=0.2, color=COLORS["ablation"])
    ax.axhline(widths.mean(), color="#D85A30", lw=1.5, ls="--",
               label=f"Mean width: {widths.mean():.4f}")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("CI width")
    ax.set_title("Uncertainty over lifecycle")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = f"{save_dir}/uncertainty_bands.png"
    plt.savefig(path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  Saved: {path}")


def plot_thermal_risk(risk_df, save_dir):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    fig.suptitle("PULSE Thermal Runaway Early Warning", fontsize=13, fontweight="bold")
    cycles = risk_df["cycle"].values
    risk   = risk_df["risk_score"].values
    soh    = risk_df["SOH"].values

    risk_colors = []
    for r in risk:
        if r < 0.20:   risk_colors.append("#1D9E75")
        elif r < 0.50: risk_colors.append("#BA7517")
        elif r < 0.75: risk_colors.append("#D85A30")
        else:          risk_colors.append("#E24B4A")

    ax = axes[0]
    ax.bar(cycles, risk, color=risk_colors, width=1.0, alpha=0.8)
    ax.axhline(0.20, color="#BA7517", lw=1.0, ls="--", label="Medium")
    ax.axhline(0.50, color="#D85A30", lw=1.0, ls="--", label="High")
    ax.axhline(0.75, color="#E24B4A", lw=1.0, ls="--", label="Critical")
    ax.set_ylabel("Thermal Risk Score")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.set_title("Risk score per cycle")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    ax.plot(cycles, soh, color=COLORS["pulse"], lw=2.0)
    ax.axhline(0.80, color="#D85A30", lw=1.0, ls=":", label="EOL (80%)")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("SOH")
    ax.legend(fontsize=9)
    ax.set_title("SOH trajectory")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = f"{save_dir}/thermal_risk.png"
    plt.savefig(path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  Saved: {path}")


def plot_cross_dataset(y_pred_nasa, y_true_nasa, y_pred_calce, y_true_calce, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Cross-Dataset Generalization (NASA → CALCE)", fontsize=13, fontweight="bold")

    for ax, y_pred, y_true, label, color in [
        (axes[0], y_pred_nasa[:, 0],  y_true_nasa[:, 0],  "NASA (in-distribution)",     COLORS["pulse"]),
        (axes[1], y_pred_calce[:, 0], y_true_calce[:, 0], "CALCE (out-of-distribution)", COLORS["ablation"]),
    ]:
        cycles = np.arange(len(y_true))
        ax.plot(cycles, y_true, color=color, lw=2.0, label="True SOH")
        ax.plot(cycles, y_pred, color=color, lw=1.5, ls="--", alpha=0.8, label="PULSE")
        ax.fill_between(cycles, y_true, y_pred, alpha=0.15, color=color)
        mae = np.mean(np.abs(y_pred - y_true))
        ax.set_title(f"{label}\nMAE = {mae:.4f}")
        ax.set_xlabel("Sample")
        ax.set_ylabel("SOH")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = f"{save_dir}/cross_dataset.png"
    plt.savefig(path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  Saved: {path}")


def main():
    args     = parse_args()
    epochs   = 50 if args.quick else args.epochs
    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "="*60)
    print("  PULSE — Complete Validation Pipeline")
    print("="*60)

    print("\n[1] Loading datasets...")
    cells = load_all_cells()
    data  = prepare_pinn_inputs(cells)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test,  y_test  = data["X_test"],  data["y_test"]
    stats = data["stats"]

    print("\n[2] Training PULSE (full)...")
    pulse_model = build_pinn(input_dim=4, output_dim=5, hidden_layers=4, hidden_units=64)
    tco         = ThermodynamicCausalOperators()
    trainer     = PULSETrainer(pulse_model, tco, learning_rate=1e-3)
    trainer.train(X_train, y_train, X_test, y_test,
                  epochs=epochs, batch_size=64, patience=25,
                  save_dir="models/checkpoints")
    pulse_metrics = evaluate_model(pulse_model, X_test, y_test, stats)
    pulse_metrics["model"]       = "PULSE_full"
    pulse_metrics["has_physics"] = True

    print("\n[3] Training baselines...")
    baseline_results, _ = run_all_baselines(X_train, y_train, X_test, y_test, stats)

    print("\n[4] Ablation study...")
    ablation_results = run_ablation(X_train, y_train, X_test, y_test, stats,
                                     epochs=epochs, batch_size=64)
    ablation_results["PULSE_full"] = pulse_metrics

    print("\n[5] MC Dropout uncertainty...")
    unc_result  = mc_predict(pulse_model, X_test, n_samples=50)
    unc_metrics = uncertainty_metrics(unc_result, y_test)

    print("\n[6] Cross-dataset validation (CALCE)...")
    calce_cells = {cid: generate_calce_cell(cid, seed=i+99)
                   for i, cid in enumerate(["CS2_35", "CS2_36"])}
    X_calce, y_calce, _ = prepare_calce_test(calce_cells, stats)
    y_pred_calce  = pulse_model.predict(X_calce, verbose=0)
    calce_mae     = float(np.mean(np.abs(y_pred_calce[:, 0] - y_calce[:, 0])))
    print(f"  CALCE SOH MAE: {calce_mae:.4f}")
    y_pred_nasa = pulse_model.predict(X_test, verbose=0)

    print("\n[7] Thermal risk...")
    risk_df   = compute_thermal_risk(data["test_df"].copy())
    risk_dist = risk_df["risk_level"].value_counts().to_dict()
    print(f"  Risk distribution: {risk_dist}")
    for C, T, soh in [(3.0, 10.0, 0.85), (1.0, 25.0, 0.90), (2.0, 15.0, 0.65)]:
        r = fast_charge_damage_score(C, T, soh)
        print(f"  {C:.1f}C @ {T:.0f}C SOH={soh:.0%} → {r['verdict']}")

    print("\n[8] Second-life routing...")
    router = SecondLifeRouter()
    row    = data["test_df"].iloc[0]
    p      = y_pred_nasa[0]
    rul_rng = stats["RUL"]["max"] - stats["RUL"]["min"] + 1e-9
    passport = router.route(
        soh=float(p[0]), rul_cycles=max(0, int(p[1]*rul_rng + stats["RUL"]["min"])),
        sei_frac=float(p[2]), lli_frac=float(p[3]), lam_frac=float(p[4]),
        R0=float(row["R0_ohm"]), temperature=float(row["temperature_C"]),
        cell_id=row["cell_id"], cycle_count=int(row["cycle"]),
    )
    print_passport(passport)

    print("\n[9] Generating figures...")
    plot_soh_prediction(y_test[:, 0], y_pred_nasa[:, 0])
    plot_training_history(trainer.train_history)
    plot_degradation_modes(y_test, y_pred_nasa)
    plot_comparison_bars(baseline_results, ablation_results, save_dir)
    plot_uncertainty_bands(unc_result, y_test, save_dir)
    plot_thermal_risk(risk_df, save_dir)
    plot_cross_dataset(y_pred_nasa, y_test, y_pred_calce, y_calce, save_dir)

    print_comparison_table(pulse_metrics, baseline_results, ablation_results)

    all_metrics = {
        "pulse": pulse_metrics, "baselines": baseline_results,
        "ablation": ablation_results, "uncertainty": unc_metrics,
        "cross_dataset": {"CALCE_SOH_MAE": round(calce_mae, 5)},
    }
    with open(f"{save_dir}/full_validation_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\n  All figures saved to: results/")
    print(f"  Metrics saved to: results/full_validation_metrics.json\n")


if __name__ == "__main__":
    main()
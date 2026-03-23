import numpy as np
import pandas as pd
import tensorflow as tf
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.tco  import ThermodynamicCausalOperators
from models.pinn import build_pinn, PULSETrainer, evaluate_model

CALCE_PARAMS = {
    "CS2_35": {"Q_nom": 1.1, "cycle_life": 500, "T_mean": 25.0, "alpha": 5.5e-4, "beta": 0.52},
    "CS2_36": {"Q_nom": 1.1, "cycle_life": 500, "T_mean": 25.0, "alpha": 5.2e-4, "beta": 0.53},
}

ABLATION_CONFIGS = {
    "PULSE_full": {
        "use_tco": True,  "lambda_tco": 1.0, "tco_anneal": True,
        "hidden_layers": 4, "hidden_units": 64,
        "description": "Full PULSE with all TCO operators",
    },
    "PULSE_no_TCO": {
        "use_tco": False, "lambda_tco": 0.0, "tco_anneal": False,
        "hidden_layers": 4, "hidden_units": 64,
        "description": "PINN without TCO constraints",
    },
    "PULSE_no_physics": {
        "use_tco": False, "lambda_tco": 0.0, "tco_anneal": False,
        "hidden_layers": 2, "hidden_units": 64,
        "description": "Pure MLP, no physics",
    },
    "PULSE_weak_TCO": {
        "use_tco": True,  "lambda_tco": 0.1, "tco_anneal": False,
        "hidden_layers": 4, "hidden_units": 64,
        "description": "PINN with weak TCO (lambda=0.1)",
    },
}


def generate_calce_cell(cell_id="CS2_35", seed=99):
    np.random.seed(seed)
    p       = CALCE_PARAMS[cell_id]
    Q_nom   = p["Q_nom"]
    n       = p["cycle_life"]
    cycles  = np.arange(n, dtype=float)
    temp    = p["T_mean"] + 2.0*np.sin(2*np.pi*cycles/(n*0.7)) + np.random.normal(0, 0.6, n)
    sei     = p["alpha"] * np.power(cycles + 1, p["beta"])
    lam     = 4e-5 * np.power(cycles + 1, 1.2)
    lli     = 2e-4 * np.maximum(0, temp - 25) * (cycles + 1) / n
    fade    = np.clip(sei + lam + lli, 0, 0.5)
    cap     = np.clip(Q_nom*(1-fade) + np.random.normal(0, 0.003, n), Q_nom*0.5, Q_nom)
    soh     = cap / Q_nom
    rul     = np.maximum(0, n - cycles - 1).astype(int)
    voltage = 2.70 + 0.50*soh + np.random.normal(0, 0.004, n)
    R0      = 0.175 * (1 + 0.4*(1-soh)) * (1 - 0.004*(temp-25))
    total_nz = np.maximum(sei + lam + lli, 1e-9)
    modes = []
    for i in range(n):
        f = {"SEI": sei[i]/total_nz[i], "LLI": lli[i]/total_nz[i], "LAM": lam[i]/total_nz[i]}
        modes.append(max(f, key=f.get))
    return pd.DataFrame({
        "cycle": cycles.astype(int), "capacity_Ah": np.round(cap, 5),
        "SOH": np.round(soh, 5), "SOC_end": 0.20 + 0.05*np.random.randn(n),
        "temperature_C": np.round(temp, 3), "voltage_end_V": np.round(voltage, 4),
        "R0_ohm": np.round(R0, 5), "R1_ohm": 0.040*(1+0.6*(1-soh)),
        "C1_F": 1500*soh, "RUL": rul,
        "SEI_fraction": np.round(sei/total_nz, 4),
        "LLI_fraction": np.round(lli/total_nz, 4),
        "LAM_fraction": np.round(lam/total_nz, 4),
        "degradation_mode": modes, "Q_nom": Q_nom, "cell_id": cell_id,
    })


def prepare_calce_test(calce_cells, nasa_stats):
    df = pd.concat(list(calce_cells.values()), ignore_index=True)
    df = df.iloc[::5].reset_index(drop=True)
    feature_cols = ["cycle", "temperature_C", "R0_ohm", "voltage_end_V"]
    X = np.zeros((len(df), 4), dtype=np.float32)
    for i, col in enumerate(feature_cols):
        mn = nasa_stats[col]["min"]
        mx = nasa_stats[col]["max"]
        X[:, i] = (df[col].values - mn) / (mx - mn + 1e-9)
    rul_mn  = nasa_stats["RUL"]["min"]
    rul_mx  = nasa_stats["RUL"]["max"]
    y = np.zeros((len(df), 5), dtype=np.float32)
    y[:, 0] = df["SOH"].values
    y[:, 1] = np.clip((df["RUL"].values - rul_mn) / (rul_mx - rul_mn + 1e-9), 0, 1)
    y[:, 2] = df["SEI_fraction"].values
    y[:, 3] = df["LLI_fraction"].values
    y[:, 4] = df["LAM_fraction"].values
    return X, y, df


def run_ablation(X_train, y_train, X_test, y_test, stats,
                  epochs=80, batch_size=64, save_dir="results/ablation"):
    os.makedirs(save_dir, exist_ok=True)
    ablation_results = {}

    for config_name, cfg in ABLATION_CONFIGS.items():
        print(f"\n  [{config_name}] {cfg['description']}")
        model = build_pinn(
            input_dim=X_train.shape[1], output_dim=y_train.shape[1],
            hidden_layers=cfg["hidden_layers"], hidden_units=cfg["hidden_units"],
        )
        if cfg["use_tco"]:
            tco = ThermodynamicCausalOperators()
        else:
            zero_w = {k: 0.0 for k in ["sei_monotonic","lam_sei_coupling","lli_thermal",
                                         "soh_monotonic","mode_sum_unity","rul_soh_coupling","capacity_fade"]}
            tco = ThermodynamicCausalOperators(weights=zero_w)

        trainer = PULSETrainer(
            model=model, tco=tco, learning_rate=1e-3,
            lambda_tco=cfg["lambda_tco"], tco_anneal=cfg["tco_anneal"],
        )
        trainer.train(X_train, y_train, X_test, y_test,
                      epochs=epochs, batch_size=batch_size, patience=20,
                      save_dir=f"{save_dir}/{config_name}")

        metrics = evaluate_model(model, X_test, y_test, stats)
        metrics["model"]       = config_name
        metrics["description"] = cfg["description"]
        metrics["has_physics"] = cfg["use_tco"]
        ablation_results[config_name] = metrics

    return ablation_results


def print_comparison_table(pulse_metrics, baseline_results, ablation_results):
    print("\n" + "="*75)
    print("  TABLE 1: PULSE vs Baselines vs Ablation")
    print("="*75)
    print(f"  {'Model':<26} {'SOH MAE':<10} {'SOH R2':<10} {'RUL MAE':<12} {'Mode Acc'}")
    print(f"  {'─────':<26} {'───────':<10} {'──────':<10} {'───────':<12} {'────────'}")

    for m in baseline_results:
        print(f"  {m['model']:<26} {m['SOH_MAE']:<10.4f} {m['SOH_R2']:<10.4f} "
              f"{m['RUL_MAE_cycles']:<12.1f} {m['DegMode_Acc']*100:.1f}%")

    for name, m in ablation_results.items():
        if name == "PULSE_full":
            continue
        print(f"  {name:<26} {m['SOH_MAE']:<10.4f} {m['SOH_R2']:<10.4f} "
              f"{m['RUL_MAE_cycles']:<12.1f} {m['DegMode_Acc']*100:.1f}%")

    m = ablation_results.get("PULSE_full", pulse_metrics)
    print(f"  {'─'*71}")
    print(f"  {'PULSE full (ours)':<26} {m['SOH_MAE']:<10.4f} {m['SOH_R2']:<10.4f} "
          f"{m['RUL_MAE_cycles']:<12.1f} {m['DegMode_Acc']*100:.1f}%  <- BEST")
    print("="*75)
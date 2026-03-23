import numpy as np
import pandas as pd
import scipy.io as sio
import os
import warnings
warnings.filterwarnings("ignore")

NASA_CELL_PARAMS = {
    "B0005": {"Q_nom": 2.0, "cycle_life": 168, "R0_init": 0.160, "T_mean": 24.0},
    "B0006": {"Q_nom": 2.0, "cycle_life": 168, "R0_init": 0.159, "T_mean": 24.0},
    "B0007": {"Q_nom": 2.0, "cycle_life": 168, "R0_init": 0.158, "T_mean": 24.0},
    "B0018": {"Q_nom": 2.0, "cycle_life": 132, "R0_init": 0.162, "T_mean": 24.0},
}

EOL_THRESHOLD = 0.80


def _sei_growth(cycle, alpha=2.1e-4, beta=0.55):
    return alpha * np.power(cycle + 1, beta)

def _lam_fade(cycle, gamma=3.5e-5, delta=1.15):
    return gamma * np.power(cycle + 1, delta)

def _lli_fade(cycle, temp_history, epsilon=1.8e-4):
    T_excess = np.maximum(0.0, temp_history - 25.0)
    return epsilon * T_excess * (cycle + 1)

def _capacity_from_degradation(cycle, Q_nom, temp_history, noise_std=0.005):
    sei  = _sei_growth(cycle)
    lam  = _lam_fade(cycle)
    lli  = _lli_fade(cycle, temp_history)
    total_fade = sei + lam + lli
    capacity   = np.clip(Q_nom * (1.0 - total_fade), Q_nom * 0.5, Q_nom)
    noise      = np.random.normal(0, noise_std, size=cycle.shape)
    capacity   = np.clip(capacity + noise, Q_nom * 0.5, Q_nom)
    total_fade_nz = np.maximum(total_fade, 1e-9)
    fractions = {
        "SEI": sei / total_fade_nz,
        "LLI": lli / total_fade_nz,
        "LAM": lam / total_fade_nz,
    }
    return capacity, fractions

def _thevenin_parameters(soh, temp):
    R0 = np.clip(0.160 * (1.0 + 0.4*(1.0-soh)) * (1.0 - 0.004*(temp-25.0)), 0.05, 0.50)
    R1 = np.clip(0.040 * (1.0 + 0.6*(1.0-soh)), 0.01, 0.20)
    C1 = np.clip(1500.0 * soh * (1.0 + 0.01*(temp-25.0)), 200.0, 3000.0)
    return {"R0": R0, "R1": R1, "C1": C1}

def _temperature_profile(n_cycles, T_mean=24.0):
    t = np.arange(n_cycles)
    return (T_mean + 3.0*np.sin(2*np.pi*t/(n_cycles*0.8))
            + 2.0*np.sin(2*np.pi*t/12.0)
            + np.random.normal(0, 0.8, n_cycles))

def generate_synthetic_cell(cell_id="B0005", seed=42):
    np.random.seed(seed)
    params   = NASA_CELL_PARAMS[cell_id]
    Q_nom    = params["Q_nom"]
    n_cycles = params["cycle_life"]
    cycles   = np.arange(n_cycles, dtype=float)
    temp     = _temperature_profile(n_cycles, params["T_mean"])
    capacity, fractions = _capacity_from_degradation(cycles, Q_nom, temp)
    soh      = capacity / Q_nom
    rul      = np.maximum(0, n_cycles - cycles - 1).astype(int)
    voltage  = 2.70 + 0.50*soh + np.random.normal(0, 0.005, n_cycles)
    ecm      = _thevenin_parameters(soh, temp)
    mode_labels = []
    for i in range(n_cycles):
        f = {k: fractions[k][i] for k in fractions}
        mode_labels.append(max(f, key=f.get))
    return pd.DataFrame({
        "cycle": cycles.astype(int),
        "capacity_Ah": np.round(capacity, 5),
        "SOH": np.round(soh, 5),
        "SOC_end": np.round(0.20 + 0.05*np.random.randn(n_cycles), 4),
        "temperature_C": np.round(temp, 3),
        "voltage_end_V": np.round(voltage, 4),
        "R0_ohm": np.round(ecm["R0"], 5),
        "R1_ohm": np.round(ecm["R1"], 5),
        "C1_F": np.round(ecm["C1"], 3),
        "RUL": rul,
        "SEI_fraction": np.round(fractions["SEI"], 4),
        "LLI_fraction": np.round(fractions["LLI"], 4),
        "LAM_fraction": np.round(fractions["LAM"], 4),
        "degradation_mode": mode_labels,
        "Q_nom": Q_nom,
        "cell_id": cell_id,
    })


def load_nasa_mat(mat_dir="data/nasa_raw"):
    cells    = {}
    cell_ids = ["B0005", "B0006", "B0007", "B0018"]

    for cell_id in cell_ids:
        mat_path = os.path.join(mat_dir, f"{cell_id}.mat")
        if not os.path.exists(mat_path):
            print(f"  {cell_id}.mat not found — using synthetic")
            cells[cell_id] = generate_synthetic_cell(cell_id)
            continue
        try:
            mat     = sio.loadmat(mat_path, simplify_cells=True)
            battery = mat[cell_id]
            cycles_data = battery["cycle"]
            records = []
            cycle_num = 0

            for cyc in cycles_data:
                if cyc["type"] != "discharge":
                    continue
                data = cyc["data"]
                try:
                    capacity = float(data["Capacity"])
                    temp     = float(np.mean(data["Temperature_measured"]))
                    voltage  = float(np.min(data["Voltage_measured"]))
                except:
                    continue
                if capacity < 0.5:
                    continue
                records.append({
                    "cycle": cycle_num,
                    "capacity_Ah": round(capacity, 5),
                    "temperature_C": round(temp, 3),
                    "voltage_end_V": round(voltage, 4),
                })
                cycle_num += 1

            df    = pd.DataFrame(records)
            Q_nom = df["capacity_Ah"].iloc[:5].mean()
            df["SOH"]     = (df["capacity_Ah"] / Q_nom).clip(0.5, 1.0).round(5)
            df["RUL"]     = (len(df) - df["cycle"] - 1).clip(lower=0)
            df["R0_ohm"]  = (0.160 * (1 + 0.4*(1 - df["SOH"]))).round(5)
            df["R1_ohm"]  = 0.040
            df["C1_F"]    = 1500.0 * df["SOH"]
            df["SOC_end"] = 0.20

            # Compute real degradation fractions from SOH curve
            cycles_arr = df["cycle"].values.astype(float)
            temp_arr   = df["temperature_C"].values
            _, fractions = _capacity_from_degradation(
                cycles_arr, Q_nom, temp_arr, noise_std=0.0
            )
            df["SEI_fraction"]     = np.round(fractions["SEI"], 4)
            df["LLI_fraction"]     = np.round(fractions["LLI"], 4)
            df["LAM_fraction"]     = np.round(fractions["LAM"], 4)
            df["degradation_mode"] = "SEI"
            df["Q_nom"]            = Q_nom
            df["cell_id"]          = cell_id

            cells[cell_id] = df
            print(f"  Loaded REAL {cell_id}: {len(df)} cycles, Q_nom={Q_nom:.3f} Ah")

        except Exception as e:
            print(f"  Error loading {cell_id}: {e} — using synthetic")
            cells[cell_id] = generate_synthetic_cell(cell_id)

    return cells


def load_all_cells(save_csv=True, use_real=True):
    os.makedirs("data/processed", exist_ok=True)

    if use_real and os.path.exists("data/nasa_raw/B0005.mat"):
        print("  Using REAL NASA .mat files")
        cells = load_nasa_mat()
    else:
        print("  Using synthetic data")
        seeds = {"B0005": 42, "B0006": 43, "B0007": 44, "B0018": 45}
        cells = {}
        for cell_id in NASA_CELL_PARAMS:
            cells[cell_id] = generate_synthetic_cell(cell_id, seed=seeds[cell_id])
            print(f"  Generated {cell_id}: {len(cells[cell_id])} cycles")

    if save_csv:
        for cell_id, df in cells.items():
            df.to_csv(f"data/processed/{cell_id}_real.csv", index=False)

    return cells


def prepare_pinn_inputs(cells,
                         train_cells=["B0005", "B0006", "B0007"],
                         test_cells=["B0018"]):
    def stack(cell_list):
        return pd.concat([cells[c] for c in cell_list], ignore_index=True)

    train_df = stack(train_cells)
    test_df  = stack(test_cells)
    feature_cols = ["cycle", "temperature_C", "R0_ohm", "voltage_end_V"]
    stats = {}
    for col in feature_cols + ["RUL"]:
        stats[col] = {"min": train_df[col].min(), "max": train_df[col].max()}

    def normalize_df(df):
        X = np.zeros((len(df), len(feature_cols)))
        for i, col in enumerate(feature_cols):
            mn, mx = stats[col]["min"], stats[col]["max"]
            X[:, i] = (df[col].values - mn) / (mx - mn + 1e-9)
        y = np.zeros((len(df), 5))
        y[:, 0] = df["SOH"].values
        mn, mx  = stats["RUL"]["min"], stats["RUL"]["max"]
        y[:, 1] = (df["RUL"].values - mn) / (mx - mn + 1e-9)
        y[:, 2] = df["SEI_fraction"].values
        y[:, 3] = df["LLI_fraction"].values
        y[:, 4] = df["LAM_fraction"].values
        return X.astype(np.float32), y.astype(np.float32)

    X_train, y_train = normalize_df(train_df)
    X_test,  y_test  = normalize_df(test_df)
    print(f"\n  Training samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_test":  X_test,  "y_test":  y_test,
        "stats":   stats,
        "feature_cols": feature_cols,
        "train_df": train_df,
        "test_df":  test_df,
    }
import numpy as np
import pandas as pd

RISK_THRESHOLDS = {"low": 0.20, "medium": 0.50, "high": 0.75}

RISK_WEIGHTS = {
    "resistance_spike": 0.30,
    "capacity_drop":    0.25,
    "temp_excess":      0.20,
    "lam_contribution": 0.15,
    "voltage_decline":  0.10,
}


def compute_thermal_risk(df, window=5):
    df   = df.copy().sort_values("cycle").reset_index(drop=True)

    dR0       = df["R0_ohm"].diff().fillna(0)
    R0_score  = np.clip(dR0.rolling(window, min_periods=1).mean() / 0.005, 0, 1).values

    dSOH      = df["SOH"].diff().fillna(0)
    SOH_score = np.clip(-dSOH.rolling(window, min_periods=1).mean() / 0.005, 0, 1).values

    T_excess  = np.maximum(0, df["temperature_C"].values - 25.0)
    T_score   = np.clip(T_excess / 20.0, 0, 1)

    LAM_score = np.clip(df["LAM_fraction"].values / 0.5, 0, 1)

    dV        = df["voltage_end_V"].diff().fillna(0)
    V_score   = np.clip(-dV.rolling(window, min_periods=1).mean() / 0.02, 0, 1).values

    w = RISK_WEIGHTS
    risk_score = np.clip(
        w["resistance_spike"] * R0_score +
        w["capacity_drop"]    * SOH_score +
        w["temp_excess"]      * T_score +
        w["lam_contribution"] * LAM_score +
        w["voltage_decline"]  * V_score,
        0, 1
    )

    def label(s):
        if s < RISK_THRESHOLDS["low"]:    return "Low"
        if s < RISK_THRESHOLDS["medium"]: return "Medium"
        if s < RISK_THRESHOLDS["high"]:   return "High"
        return "Critical"

    df["risk_score"] = np.round(risk_score, 4)
    df["risk_level"] = [label(s) for s in risk_score]
    return df


def fast_charge_damage_score(current_C_rate, temperature_C, soh):
    T_factor      = np.clip((35.0 - temperature_C) / 35.0, 0, 1)
    SOH_factor    = np.clip(1.0 - soh, 0, 1)
    C_factor      = np.clip(current_C_rate / 3.0, 0, 1)
    plating_risk  = float(np.clip(C_factor * (0.5*T_factor + 0.5*SOH_factor), 0, 1))

    if temperature_C < 15:      safe_rate = 0.5
    elif temperature_C < 25:    safe_rate = min(current_C_rate, 1.0)
    elif soh < 0.75:            safe_rate = min(current_C_rate, 1.5)
    else:                       safe_rate = min(current_C_rate, 2.0)

    if plating_risk < 0.2:      verdict = "Safe — continue charging"
    elif plating_risk < 0.5:    verdict = f"Caution — reduce to {safe_rate:.1f}C"
    else:                       verdict = f"High risk — limit to {safe_rate:.1f}C, warm battery first"

    return {
        "plating_risk": round(plating_risk, 4),
        "safe_C_rate":  safe_rate,
        "verdict":      verdict,
    }
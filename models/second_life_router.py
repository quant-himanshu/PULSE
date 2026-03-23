import numpy as np
import json
from datetime import datetime

SECOND_LIFE_APPS = {
    "EV_continue": {
        "soh_min": 0.80, "soh_max": 1.00, "rul_min_cycles": 30,
        "dominant_modes_ok": ["SEI"],
        "description": "Continue in EV service — healthy cell",
        "value_fraction": 1.00,
    },
    "grid_peak_shaving": {
        "soh_min": 0.70, "soh_max": 0.80, "rul_min_cycles": 15,
        "dominant_modes_ok": ["SEI", "LLI"],
        "description": "Grid peak shaving / solar storage",
        "value_fraction": 0.45,
    },
    "stationary_backup": {
        "soh_min": 0.60, "soh_max": 0.70, "rul_min_cycles": 8,
        "dominant_modes_ok": ["SEI", "LLI", "LAM"],
        "description": "Stationary backup power (UPS, telecom tower)",
        "value_fraction": 0.25,
    },
    "low_power_iot": {
        "soh_min": 0.50, "soh_max": 0.60, "rul_min_cycles": 3,
        "dominant_modes_ok": ["SEI", "LLI", "LAM"],
        "description": "Low-power IoT / sensor node backup",
        "value_fraction": 0.10,
    },
    "recycle": {
        "soh_min": 0.00, "soh_max": 0.50, "rul_min_cycles": 0,
        "dominant_modes_ok": ["SEI", "LLI", "LAM"],
        "description": "End-of-life — route to certified recycler",
        "value_fraction": 0.05,
    },
}


class SecondLifeRouter:
    def __init__(self, Q_nom_Ah=2.0, original_cost_usd=15.0):
        self.Q_nom         = Q_nom_Ah
        self.original_cost = original_cost_usd

    def _dominant_mode(self, sei_frac, lli_frac, lam_frac):
        fracs = {"SEI": sei_frac, "LLI": lli_frac, "LAM": lam_frac}
        return max(fracs, key=fracs.get)

    def _safety_check(self, soh, rul_cycles, dominant_mode, R0):
        flags = []
        if soh < 0.55 and dominant_mode == "LAM":
            flags.append({"severity": "CRITICAL", "action": "Quarantine immediately — LAM-dominated failure"})
        if rul_cycles < 5 and dominant_mode == "LLI":
            flags.append({"severity": "HIGH", "action": "Discontinue fast charging — lithium plating risk"})
        if R0 > 0.35:
            flags.append({"severity": "MEDIUM", "action": "Reduce operating temperature — SEI acceleration"})
        return flags

    def route(self, soh, rul_cycles, sei_frac, lli_frac, lam_frac,
              R0, temperature, cell_id="unknown", cycle_count=0):
        dominant_mode = self._dominant_mode(sei_frac, lli_frac, lam_frac)
        safety_flags  = self._safety_check(soh, rul_cycles, dominant_mode, R0)
        critical      = any(f["severity"] == "CRITICAL" for f in safety_flags)

        selected_app  = "recycle"
        selected_meta = SECOND_LIFE_APPS["recycle"]

        if not critical:
            for app_name, app in SECOND_LIFE_APPS.items():
                if app_name == "recycle":
                    continue
                if (app["soh_min"] <= soh <= app["soh_max"] and
                    rul_cycles >= app["rul_min_cycles"] and
                    dominant_mode in app["dominant_modes_ok"]):
                    selected_app  = app_name
                    selected_meta = app
                    break

        residual_value_usd  = round(self.original_cost * selected_meta["value_fraction"], 2)
        residual_energy_kwh = round(soh * self.Q_nom * 3.6 / 1000, 4)
        avoided_co2_kg      = round(residual_energy_kwh * 70 * selected_meta["value_fraction"], 3)

        return {
            "passport_version": "1.0",
            "eu_regulation":    "EU 2023/1542 Battery Regulation",
            "generated_at":     datetime.utcnow().isoformat() + "Z",
            "cell_id":          cell_id,
            "cycle_count":      cycle_count,
            "state_assessment": {
                "SOH": round(soh, 4), "RUL_cycles": rul_cycles,
                "dominant_mode": dominant_mode,
                "SEI_fraction": round(sei_frac, 4),
                "LLI_fraction": round(lli_frac, 4),
                "LAM_fraction": round(lam_frac, 4),
                "R0_ohm": round(R0, 5), "temperature_C": round(temperature, 2),
                "residual_energy_kWh": residual_energy_kwh,
            },
            "routing_decision": {
                "application":       selected_app,
                "description":       selected_meta["description"],
                "residual_value_usd": residual_value_usd,
                "avoided_CO2_kg":    avoided_co2_kg,
            },
            "safety_flags": safety_flags,
        }


def print_passport(passport):
    print("\n" + "="*55)
    print("  BATTERY DIGITAL PASSPORT")
    sa = passport["state_assessment"]
    rd = passport["routing_decision"]
    print(f"  Cell: {passport['cell_id']} | Cycle: {passport['cycle_count']}")
    print(f"  SOH: {sa['SOH']*100:.1f}% | RUL: {sa['RUL_cycles']} cycles")
    print(f"  Dominant mode: {sa['dominant_mode']}")
    print(f"  Routing: {rd['description']}")
    print(f"  Residual value: ${rd['residual_value_usd']} | CO2 avoided: {rd['avoided_CO2_kg']} kg")
    if passport["safety_flags"]:
        for flag in passport["safety_flags"]:
            print(f"  [{flag['severity']}] {flag['action']}")
    print("="*55)
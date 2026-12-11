"""
Backend/subsystem_diagnostics.py
==================================
Subsystem Diagnostics & Modular Engine Sensor Specifications for AeroHealth AI.
Provides metadata, health scoring, auto-detection, and virtual sensor synthesis
for user-selectable UAV engine auxiliary parameters.
"""

import numpy as np
import pandas as pd

# Core parameters that are always active
CORE_SENSORS = {
    "RPM": {
        "name": "Engine Speed",
        "unit": "RPM",
        "safe_min": 1000,
        "safe_max": 6000,
        "critical_min": 800,
        "critical_max": 6500,
        "min_disp": 0,
        "max_disp": 7500,
        "subsystem": "Powertrain"
    },
    "CHT": {
        "name": "Cylinder Head Temperature",
        "unit": "°C",
        "safe_min": 100,
        "safe_max": 190,
        "critical_min": 80,
        "critical_max": 200,
        "min_disp": 60,
        "max_disp": 260,
        "subsystem": "Thermal"
    },
    "Oil_Pressure": {
        "name": "Oil Pressure",
        "unit": "Bar",
        "safe_min": 3.0,
        "safe_max": 5.5,
        "critical_min": 2.5,
        "critical_max": 6.5,
        "min_disp": 0.0,
        "max_disp": 8.0,
        "subsystem": "Lubrication"
    }
}

# 6 Modular Auxiliary Sensors (User-selectable / On user's wish)
AUXILIARY_SENSORS = {
    "EGT": {
        "name": "Exhaust Gas Temperature",
        "unit": "°C",
        "safe_min": 650.0,
        "safe_max": 850.0,
        "critical_min": 550.0,
        "critical_max": 900.0,
        "min_disp": 400.0,
        "max_disp": 1000.0,
        "default_nominal": 760.0,
        "subsystem": "Combustion",
        "desc": "Air-Fuel mixture quality and thermal exhaust balance."
    },
    "Oil_Temperature": {
        "name": "Oil Temperature",
        "unit": "°C",
        "safe_min": 75.0,
        "safe_max": 115.0,
        "critical_min": 60.0,
        "critical_max": 125.0,
        "min_disp": 40.0,
        "max_disp": 150.0,
        "default_nominal": 95.0,
        "subsystem": "Lubrication",
        "desc": "Viscosity stability and lubricant thermal degradation."
    },
    "Fuel_Flow": {
        "name": "Fuel Flow Rate",
        "unit": "L/h",
        "safe_min": 12.0,
        "safe_max": 26.0,
        "critical_min": 8.0,
        "critical_max": 30.0,
        "min_disp": 0.0,
        "max_disp": 35.0,
        "default_nominal": 18.5,
        "subsystem": "Fuel System",
        "desc": "Specific fuel burn rate and injector delivery consistency."
    },
    "Vibration": {
        "name": "Vibration Signature (RMS)",
        "unit": "g",
        "safe_min": 0.1,
        "safe_max": 1.6,
        "critical_min": 0.0,
        "critical_max": 2.4,
        "min_disp": 0.0,
        "max_disp": 3.0,
        "default_nominal": 0.75,
        "subsystem": "Mechanical",
        "desc": "Bearing health, shaft balance, and structural vibration harmonics."
    },
    "Battery_Voltage": {
        "name": "Battery / Alternator Voltage",
        "unit": "V",
        "safe_min": 26.0,
        "safe_max": 28.8,
        "critical_min": 24.0,
        "critical_max": 31.0,
        "min_disp": 20.0,
        "max_disp": 34.0,
        "default_nominal": 28.1,
        "subsystem": "Electrical",
        "desc": "Avionics bus stability and engine alternator charge state."
    },
    "Injection_Timing": {
        "name": "Injection Timing",
        "unit": "° BTDC",
        "safe_min": 18.0,
        "safe_max": 28.0,
        "critical_min": 15.0,
        "critical_max": 32.0,
        "min_disp": 10.0,
        "max_disp": 35.0,
        "default_nominal": 23.5,
        "subsystem": "Combustion",
        "desc": "Electronic fuel injection advance angle before top dead center."
    }
}


def normalize_column_name(col_name: str) -> str:
    """Matches raw column names to canonical sensor keys, including units and engineering abbreviations."""
    cleaned = col_name.strip().lower().replace(" ", "_").replace("-", "_")
    
    mapping = {
        # Core 3: RPM
        "rpm": "RPM",
        "engine_speed": "RPM",
        "enginespeed": "RPM",
        
        # Core 3: CHT (Cylinder Head Temperature / Engine Temp)
        "cht": "CHT",
        "cht_c": "CHT",
        "cht_deg_c": "CHT",
        "engine_temperature": "CHT",
        "engine_temp": "CHT",
        "engine_temp_c": "CHT",
        "cylinder_head_temp": "CHT",
        "cylinder_head_temp_c": "CHT",
        "cylinder_head_temperature": "CHT",
        "cylinderheadtemperature": "CHT",
        
        # Core 3: Oil Pressure
        "oil_pressure": "Oil_Pressure",
        "oil_pressure_psi": "Oil_Pressure",
        "oil_pressure_bar": "Oil_Pressure",
        "oil_press": "Oil_Pressure",
        "oil_press_psi": "Oil_Pressure",
        "oil_press_bar": "Oil_Pressure",
        "oil_p": "Oil_Pressure",
        "oilpressure": "Oil_Pressure",
        
        # Auxiliary 1: EGT
        "egt": "EGT",
        "egt_c": "EGT",
        "egt_deg_c": "EGT",
        "exhaust_gas_temp": "EGT",
        "exhaust_gas_temp_c": "EGT",
        "exhaust_gas_temperature": "EGT",
        "exhausttemp": "EGT",
        
        # Auxiliary 2: Oil Temperature
        "oil_temperature": "Oil_Temperature",
        "oil_temp": "Oil_Temperature",
        "oil_temp_c": "Oil_Temperature",
        "oil_temperature_c": "Oil_Temperature",
        "oil_temp_deg_c": "Oil_Temperature",
        "oil_t": "Oil_Temperature",
        "oiltemperature": "Oil_Temperature",
        
        # Auxiliary 3: Fuel Flow
        "fuel_flow": "Fuel_Flow",
        "fuel_flow_rate": "Fuel_Flow",
        "fuel_flow_gph": "Fuel_Flow",
        "fuel_flow_lph": "Fuel_Flow",
        "fuel_flow_l_h": "Fuel_Flow",
        "ff": "Fuel_Flow",
        "fuelflow": "Fuel_Flow",
        
        # Auxiliary 4: Vibration
        "vibration": "Vibration",
        "vibration_ips": "Vibration",
        "vibe": "Vibration",
        "vib_rms": "Vibration",
        "vibration_rms": "Vibration",
        "vibration_g": "Vibration",
        "vibration_rms_g": "Vibration",
        
        # Auxiliary 5: Battery / Alternator Voltage
        "battery_voltage": "Battery_Voltage",
        "battery_voltage_v": "Battery_Voltage",
        "battery_v": "Battery_Voltage",
        "battery": "Battery_Voltage",
        "bus_voltage": "Battery_Voltage",
        "bus_v": "Battery_Voltage",
        "voltage": "Battery_Voltage",
        
        # Auxiliary 6: Injection Timing
        "injection_timing": "Injection_Timing",
        "injection_timing_deg": "Injection_Timing",
        "inj_timing": "Injection_Timing",
        "inj_timing_deg": "Injection_Timing",
        "timing": "Injection_Timing",
        "injectiontiming": "Injection_Timing"
    }
    return mapping.get(cleaned, col_name)


def detect_available_sensors(df: pd.DataFrame) -> dict:
    """
    Analyzes DataFrame columns to detect which core and auxiliary sensors are present.
    Returns a dict with 'core_present' (list) and 'aux_present' (list).
    """
    canonical_cols = {normalize_column_name(c): c for c in df.columns}
    
    core_present = [s for s in CORE_SENSORS if s in canonical_cols]
    aux_present = [s for s in AUXILIARY_SENSORS if s in canonical_cols]
    
    return {
        "core_present": core_present,
        "aux_present": aux_present,
        "column_mapping": canonical_cols
    }


def standardize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renames columns in the DataFrame to their canonical names if matched,
    performs unit harmonization (e.g. PSI -> Bar), and ensures mandatory
    core columns are present with nominal baseline defaults if missing.
    """
    df_out = df.copy()
    rename_map = {}
    for col in df_out.columns:
        canonical = normalize_column_name(col)
        if canonical in CORE_SENSORS or canonical in AUXILIARY_SENSORS:
            if canonical not in rename_map.values():
                rename_map[col] = canonical

    df_out = df_out.rename(columns=rename_map)

    # Unit harmonization for Oil_Pressure: if values are in PSI (mean > 15), convert to Bar (1 PSI = 0.0689476 Bar)
    if "Oil_Pressure" in df_out.columns and pd.api.types.is_numeric_dtype(df_out["Oil_Pressure"]):
        if df_out["Oil_Pressure"].mean() > 15.0:
            df_out["Oil_Pressure"] = (df_out["Oil_Pressure"] * 0.0689476).round(2)

    # Unit harmonization for Fuel_Flow: if original column was GPH, convert to L/h (1 GPH = 3.78541 L/h)
    had_gph = any("gph" in str(col).lower() for col in df.columns)
    if had_gph and "Fuel_Flow" in df_out.columns and pd.api.types.is_numeric_dtype(df_out["Fuel_Flow"]):
        if df_out["Fuel_Flow"].mean() < 12.0:
            df_out["Fuel_Flow"] = (df_out["Fuel_Flow"] * 3.78541).round(1)

    # Core parameters safety guarantee: Ensure RPM, CHT, Oil_Pressure exist
    if "CHT" not in df_out.columns:
        for temp_cand in ["Engine_Temp_C", "Engine_Temp", "engine_temperature", "Temperature"]:
            if temp_cand in df_out.columns:
                df_out["CHT"] = df_out[temp_cand]
                break

    # If any mandatory core parameter is still missing, synthesize nominal baseline values
    if "RPM" not in df_out.columns:
        df_out["RPM"] = 5200.0
    if "CHT" not in df_out.columns:
        df_out["CHT"] = 165.0
    if "Oil_Pressure" not in df_out.columns:
        df_out["Oil_Pressure"] = 4.8

    return df_out


def synthesize_virtual_sensors(df: pd.DataFrame, requested_aux_sensors: list, seed: int = 42) -> pd.DataFrame:
    """
    Physics-informed Digital Twin sensor estimator.
    If the dataset only has core parameters (RPM, CHT, Oil_Pressure), but the user
    requested specific auxiliary sensors, this synthesizes realistic, correlated
    telemetry so the user can experience the full engine model without data errors.
    """
    df_out = df.copy()
    np.random.seed(seed)
    n = len(df_out)
    
    # Base reference arrays
    rpm = df_out["RPM"].to_numpy() if "RPM" in df_out.columns else np.full(n, 5200.0)
    cht = df_out["CHT"].to_numpy() if "CHT" in df_out.columns else np.full(n, 165.0)
    oil_p = df_out["Oil_Pressure"].to_numpy() if "Oil_Pressure" in df_out.columns else np.full(n, 4.8)
    
    # Normalized load factor (0.0 to 1.0)
    load = np.clip((rpm - 2000.0) / 4500.0, 0.1, 1.0)
    
    for sensor in requested_aux_sensors:
        if sensor in df_out.columns and not df_out[sensor].isnull().all():
            # Sensor is already genuinely present in the data!
            continue
            
        if sensor == "EGT":
            base_egt = 640.0 + (load * 160.0) + ((cht - 160.0) * 0.6)
            noise = np.random.normal(0, 4.0, n)
            df_out["EGT"] = np.round(np.clip(base_egt + noise, 550.0, 920.0), 1)
            
        elif sensor == "Oil_Temperature":
            base_oil_t = 70.0 + (cht * 0.18) + (np.maximum(0, 5.0 - oil_p) * 4.0)
            noise = np.random.normal(0, 1.2, n)
            df_out["Oil_Temperature"] = np.round(np.clip(base_oil_t + noise, 60.0, 130.0), 1)
            
        elif sensor == "Fuel_Flow":
            base_ff = 8.0 + (np.power(rpm / 5200.0, 2.2) * 11.5)
            noise = np.random.normal(0, 0.35, n)
            df_out["Fuel_Flow"] = np.round(np.clip(base_ff + noise, 4.0, 32.0), 2)
            
        elif sensor == "Vibration":
            base_vib = 0.45 + (np.power(rpm / 5200.0, 1.6) * 0.42)
            noise = np.random.normal(0, 0.08, n)
            df_out["Vibration"] = np.round(np.clip(base_vib + noise, 0.15, 2.6), 3)
            
        elif sensor == "Battery_Voltage":
            alt_running = np.where(rpm > 1500, 28.15, 24.5)
            noise = np.random.normal(0, 0.08, n)
            df_out["Battery_Voltage"] = np.round(np.clip(alt_running + noise, 22.0, 29.5), 2)
            
        elif sensor == "Injection_Timing":
            base_timing = 19.5 + ((rpm - 3000.0) / 3500.0) * 6.5
            noise = np.random.normal(0, 0.25, n)
            df_out["Injection_Timing"] = np.round(np.clip(base_timing + noise, 16.0, 30.0), 1)
            
    return df_out


def evaluate_auxiliary_health(df: pd.DataFrame, active_aux_sensors: list) -> dict:
    """
    Evaluates statistics, limit violations, and individual health scores
    for any active auxiliary sensors.
    """
    results = {}
    if not active_aux_sensors:
        return results
        
    total_records = len(df)
    if total_records == 0:
        return results
        
    for sensor in active_aux_sensors:
        if sensor not in df.columns:
            continue
            
        series = pd.to_numeric(df[sensor], errors="coerce").dropna()
        if series.empty:
            continue
            
        meta = AUXILIARY_SENSORS.get(sensor, {})
        safe_min = meta.get("safe_min", -99999)
        safe_max = meta.get("safe_max", 99999)
        crit_min = meta.get("critical_min", -99999)
        crit_max = meta.get("critical_max", 99999)
        
        crit_count = int(((series < crit_min) | (series > crit_max)).sum())
        warn_count = int((((series < safe_min) & (series >= crit_min)) | ((series > safe_max) & (series <= crit_max))).sum())
        
        warn_rate = warn_count / total_records
        crit_rate = crit_count / total_records
        
        sensor_health = max(0.0, round(100.0 - (warn_rate * 30.0) - (crit_rate * 70.0), 1))
        
        status = "HEALTHY"
        if crit_count > 0 or sensor_health < 50:
            status = "CRITICAL"
        elif warn_count > 0 or sensor_health < 85:
            status = "WARNING"
            
        results[sensor] = {
            "name": meta.get("name", sensor),
            "unit": meta.get("unit", ""),
            "subsystem": meta.get("subsystem", "General"),
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "warning_count": warn_count,
            "critical_count": crit_count,
            "health_score": sensor_health,
            "status": status
        }
        
    return results

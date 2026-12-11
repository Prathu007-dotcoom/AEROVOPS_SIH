"""
services/simulator.py
=====================
Real-time dynamic engine sensor simulator with realistic degradation and failure injection.

Simulates smooth flight dynamics, throttle changes, and physics-correlated sensor responses.
Supports live failure injection with progressive multi-stage escalation.
"""

import time
import numpy as np
from typing import Dict, Any, Optional


class EngineSimulator:
    """
    Simulates continuous live engine telemetry with smooth physical dynamics
    and controlled fault injection modes.
    """

    def __init__(self, engine_id: str = "ENG-ROT-101", tick_rate_sec: float = 1.0):
        self.engine_id = engine_id
        self.tick_rate_sec = tick_rate_sec
        self.step_count = 0
        self.is_running = False

        # Baseline physical state
        self.throttle = 65.0
        self.ambient_temp = 20.0
        self.ambient_press = 95.0

        # Dynamic state
        self.rpm = 4200.0
        self.engine_temp = 92.0
        self.oil_pressure = 4.2
        self.oil_temp = 96.0
        self.fuel_pressure = 3.15
        self.fuel_flow = 18.5
        self.egt = 740.0
        self.vibration = 0.95
        self.intake_pressure = 105.0

        # Fault Injection State
        self.active_failure: str = "NONE"   # NONE, OVERHEATING, LOW_OIL_PRESSURE, FUEL_SYSTEM, BEARING_VIBRATION, MISFIRE
        self.failure_intensity: float = 0.0 # Ramps from 0.0 to 1.0

    def start(self):
        self.is_running = True
        self.step_count = 0

    def stop(self):
        self.is_running = False

    def inject_failure(self, failure_type: str):
        """Trigger progressive failure injection."""
        self.active_failure = failure_type
        self.failure_intensity = 0.05

    def clear_failure(self):
        self.active_failure = "NONE"
        self.failure_intensity = 0.0

    def step(self) -> Dict[str, Any]:
        """
        Advances the engine simulation by one time step and returns the 12-sensor telemetry packet.
        """
        self.step_count += 1

        # Smooth throttle oscillation to simulate realistic UAV cruise adjustments
        throttle_jitter = np.sin(self.step_count * 0.08) * 4.0
        self.throttle = float(np.clip(65.0 + throttle_jitter, 30.0, 95.0))
        engine_load = float(self.throttle * 1.02)

        # Baseline target physics
        target_rpm = 2200.0 + self.throttle * 32.0 + np.random.normal(0, 15.0)
        target_temp = 82.0 + (engine_load / 100.0) * 20.0
        target_oil_press = 2.8 + (target_rpm / 5000.0) * 1.6
        target_egt = 690.0 + (engine_load / 100.0) * 105.0
        target_fuel_flow = 12.0 + (self.throttle / 100.0) * 16.0
        target_vibe = 0.6 + (target_rpm / 5500.0) * 0.6

        # Inertial smoothing toward target
        alpha = 0.15
        self.rpm += alpha * (target_rpm - self.rpm) + np.random.normal(0, 8.0)
        self.engine_temp += alpha * (target_temp - self.engine_temp) + np.random.normal(0, 0.2)
        self.oil_pressure += alpha * (target_oil_press - self.oil_pressure) + np.random.normal(0, 0.02)
        self.oil_temp += alpha * ((self.engine_temp + 6.0) - self.oil_temp) + np.random.normal(0, 0.2)
        self.fuel_pressure = 3.15 + np.random.normal(0, 0.02)
        self.fuel_flow += alpha * (target_fuel_flow - self.fuel_flow) + np.random.normal(0, 0.1)
        self.egt += alpha * (target_egt - self.egt) + np.random.normal(0, 2.0)
        self.vibration += alpha * (target_vibe - self.vibration) + np.random.normal(0, 0.04)
        self.intake_pressure = 80.0 + (self.throttle / 100.0) * 45.0 + np.random.normal(0, 0.4)

        # Progressive Failure Escalation
        if self.active_failure != "NONE":
            # Ramp intensity smoothly per tick
            self.failure_intensity = float(min(1.0, self.failure_intensity + 0.04))
            p = self.failure_intensity

            if self.active_failure == "OVERHEATING":
                # Temperature steadily climbs (e.g. 90 -> 92 -> 95 -> 98 -> 105 -> 125°C)
                self.engine_temp += p * 38.0
                self.oil_temp += p * 25.0
                self.oil_pressure -= p * 0.8

            elif self.active_failure == "LOW_OIL_PRESSURE":
                # Oil pressure progressively collapses
                self.oil_pressure = max(0.8, self.oil_pressure - p * 3.2)
                self.oil_temp += p * 28.0
                self.vibration += p * 1.5

            elif self.active_failure == "FUEL_SYSTEM":
                # Fuel pressure drop & flow starvation causing lean spike
                self.fuel_pressure = max(1.1, self.fuel_pressure - p * 1.8)
                self.fuel_flow = max(4.0, self.fuel_flow - p * 11.0)
                self.egt += p * 110.0   # lean burn temperature rise
                self.rpm += np.random.normal(0, p * 140.0)  # RPM hunting

            elif self.active_failure == "BEARING_VIBRATION":
                # High frequency vibration escalates exponentially
                self.vibration += (p ** 1.6) * 4.5
                self.oil_temp += p * 16.0
                self.rpm += np.random.normal(0, p * 60.0)

            elif self.active_failure == "MISFIRE":
                # Cylinder misfire: EGT drops, RPM stumbles, vibration shakes
                self.egt -= p * 180.0
                self.rpm -= p * 550.0 + np.random.normal(0, p * 80.0)
                self.vibration += p * 2.8
                self.fuel_flow += p * 3.5

        return {
            "step": self.step_count,
            "engine_id": self.engine_id,
            "operating_hours": round(250.0 + (self.step_count * self.tick_rate_sec / 3600.0), 3),
            "RPM": round(float(self.rpm), 1),
            "engine_temperature": round(float(self.engine_temp), 2),
            "oil_pressure": round(float(self.oil_pressure), 2),
            "oil_temperature": round(float(self.oil_temp), 2),
            "fuel_pressure": round(float(self.fuel_pressure), 2),
            "fuel_flow": round(float(self.fuel_flow), 2),
            "EGT": round(float(self.egt), 1),
            "vibration": round(float(self.vibration), 2),
            "throttle": round(float(self.throttle), 1),
            "intake_pressure": round(float(self.intake_pressure), 2),
            "ambient_temperature": round(float(self.ambient_temp), 1),
            "ambient_pressure": round(float(self.ambient_press), 1),
            "load": round(float(engine_load), 1),
            "active_injected_failure": self.active_failure,
            "failure_intensity": round(float(self.failure_intensity), 2),
        }

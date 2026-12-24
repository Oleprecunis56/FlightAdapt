"""Small, reproducible trajectory generator for pipeline development.

This is a deliberately simple point-mass toy model, not a design or flight
simulation tool. Its job is to create varied sequences for testing the ML
pipeline until a user supplies a better documented simulator or logs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["ax_mps2", "ay_mps2", "az_mps2", "gx_rps", "gy_rps", "gz_rps", "altitude_m", "vertical_speed_mps"]


def make_flight(seed: int, domain: str, dt: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = domain == "real"
    duration = rng.uniform(17, 26) if target else rng.uniform(15, 23)
    n = int(duration / dt)
    t = np.arange(n) * dt
    thrust_time = rng.uniform(2.0, 3.2) * (1.12 if target else 1.0)
    burn = max(8, int(thrust_time / dt))
    mass = rng.uniform(0.75, 1.45)
    thrust = rng.uniform(17, 29) * (0.91 if target else 1.0)
    drag = rng.uniform(0.0007, 0.0015) * (1.25 if target else 1.0)
    wind = rng.normal(0, 0.8 if target else 0.35)

    altitude = np.zeros(n)
    velocity = np.zeros(n)
    accel = np.zeros(n)
    lateral = np.zeros(n)
    for i in range(1, n):
        thrust_now = thrust * (1 - 0.18 * i / burn) if i < burn else 0.0
        drag_force = drag * velocity[i - 1] * abs(velocity[i - 1])
        accel[i] = thrust_now / mass - 9.80665 - drag_force
        if velocity[i - 1] <= 0 and i >= burn:
            accel[i] = 0
        velocity[i] = max(-8.0, velocity[i - 1] + accel[i] * dt)
        altitude[i] = max(0.0, altitude[i - 1] + velocity[i] * dt)
        lateral[i] = wind + 0.35 * np.sin(t[i] * rng.uniform(0.3, 0.8))

    # Sensor noise, bias and slow drift intentionally differ in the target domain.
    noise = 0.20 if target else 0.08
    drift = np.linspace(0, rng.normal(0, 0.12 if target else 0.04), n)
    ax = lateral + rng.normal(0, noise, n)
    ay = 0.15 * lateral + rng.normal(0, noise, n)
    az = accel + 9.80665 + rng.normal(0, noise * 1.8, n) + drift
    gx = np.gradient(lateral, dt) * 0.025 + rng.normal(0, noise * 0.03, n)
    gy = np.sin(t * 0.7) * 0.01 + rng.normal(0, noise * 0.03, n)
    gz = np.gradient(lateral, dt) * 0.04 + rng.normal(0, noise * 0.03, n)
    baro_bias = rng.normal(0, 2.5 if target else 0.6)
    altitude_obs = altitude + baro_bias + drift * 12 + rng.normal(0, noise * 3, n)
    speed_obs = velocity + drift + rng.normal(0, noise * 0.7, n)
    return pd.DataFrame({"time_s": t, "ax_mps2": ax, "ay_mps2": ay, "az_mps2": az,
                         "gx_rps": gx, "gy_rps": gy, "gz_rps": gz,
                         "altitude_m": altitude_obs, "vertical_speed_mps": speed_obs})


def generate_dataset(out: str | Path, sim_flights: int = 80, real_flights: int = 12, seed: int = 7) -> None:
    out = Path(out)
    for domain, count, offset in (("sim", sim_flights, 0), ("real", real_flights, 100_000)):
        folder = out / domain
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            make_flight(seed + offset + i, domain).to_csv(folder / f"flight_{i:04d}.csv", index=False)
    (out / "DATASET_NOTICE.txt").write_text(
        "Both partitions are synthetic. 'real' means target-domain style only; it is not measured flight data.\n"
        "Do not describe these samples as real flight telemetry.\n", encoding="utf-8")

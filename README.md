# FlightAdapt

**A sim-to-flight learning benchmark for rocket telemetry.** FlightAdapt asks a concrete research question: when a temporal model is trained on varied simulated flights, how much does a small amount of real telemetry help it predict the next short window of sensor readings?

The first release is intentionally a research and post-flight analysis tool. It generates reproducible synthetic telemetry, trains a small GRU forecaster on the simulated domain, and compares zero-shot, fine-tuned, and frozen-encoder adaptation on held-out flights. It does not control a vehicle.

## Why this is more than a demo

- **Domain randomization:** simulator parameters and sensor imperfections vary by flight.
- **Flight-level splits:** train/validation/test splits happen by complete trajectory, avoiding windows from one flight leaking across splits.
- **Adaptation comparison:** zero-shot transfer, full fine-tuning, and a frozen encoder with a newly fitted prediction head.
- **Uncertainty-aware evaluation:** report errors by channel and horizon, plus an empirical interval-coverage diagnostic.
- **Reproducibility:** fixed seeds, explicit configuration, raw CSV artifacts, and machine-readable metrics.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
flightadapt generate --out data/generated --sim-flights 80 --real-flights 12
flightadapt run --data data/generated --out artifacts/run-001
```

The generated `real` partition is a **synthetic target domain** with a different sensor and dynamics profile. It is not real flight data. The CLI prints this clearly so benchmark results are not misrepresented.

## Bring your own data

CSV files use one row per timestamp and these required columns:

```text
time_s,ax_mps2,ay_mps2,az_mps2,gx_rps,gy_rps,gz_rps,altitude_m,vertical_speed_mps
```

`time_s` must be increasing within each file. Values should be in SI units; accelerometer and gyro are body-frame measurements. Each file is one complete flight. Keep a separate directory for each domain (`sim/` and `real/`) and do not split one flight across domains. You can point `flightadapt run` at a generated dataset first, then replace the CSVs with your own after checking their units and channel conventions.

## Commands

```bash
flightadapt generate --out data/generated --sim-flights 80 --real-flights 12 --seed 7
flightadapt run --data data/generated --out artifacts/run-001 --epochs 20
```

The run writes `metrics.json`, model checkpoints, and a concise report. Metrics include next-window MAE/RMSE by signal and forecast horizon. Results are descriptive; a small or synthetic dataset cannot establish real-world flight performance.

## Roadmap

1. Replace the starter simulator with a documented higher-fidelity trajectory source and add provenance for every generated parameter.
2. Add real-flight adapters for common logger formats and clock alignment.
3. Add calibration plots and uncertainty methods that remain meaningful under domain shift.
4. Add a separate acoustic/vibration branch for bench motor diagnostics, sharing the experiment and dataset tooling.

## Safety and scope

FlightAdapt evaluates prediction on recorded or synthetic telemetry. It does not output actuator commands, guidance, or control recommendations. Treat predictions as research artifacts, validate sensor units and data quality, and do not use model output as a flight safety system.

## License

MIT. See [LICENSE](LICENSE).

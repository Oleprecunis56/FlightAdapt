"""Training and evaluation routines for the sim-to-target experiment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import WindowDataset, load_flights, stats
from .model import GRUForecaster
from .simulate import CHANNELS


def split_flights(flights: list[np.ndarray], seed: int) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    if len(flights) < 3:
        raise ValueError("Each domain needs at least 3 flight files for flight-level train/val/test splits")
    ids = np.random.default_rng(seed).permutation(len(flights))
    n_test = max(1, round(len(ids) * 0.2))
    n_val = max(1, round(len(ids) * 0.2))
    test_ids, val_ids, train_ids = ids[:n_test], ids[n_test:n_test + n_val], ids[n_test + n_val:]
    if not len(train_ids):
        train_ids = val_ids[:1]
        val_ids = val_ids[1:]
    return ([flights[i] for i in train_ids], [flights[i] for i in val_ids], [flights[i] for i in test_ids])


def _loader(flights, mean, std, context, horizon, shuffle):
    return DataLoader(WindowDataset(flights, mean, std, context, horizon), batch_size=64, shuffle=shuffle)


def _train(model, loader, epochs, lr, device):
    model.to(device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


@torch.no_grad()
def _evaluate(model, loader, mean, std, device):
    model.eval()
    preds, truth = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).cpu().numpy())
        truth.append(y.numpy())
    p = np.concatenate(preds) * std[None, None, :] + mean[None, None, :]
    y = np.concatenate(truth) * std[None, None, :] + mean[None, None, :]
    err = p - y
    return {"mae_by_channel": dict(zip(CHANNELS, np.mean(np.abs(err), axis=(0, 1)).tolist())),
            "rmse_by_channel": dict(zip(CHANNELS, np.sqrt(np.mean(err ** 2, axis=(0, 1))).tolist())),
            "mae_by_horizon_step": np.mean(np.abs(err), axis=(0, 2)).tolist(),
            "empirical_p90_abs_error_by_channel": dict(zip(CHANNELS, np.quantile(np.abs(err), .9, axis=(0, 1)).tolist()))}


def run(data_dir: str | Path, out_dir: str | Path, epochs: int = 20, seed: int = 7,
        context: int = 32, horizon: int = 8) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sim_train, sim_val, sim_test = split_flights(load_flights(Path(data_dir) / "sim"), seed)
    real_train, real_val, real_test = split_flights(load_flights(Path(data_dir) / "real"), seed + 1)
    mean, std = stats(sim_train)
    sim_train_loader = _loader(sim_train, mean, std, context, horizon, True)
    sim_val_loader = _loader(sim_val, mean, std, context, horizon, False)
    real_train_loader = _loader(real_train, mean, std, context, horizon, True)
    real_test_loader = _loader(real_test, mean, std, context, horizon, False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    source = GRUForecaster(horizon=horizon)
    _train(source, sim_train_loader, epochs, 1e-3, device)
    torch.save(source.state_dict(), out / "source.pt")
    zero = _evaluate(source, real_test_loader, mean, std, device)

    full = GRUForecaster(horizon=horizon)
    full.load_state_dict(source.state_dict())
    _train(full, real_train_loader, max(1, epochs // 3), 2e-4, device)
    torch.save(full.state_dict(), out / "finetuned.pt")
    adapted = _evaluate(full, real_test_loader, mean, std, device)

    frozen = GRUForecaster(horizon=horizon)
    frozen.load_state_dict(source.state_dict())
    for p in frozen.encoder.parameters():
        p.requires_grad = False
    _train(frozen, real_train_loader, max(1, epochs // 2), 5e-4, device)
    torch.save(frozen.state_dict(), out / "frozen_encoder.pt")
    frozen_metrics = _evaluate(frozen, real_test_loader, mean, std, device)
    source_val = _evaluate(source, sim_val_loader, mean, std, device)
    report = {"notice": "Generated starter data are synthetic; target-domain results are not real flight performance.",
              "seed": seed, "device": device, "context_rows": context, "forecast_rows": horizon,
              "sim_validation": source_val, "target_test": {"zero_shot": zero, "full_finetune": adapted, "frozen_encoder_head": frozen_metrics}}
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "normalization.json").write_text(json.dumps({"channels": CHANNELS, "mean": mean.tolist(), "std": std.tolist()}, indent=2), encoding="utf-8")
    return report

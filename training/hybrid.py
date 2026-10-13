"""Extra Trees + Fourier residual MLP ensemble (the 0-30 deg accuracy reference).

Ported from outputs/multi_scattering_model_report_20260913/evaluate_modern_models.py
(FourierResidualMLP, fit_neural, optimal_blend_weight). Torch stays inside
``training/``; the shipped package never imports it.

Differences from the reference, none of which change the model definition:
- Mini-batches are drawn from tensors kept on the device (no DataLoader), so the
  shuffle order differs from the reference run.
- Deterministic torch algorithms are requested for reproducibility.
"""
from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import dataclass, field

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn

from training.data import FEATURES, TARGET, cv_folds
from training.metrics import metrics
from training.models import fit_extra_trees, grouped_inner_split

_MEASURED = FEATURES.index("measured_od")
OD_RANGE = (0.0, 8.0)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class DenseMLP(nn.Module):
    def __init__(self, input_dim: int, widths: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in widths:
            layers.extend(
                [nn.Linear(previous, width), nn.GELU(), nn.LayerNorm(width), nn.Dropout(dropout)]
            )
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class FourierFeatures(nn.Module):
    def __init__(self, frequencies: tuple[float, ...]) -> None:
        super().__init__()
        self.register_buffer("frequencies", torch.tensor(frequencies, dtype=torch.float32))

    @property
    def multiplier(self) -> int:
        return 1 + 2 * int(self.frequencies.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = math.pi * x.unsqueeze(-1) * self.frequencies
        trig = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        return torch.cat((x, trig.flatten(start_dim=1)), dim=1)


class FourierResidualMLP(nn.Module):
    def __init__(self, input_dim: int, width: int = 96, dropout: float = 0.02) -> None:
        super().__init__()
        self.fourier = FourierFeatures((0.5, 1.0, 2.0))
        expanded = input_dim * self.fourier.multiplier
        self.network = DenseMLP(expanded, (width, width, width // 2), dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(self.fourier(x))


@dataclass
class NeuralEnsemble:
    """Fourier residual MLPs predicting correction = true_od - measured_od."""

    x_scaler: StandardScaler
    target_mean: float
    target_scale: float
    networks: list[nn.Module]
    device: str
    best_epochs: list[int]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        x = self.x_scaler.transform(X.astype(np.float32)).astype(np.float32)
        tensor = torch.from_numpy(x).to(self.device)
        preds = []
        for network in self.networks:
            network.eval()
            with torch.inference_mode():
                normalized = network(tensor).detach().cpu().numpy().astype(float)
            preds.append(normalized * self.target_scale + self.target_mean + X[:, _MEASURED])
        return np.mean(np.vstack(preds), axis=0).clip(*OD_RANGE)


def fit_neural(
    train: pd.DataFrame,
    seeds: tuple[int, ...],
    split_seed: int,
    device: str | None = None,
    max_epochs: int = 450,
    patience: int = 45,
    batch_size: int = 512,
    learning_rate: float = 1.0e-3,
    weight_decay: float = 2.0e-5,
) -> NeuralEnsemble:
    device = device or default_device()
    torch.use_deterministic_algorithms(True, warn_only=True)
    fit_idx, valid_idx = grouped_inner_split(train, split_seed)
    inner_fit, inner_valid = train.iloc[fit_idx], train.iloc[valid_idx]

    x_scaler = StandardScaler().fit(inner_fit[FEATURES].to_numpy(dtype=np.float32))
    x_fit = x_scaler.transform(inner_fit[FEATURES].to_numpy(dtype=np.float32)).astype(np.float32)
    x_val = x_scaler.transform(inner_valid[FEATURES].to_numpy(dtype=np.float32)).astype(np.float32)
    y_fit = (inner_fit[TARGET] - inner_fit["measured_od"]).to_numpy(dtype=np.float32)
    y_val = (inner_valid[TARGET] - inner_valid["measured_od"]).to_numpy(dtype=np.float32)
    target_mean, target_scale = float(np.mean(y_fit)), float(np.std(y_fit))

    xf = torch.from_numpy(x_fit).to(device)
    yf = torch.from_numpy(((y_fit - target_mean) / target_scale).astype(np.float32)).to(device)
    xv = torch.from_numpy(x_val).to(device)
    yv = torch.from_numpy(((y_val - target_mean) / target_scale).astype(np.float32)).to(device)
    n = len(xf)

    networks: list[nn.Module] = []
    best_epochs: list[int] = []
    for seed in seeds:
        set_seed(seed + split_seed)
        network = FourierResidualMLP(len(FEATURES), width=96, dropout=0.02).to(device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=12, min_lr=2.0e-5
        )
        loss_fn = nn.SmoothL1Loss(beta=0.20)
        generator = torch.Generator().manual_seed(seed + split_seed)
        best_loss, best_state, best_epoch, stale = math.inf, None, 0, 0
        for epoch in range(1, max_epochs + 1):
            network.train()
            order = torch.randperm(n, generator=generator).to(device)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(network(xf[idx]), yf[idx])
                loss.backward()
                optimizer.step()
            network.eval()
            with torch.inference_mode():
                valid_loss = float(torch.mean((network(xv) - yv) ** 2).item())
            scheduler.step(valid_loss)
            if valid_loss < best_loss - 1.0e-7:
                best_loss, best_epoch, stale = valid_loss, epoch, 0
                best_state = copy.deepcopy(network.state_dict())
            else:
                stale += 1
            if stale >= patience:
                break
        if best_state is None:
            raise RuntimeError("Neural training did not produce a valid checkpoint")
        network.load_state_dict(best_state)
        network.eval()
        networks.append(network)
        best_epochs.append(best_epoch)
    return NeuralEnsemble(x_scaler, target_mean, target_scale, networks, device, best_epochs)


def optimal_blend_weight(y: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    """Least-squares weight w for w*first + (1-w)*second, clipped to [0, 1]."""
    delta = first - second
    denominator = float(np.dot(delta, delta))
    if denominator == 0.0:
        return 0.5
    return float(np.clip(np.dot(y - second, delta) / denominator, 0.0, 1.0))


@dataclass
class HybridModel:
    tree: ExtraTreesRegressor
    neural: NeuralEnsemble
    blend_weight: float  # weight on Extra Trees
    cv: dict = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        w = self.blend_weight
        return (w * self.tree.predict(X) + (1.0 - w) * self.neural.predict(X)).clip(*OD_RANGE)


def fit_hybrid(
    train: pd.DataFrame,
    seed: int,
    n_splits: int = 5,
    ensemble_size: int = 3,
    max_epochs: int = 450,
    patience: int = 45,
    tree_estimators: int = 350,
    device: str | None = None,
    log=print,
) -> HybridModel:
    """Fit the hybrid; the blend weight comes from CV out-of-fold predictions on ``train``.

    ``model.cv`` holds the out-of-fold evidence: per-fold RMSE of the blend with
    cross-fitted weights (each fold's weight from the other folds' OOF), and of
    each component.
    """
    device = device or default_device()
    seeds = tuple(seed + i for i in range(ensemble_size))
    y = train[TARGET].to_numpy(dtype=float)
    folds = cv_folds(train, n_splits=n_splits, seed=seed)
    oof_tree = np.full(len(train), np.nan)
    oof_neural = np.full(len(train), np.nan)
    fold_epochs = []
    for k, (tr, va) in enumerate(folds, start=1):
        fold_train = train.iloc[tr].reset_index(drop=True)
        x_va = train.iloc[va][FEATURES].to_numpy(dtype=float)
        oof_tree[va] = fit_extra_trees(fold_train, seed + k, tree_estimators).predict(x_va)
        neural = fit_neural(fold_train, seeds, seed + 100 * k, device, max_epochs, patience)
        oof_neural[va] = neural.predict(x_va)
        fold_epochs.append(neural.best_epochs)
        log(f"  hybrid fold {k}/{n_splits}: best epochs {neural.best_epochs}")

    weight = optimal_blend_weight(y, oof_tree, oof_neural)
    oof_blend = np.full(len(train), np.nan)
    fold_weights, fold_rmse, tree_rmse, neural_rmse = [], [], [], []
    for _, va in folds:
        mask = np.ones(len(train), dtype=bool)
        mask[va] = False
        w = optimal_blend_weight(y[mask], oof_tree[mask], oof_neural[mask])
        oof_blend[va] = (w * oof_tree[va] + (1.0 - w) * oof_neural[va]).clip(*OD_RANGE)
        fold_weights.append(w)
        fold_rmse.append(metrics(y[va], oof_blend[va])["rmse"])
        tree_rmse.append(metrics(y[va], oof_tree[va])["rmse"])
        neural_rmse.append(metrics(y[va], oof_neural[va])["rmse"])

    tree = fit_extra_trees(train, seed, tree_estimators)
    neural = fit_neural(train, seeds, seed + 999, device, max_epochs, patience)
    log(f"  hybrid final: best epochs {neural.best_epochs}; tree weight {weight:.4f}")
    cv = {
        "oof": oof_blend,
        "fold_rmse": fold_rmse,
        "cross_fitted_tree_weights": fold_weights,
        "tree_fold_rmse": tree_rmse,
        "neural_fold_rmse": neural_rmse,
        "fold_best_epochs": fold_epochs,
        "final_best_epochs": neural.best_epochs,
        "ensemble_seeds": list(seeds),
        "device": device,
    }
    return HybridModel(tree=tree, neural=neural, blend_weight=weight, cv=cv)

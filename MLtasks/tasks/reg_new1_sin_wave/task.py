"""Toy regression: predict noisy sin(x) using a small MLP.

Follows pytorch_task_v1 protocol: provides required functions and a main block
that trains, evaluates (MSE + R2), prints metrics and exits 0 on success.
"""
from typing import Tuple, Dict, Any
import os
import sys
import math
import json
import random
import tempfile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def get_task_metadata() -> Dict[str, Any]:
    return {
        "id": "reg_new1_sin_wave",
        "name": "SinWave Regression (MLP, Adam)",
        "description": "Predict y=sin(x) from x using a small MLP."
    }


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(batch_size: int = 32, n_samples: int = 600, val_frac: float = 0.2, seed: int = 42):
    set_seed(seed)
    X = np.random.uniform(-2 * math.pi, 2 * math.pi, size=(n_samples, 1)).astype(np.float32)
    y = (np.sin(X) + 0.1 * np.random.randn(*X.shape)).astype(np.float32)
    # split
    idx = np.arange(n_samples)
    np.random.shuffle(idx)
    s = int(n_samples * (1 - val_frac))
    train_idx, val_idx = idx[:s], idx[s:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
    )


def build_model(hidden: int = 64):
    model = nn.Sequential(
        nn.Linear(1, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden // 2),
        nn.ReLU(),
        nn.Linear(hidden // 2, 1),
    )
    return model


def train(model: nn.Module, device, train_loader, optimizer, epochs: int = 120):
    model.to(device)
    mse = nn.MSELoss()
    model.train()
    history = []
    for ep in range(epochs):
        ep_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = mse(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * xb.size(0)
        history.append(ep_loss / len(train_loader.dataset))
    return history


def evaluate(model: nn.Module, device, loader) -> Dict[str, float]:
    model.to(device)
    model.eval()
    preds = []
    truths = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb).cpu().numpy()
            preds.append(out.reshape(-1))
            truths.append(yb.numpy().reshape(-1))
    preds = np.concatenate(preds)
    truths = np.concatenate(truths)
    mse = mean_squared_error(truths, preds)
    r2 = r2_score(truths, preds)
    return {"mse": float(mse), "r2": float(r2)}


def predict(model: nn.Module, device, X: np.ndarray) -> np.ndarray:
    model.to(device)
    model.eval()
    with torch.no_grad():
        t = torch.from_numpy(X.astype(np.float32)).to(device)
        out = model(t).cpu().numpy().reshape(-1)
    return out


def save_artifacts(model: nn.Module, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "model.pt")
    torch.save(model.state_dict(), path)
    return path


if __name__ == "__main__":
    try:
        set_seed(123)
        device = get_device()
        train_loader, val_loader = make_dataloaders(batch_size=32, n_samples=600)
        model = build_model(64)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        history = train(model, device, train_loader, optimizer, epochs=140)

        train_metrics = evaluate(model, device, train_loader)
        val_metrics = evaluate(model, device, val_loader)

        print("Train metrics:", train_metrics)
        print("Val metrics:", val_metrics)

        # quality checks
        ok = val_metrics["r2"] > 0.8
        out = {"train": train_metrics, "val": val_metrics, "loss_history": history}
        print(json.dumps(out))

        out_dir = tempfile.mkdtemp(prefix="reg_new1_")
        saved = save_artifacts(model, out_dir)
        metrics_path = os.path.join(out_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump({"train": train_metrics, "val": val_metrics, "loss_history": history, "artifact": saved, "ok": bool(ok)}, f)
        print("Saved model to", saved)
        print("Saved metrics to", metrics_path)
        sys.exit(0 if ok else 1)
    except Exception as e:
        # ensure non-zero exit on unexpected error and save minimal diagnostics
        err_dir = tempfile.mkdtemp(prefix="reg_new1_err_")
        err_path = os.path.join(err_dir, "error.txt")
        with open(err_path, "w") as f:
            f.write(str(e))
        print("Error during task execution:", e)
        sys.exit(2)

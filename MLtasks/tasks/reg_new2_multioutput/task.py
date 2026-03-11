"""Multi-output regression: predict sin(x) and cos(x) simultaneously.

Implements pytorch_task_v1 protocol in a single file. Trains a small MLP
and evaluates MSE and R2 for the multi-output problem (R2 computed on flattened targets).
"""
from typing import Dict, Any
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
    return {"id": "reg_new2_multioutput", "name": "MultiOutput Sin/Cos", "description": "Predict sin and cos from x."}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(batch_size: int = 32, n_samples: int = 800, val_frac: float = 0.2, seed: int = 42):
    set_seed(seed)
    X = np.random.uniform(-math.pi, math.pi, size=(n_samples, 1)).astype(np.float32)
    y = np.concatenate([np.sin(X), np.cos(X)], axis=1).astype(np.float32)
    y += 0.05 * np.random.randn(*y.shape).astype(np.float32)
    idx = np.arange(n_samples)
    np.random.shuffle(idx)
    s = int(n_samples * (1 - val_frac))
    train_idx, val_idx = idx[:s], idx[s:]
    train_ds = TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx]))
    val_ds = TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx]))
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True), DataLoader(val_ds, batch_size=batch_size)


def build_model(hidden: int = 64):
    return nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, 32), nn.Tanh(), nn.Linear(32, 2))


def train(model: nn.Module, device, train_loader, optimizer, epochs: int = 120):
    model.to(device)
    loss_fn = nn.MSELoss()
    model.train()
    history = []
    for ep in range(epochs):
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        history.append(total / len(train_loader.dataset))
    return history


def evaluate(model: nn.Module, device, loader):
    model.to(device)
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb).cpu().numpy()
            preds.append(out)
            trues.append(yb.numpy())
    preds = np.vstack(preds)
    trues = np.vstack(trues)
    mse = mean_squared_error(trues, preds)
    r2 = r2_score(trues, preds, multioutput='uniform_average')
    return {"mse": float(mse), "r2": float(r2)}


def predict(model: nn.Module, device, X: np.ndarray):
    model.to(device)
    model.eval()
    with torch.no_grad():
        t = torch.from_numpy(X.astype(np.float32)).to(device)
        out = model(t).cpu().numpy()
    return out


def save_artifacts(model: nn.Module, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "model.pt")
    torch.save(model.state_dict(), p)
    return p


if __name__ == '__main__':
    try:
        set_seed(0)
        device = get_device()
        train_loader, val_loader = make_dataloaders()
        model = build_model(64)
        optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-3)
        hist = train(model, device, train_loader, optimizer, epochs=140)
        train_m = evaluate(model, device, train_loader)
        val_m = evaluate(model, device, val_loader)
        print("train:", train_m)
        print("val:", val_m)
        ok = val_m['r2'] > 0.85
        out_dir = tempfile.mkdtemp(prefix='reg_new2_')
        saved = save_artifacts(model, out_dir)
        metrics_path = os.path.join(out_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump({"train": train_m, "val": val_m, "history": hist, "artifact": saved, "ok": bool(ok)}, f)
        print('saved', saved)
        print('metrics saved to', metrics_path)
        sys.exit(0 if ok else 1)
    except Exception as e:
        err_dir = tempfile.mkdtemp(prefix='reg_new2_err_')
        err_path = os.path.join(err_dir, 'error.txt')
        with open(err_path, 'w') as f:
            f.write(str(e))
        print('Error during task execution:', e)
        sys.exit(2)

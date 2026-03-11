"""Regression with dropout + weight decay (regularization example).

Single-file task following pytorch_task_v1 interface. Adds dropout and compares
train vs val metrics; expects decent generalization (R2 > 0.75).
"""
from typing import Dict, Any
import os
import sys
import json
import random
import tempfile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def get_task_metadata() -> Dict[str, Any]:
    return {"id": "reg_new3_dropout", "name": "Dropout Reg", "description": "Dropout + weight_decay demonstration."}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(batch_size: int = 32, n_samples: int = 700, val_frac: float = 0.25, seed: int = 42):
    set_seed(seed)
    X = np.random.randn(n_samples, 5).astype(np.float32)
    # target is linear plus nonlinear part
    y = (X[:, 0:1] * 2.0 + 0.5 * np.sin(X[:, 1:2]) + 0.1 * np.random.randn(n_samples, 1)).astype(np.float32)
    idx = np.arange(n_samples)
    np.random.shuffle(idx)
    s = int(n_samples * (1 - val_frac))
    train_idx, val_idx = idx[:s], idx[s:]
    train_ds = TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx]))
    val_ds = TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx]))
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True), DataLoader(val_ds, batch_size=batch_size)


def build_model(inp: int = 5, hidden: int = 128, dropout: float = 0.3):
    return nn.Sequential(
        nn.Linear(inp, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2),
        nn.ReLU(),
        nn.Linear(hidden // 2, 1),
    )


def train(model: nn.Module, device, train_loader, optimizer, epochs: int = 100):
    model.to(device)
    loss_fn = nn.MSELoss()
    model.train()
    hist = []
    for ep in range(epochs):
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = loss_fn(out, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        hist.append(total / len(train_loader.dataset))
    return hist


def evaluate(model: nn.Module, device, loader):
    model.to(device)
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb).cpu().numpy()
            preds.append(out.reshape(-1))
            trues.append(yb.numpy().reshape(-1))
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    return {"mse": float(mean_squared_error(trues, preds)), "r2": float(r2_score(trues, preds))}


def predict(model: nn.Module, device, X: np.ndarray):
    model.to(device)
    model.eval()
    with torch.no_grad():
        t = torch.from_numpy(X.astype(np.float32)).to(device)
        out = model(t).cpu().numpy().reshape(-1)
    return out


def save_artifacts(model: nn.Module, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "model.pt")
    torch.save(model.state_dict(), p)
    return p


if __name__ == '__main__':
    try:
        set_seed(7)
        device = get_device()
        train_loader, val_loader = make_dataloaders()
        model = build_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, weight_decay=1e-4)
        history = train(model, device, train_loader, optimizer, epochs=120)
        train_m = evaluate(model, device, train_loader)
        val_m = evaluate(model, device, val_loader)
        print("train:", train_m)
        print("val:", val_m)
        out_dir = tempfile.mkdtemp(prefix='reg_new3_')
        saved = save_artifacts(model, out_dir)
        metrics_path = os.path.join(out_dir, 'metrics.json')
        ok = val_m['r2'] > 0.75
        with open(metrics_path, 'w') as f:
            json.dump({"train": train_m, "val": val_m, "history": history, "artifact": saved, "ok": bool(ok)}, f)
        print('saved', saved)
        print('metrics saved to', metrics_path)
        sys.exit(0 if ok else 1)
    except Exception as e:
        err_dir = tempfile.mkdtemp(prefix='reg_new3_err_')
        err_path = os.path.join(err_dir, 'error.txt')
        with open(err_path, 'w') as f:
            f.write(str(e))
        print('Error during task execution:', e)
        sys.exit(2)

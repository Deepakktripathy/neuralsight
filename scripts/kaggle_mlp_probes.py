"""
NeuralSight — Kaggle Standard NN (MLP) Probe Recorder (All 165 runs)
====================================================================
Drop this entire file into a Kaggle notebook cell and run.
Prints live progress on every run and writes:
  /kaggle/working/mlp_probes.zip
containing:
  metrics/<runId>.csv   (epoch, train_loss, val_loss, train_acc/r2, val_acc/r2, ...)
  weights/<runId>.json  (per-epoch layer mean/std/norm/gradNorm)
  probes/<runId>.json   (sampled epoch neuron activations, biases, & 16x16 boundary grid)

Set SMOKE_TEST = True first for a fast ~10s sanity run (3 runs x 15 epochs).
"""

import csv
import json
import math
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------
# Config
# ----------------------------
SMOKE_TEST = False
PROBE_EVERY = 5             # Record boundary/activations every 5 epochs to keep JSON compact
SEED = 42
OUT_DIR = Path("/kaggle/working/mlp_export") if Path("/kaggle/working").exists() else Path("./mlp_export")
ZIP_PATH = OUT_DIR.parent / "mlp_probes.zip"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def r4(x: float) -> float:
    if not math.isfinite(x):
        return 1e30 if x > 0 else (-1e30 if x < 0 else 0.0)
    if abs(x) >= 1e30:
        return math.copysign(1e30, x)
    return round(float(x), 4)

def build_run_specs():
    """Exact 165 Standard NN runIds matching src/v2/generated/traceIndex.ts."""
    specs = []
    configs = [
        ("iris", 300, "cross-entropy", ["huber", "mse"], True),
        ("customer-churn", 200, "cross-entropy", ["huber", "mse"], True),
        ("boston-housing", 300, "mse", ["huber"], False),
    ]
    opts = ["adam", "rmsprop", "sgd"]
    lrs = [0.0001, 0.001, 0.01, 0.1]

    for ds, epochs, def_loss, extra_losses, _ in configs:
        # Failure modes
        for fm, lr in [("overfitting", 0.01), ("vanishing-gradients", 0.01), ("exploding-gradients", 0.1)]:
            specs.append({
                "runId": f"standard-nn__{ds}__adam__{def_loss}__{fm}__lr{lr}__b32",
                "dataset": ds, "epochs": epochs, "optimizer": "adam", "loss": def_loss,
                "layers": 4, "neurons": 8, "lr": lr, "batch": 32, "failureMode": fm,
            })
        # Adam full topology grid (excluding default l4-n8)
        for l in (3, 4, 5):
            for n in (4, 8, 16):
                if l == 4 and n == 8:
                    continue
                specs.append({
                    "runId": f"standard-nn__{ds}__adam__{def_loss}__l{l}-n{n}__lr0.01__b32",
                    "dataset": ds, "epochs": epochs, "optimizer": "adam", "loss": def_loss,
                    "layers": l, "neurons": n, "lr": 0.01, "batch": 32, "failureMode": "none",
                })
        for opt in opts:
            # Losses x LRs
            for loss in [def_loss] + extra_losses:
                for lr in lrs:
                    specs.append({
                        "runId": f"standard-nn__{ds}__{opt}__{loss}__lr{lr}__b32",
                        "dataset": ds, "epochs": epochs, "optimizer": opt, "loss": loss,
                        "layers": 4, "neurons": 8, "lr": lr, "batch": 32, "failureMode": "none",
                    })
            # Batch sweep
            for b in (64, 128):
                specs.append({
                    "runId": f"standard-nn__{ds}__{opt}__{def_loss}__lr0.01__b{b}",
                    "dataset": ds, "epochs": epochs, "optimizer": opt, "loss": def_loss,
                    "layers": 4, "neurons": 8, "lr": 0.01, "batch": b, "failureMode": "none",
                })
            # Cross-opt topology variants
            if opt != "adam":
                for l, n in [(3, 8), (4, 16), (5, 8)]:
                    specs.append({
                        "runId": f"standard-nn__{ds}__{opt}__{def_loss}__l{l}-n{n}__lr0.01__b32",
                        "dataset": ds, "epochs": epochs, "optimizer": opt, "loss": def_loss,
                        "layers": l, "neurons": n, "lr": 0.01, "batch": 32, "failureMode": "none",
                    })
    return specs

def make_tabular_dataset(ds: str):
    rng = np.random.default_rng(SEED + hash(ds) % 997)
    if ds == "iris":
        try:
            from sklearn.datasets import load_iris
            d = load_iris()
            x, y = d.data.astype(np.float32), d.target.astype(np.int64)
        except Exception:
            x = rng.normal(0, 1, (150, 4)).astype(np.float32)
            y = np.argmax(np.column_stack([x[:, 0], x[:, 1], -(x[:, 0] + x[:, 1])]), axis=1)
        x = (x - x.mean(0)) / (x.std(0) + 1e-6)
        perm = rng.permutation(len(x))
        x, y = x[perm], y[perm]
        split = int(len(x) * 0.8)
        return (torch.tensor(x[:split]), torch.tensor(y[:split])), (torch.tensor(x[split:]), torch.tensor(y[split:])), x.shape[1], 3, "classification"
    if ds == "customer-churn":
        n = 400
        x = rng.normal(0, 1, (n, 6)).astype(np.float32)
        logits = 1.4 * x[:, 0] - 1.1 * x[:, 1] + 0.7 * x[:, 2] ** 2 - 0.5
        y = (logits + rng.normal(0, 0.5, n) > 0).astype(np.int64)
        return (torch.tensor(x[:320]), torch.tensor(y[:320])), (torch.tensor(x[320:]), torch.tensor(y[320:])), 6, 2, "classification"
    # boston-housing regression
    n = 400
    x = rng.normal(0, 1, (n, 6)).astype(np.float32)
    y = (2.1 * x[:, 0] - 1.6 * x[:, 1] + 0.8 * x[:, 2] * x[:, 3] + rng.normal(0, 0.25, n)).astype(np.float32)
    y = (y - y.mean()) / (y.std() + 1e-6)
    return (torch.tensor(x[:320]), torch.tensor(y[:320]).unsqueeze(-1)), (torch.tensor(x[320:]), torch.tensor(y[320:]).unsqueeze(-1)), 6, 1, "regression"

class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, layers: int, neurons: int, fm: str):
        super().__init__()
        self.act = nn.Sigmoid() if fm == "vanishing-gradients" else nn.Tanh()
        hidden_count = max(1, layers - 2)
        mods = []
        d = in_dim
        for _ in range(hidden_count):
            mods.append(nn.Linear(d, neurons))
            d = neurons
        self.hidden = nn.ModuleList(mods)
        self.out = nn.Linear(d, out_dim)
        if fm == "vanishing-gradients":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.05)
        elif fm == "exploding-gradients":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=2.5)

    def forward(self, x):
        acts = []
        h = x
        for lin in self.hidden:
            h = self.act(lin(h))
            acts.append(h)
        out = self.out(h)
        acts.append(out)
        return out, acts

def make_criterion(mode: str, loss_name: str, out_dim: int):
    if mode == "regression":
        return (lambda p, y: F.huber_loss(p, y)) if loss_name == "huber" else (lambda p, y: F.mse_loss(p, y))
    if loss_name == "cross-entropy":
        return lambda p, y: F.cross_entropy(p, y)
    fn = F.mse_loss if loss_name == "mse" else F.huber_loss
    return lambda p, y: fn(F.softmax(p, dim=-1), F.one_hot(y, out_dim).float())

def collect_layer_stats(model: nn.Module, include_grad: bool):
    stats = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.ndim < 2:
            continue
        d = p.detach()
        item = {"name": name, "mean": r4(d.mean().item()), "std": r4(d.std().item() if d.numel() > 1 else 0.0), "norm": r4(d.norm().item())}
        if include_grad:
            item["gradNorm"] = r4(p.grad.detach().norm().item() if p.grad is not None else 0.0)
        stats.append(item)
    return stats

@torch.no_grad()
def eval_split(model, x, y, crit, mode):
    model.eval()
    pred, _ = model(x.to(DEVICE))
    y = y.to(DEVICE)
    loss = float(crit(pred, y).item())
    if mode == "regression":
        ss_res = float(((y - pred) ** 2).sum().item())
        ss_tot = float(((y - y.mean()) ** 2).sum().item()) + 1e-8
        score = 1.0 - ss_res / ss_tot
    else:
        score = float((pred.argmax(dim=-1) == y).float().mean().item())
    return loss, score

@torch.no_grad()
def record_probe(model: MLP, probe_x: torch.Tensor, in_dim: int, mode: str, epoch: int):
    model.eval()
    _, acts = model(probe_x.to(DEVICE))
    sample_acts = [[r4(v) for v in a[0].cpu().tolist()] for a in acts]
    biases = [[r4(v) for v in lin.bias.detach().cpu().tolist()] for lin in list(model.hidden) + [model.out]]
    # 16x16 grid over first 2 standardized feature dims (remaining dims at 0)
    axis = np.linspace(-2.5, 2.5, 16, dtype=np.float32)
    gx, gy = np.meshgrid(axis, axis)
    grid_pts = np.zeros((256, in_dim), dtype=np.float32)
    grid_pts[:, 0] = gx.ravel()
    grid_pts[:, 1] = gy.ravel()
    out_g, _ = model(torch.tensor(grid_pts, device=DEVICE))
    if mode == "regression":
        vals = out_g[:, 0].cpu().numpy().reshape(16, 16)
    else:
        vals = F.softmax(out_g, dim=-1)[:, 1 if out_g.size(-1) > 1 else 0].cpu().numpy().reshape(16, 16)
    return {
        "epoch": epoch,
        "sampleActivations": sample_acts,
        "biases": biases,
        "boundaryGrid": [[r4(float(v)) for v in row] for row in vals],
    }

def main():
    t0 = time.time()
    print(f"[MLP Probes] Device: {DEVICE} | SMOKE_TEST={SMOKE_TEST} | PROBE_EVERY={PROBE_EVERY}", flush=True)
    for sub in ("metrics", "weights", "probes"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    ds_cache = {ds: make_tabular_dataset(ds) for ds in ("iris", "customer-churn", "boston-housing")}
    specs = build_run_specs()
    if SMOKE_TEST:
        specs = [specs[0], specs[59], specs[118]]
    print(f"[MLP Probes] Running {len(specs)} configurations -> {OUT_DIR}", flush=True)

    for idx, spec in enumerate(specs, start=1):
        run_t0 = time.time()
        set_seed(SEED + idx)
        (tr_x, tr_y), (va_x, va_y), in_dim, out_dim, mode = ds_cache[spec["dataset"]]
        epochs = 15 if SMOKE_TEST else spec["epochs"]
        fm = spec["failureMode"]
        if fm == "overfitting":
            tr_x_use, tr_y_use = tr_x[:24], tr_y[:24]
        else:
            tr_x_use, tr_y_use = tr_x, tr_y

        model = MLP(in_dim, out_dim, spec["layers"], spec["neurons"], fm).to(DEVICE)
        crit = make_criterion(mode, spec["loss"], out_dim)
        if spec["optimizer"] == "adam":
            opt = torch.optim.Adam(model.parameters(), lr=spec["lr"])
        elif spec["optimizer"] == "rmsprop":
            opt = torch.optim.RMSprop(model.parameters(), lr=spec["lr"])
        else:
            opt = torch.optim.SGD(model.parameters(), lr=spec["lr"], momentum=0.9)

        loader = DataLoader(TensorDataset(tr_x_use, tr_y_use), batch_size=spec["batch"], shuffle=True)
        probe_x = va_x[0:1]
        metrics_rows, weights_epochs, probe_epochs = [], [], []

        tl, ts = eval_split(model, tr_x_use, tr_y_use, crit, mode)
        vl, vs = eval_split(model, va_x, va_y, crit, mode)
        metrics_rows.append((0, tl, vl, ts, vs))
        weights_epochs.append(collect_layer_stats(model, False))
        probe_epochs.append(record_probe(model, probe_x, in_dim, mode, 0))

        for ep in range(1, epochs + 1):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                pred, _ = model(bx)
                loss = crit(pred, by)
                if torch.isfinite(loss):
                    loss.backward()
                    opt.step()
            tl, ts = eval_split(model, tr_x_use, tr_y_use, crit, mode)
            vl, vs = eval_split(model, va_x, va_y, crit, mode)
            metrics_rows.append((ep, tl, vl, ts, vs))
            weights_epochs.append(collect_layer_stats(model, True))
            if ep % PROBE_EVERY == 0 or ep == epochs:
                probe_epochs.append(record_probe(model, probe_x, in_dim, mode, ep))

        run_id = spec["runId"]
        with open(OUT_DIR / "metrics" / f"{run_id}.csv", "w", newline="") as f:
            w = csv.writer(f)
            if mode == "regression":
                w.writerow(["epoch", "train_loss", "val_loss", "train_r2", "val_r2", "train_mae", "val_mae"])
                for ep, a, b, c, d in metrics_rows:
                    w.writerow([ep, r4(a), r4(b), r4(c), r4(d), r4(math.sqrt(max(0, a))), r4(math.sqrt(max(0, b)))])
            else:
                w.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
                for ep, a, b, c, d in metrics_rows:
                    w.writerow([ep, r4(a), r4(b), r4(c), r4(d)])

        with open(OUT_DIR / "weights" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "weights": weights_epochs}, f)

        with open(OUT_DIR / "probes" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "mode": mode, "epochs": probe_epochs}, f)

        elapsed = time.time() - t0
        eta = (elapsed / idx) * (len(specs) - idx)
        last = metrics_rows[-1]
        print(
            f"[{idx:3d}/{len(specs)}] {run_id} | {time.time()-run_t0:.1f}s | "
            f"val_loss={last[2]:.4f} val_score={last[4]:.3f} | ETA {eta:.0f}s",
            flush=True,
        )

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(OUT_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(OUT_DIR)))

    print(f"\nDONE! Saved {len(specs)} MLP runs -> {ZIP_PATH} ({ZIP_PATH.stat().st_size/1048576:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

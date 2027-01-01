"""
NeuralSight — Kaggle CNN Probe Recorder (All 210 runs)
======================================================
Drop this entire file into a Kaggle notebook cell (GPU T4 recommended) and run.
Prints live progress on every run and writes:
  /kaggle/working/cnn_probes.zip
containing:
  metrics/<runId>.csv   (epoch, train_loss, val_loss, train_acc, val_acc)
  weights/<runId>.json  (per-epoch layer mean/std/norm/gradNorm)
  probes/<runId>.json   (fixed val probe thumbnail, logits, probs, 4x 8x8 conv maps)

Set SMOKE_TEST = True first for a fast ~10s sanity run (3 runs x 5 epochs).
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
SEED = 42
OUT_DIR = Path("/kaggle/working/cnn_export") if Path("/kaggle/working").exists() else Path("./cnn_export")
ZIP_PATH = OUT_DIR.parent / "cnn_probes.zip"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def r4(x: float) -> float:
    if not math.isfinite(x):
        return float("nan") if math.isnan(x) else (1e30 if x > 0 else -1e30)
    if abs(x) >= 1e30:
        return math.copysign(1e30, x)
    return round(float(x), 4)

def build_run_specs():
    """Exact 210 CNN runIds matching src/v2/generated/traceIndex.ts."""
    specs = []
    datasets = [("mnist", 15), ("cifar-10", 60), ("medical-scans", 60)]
    opts = ["adam", "rmsprop", "sgd"]
    lrs = [0.0001, 0.001, 0.01, 0.1]
    losses = ["cross-entropy", "huber", "mse"]

    for ds, epochs in datasets:
        # Failure modes (adam, cross-entropy, b32)
        for fm, lr in [("overfitting", 0.01), ("vanishing-gradients", 0.01), ("exploding-gradients", 0.1)]:
            specs.append({
                "runId": f"cnn__{ds}__adam__cross-entropy__{fm}__lr{lr}__b32",
                "dataset": ds, "epochs": epochs, "optimizer": "adam", "loss": "cross-entropy",
                "convLayers": 2, "pool": "max", "stride": 1, "lr": lr, "batch": 32, "failureMode": fm,
            })
        # Adam full topology grid (excluding default c2-max-s1 which is lr0.01__b32)
        for c in (1, 2, 3):
            for pool in ("average", "max"):
                for s in (1, 2, 3):
                    if c == 2 and pool == "max" and s == 1:
                        continue
                    specs.append({
                        "runId": f"cnn__{ds}__adam__cross-entropy__c{c}-{pool}-s{s}__lr0.01__b32",
                        "dataset": ds, "epochs": epochs, "optimizer": "adam", "loss": "cross-entropy",
                        "convLayers": c, "pool": pool, "stride": s, "lr": 0.01, "batch": 32, "failureMode": "none",
                    })
        # All optimizers
        for opt in opts:
            # Loss x LR sweeps
            for loss in losses:
                for lr in lrs:
                    specs.append({
                        "runId": f"cnn__{ds}__{opt}__{loss}__lr{lr}__b32",
                        "dataset": ds, "epochs": epochs, "optimizer": opt, "loss": loss,
                        "convLayers": 2, "pool": "max", "stride": 1, "lr": lr, "batch": 32, "failureMode": "none",
                    })
            # Batch sweep
            for b in (64, 128):
                specs.append({
                    "runId": f"cnn__{ds}__{opt}__cross-entropy__lr0.01__b{b}",
                    "dataset": ds, "epochs": epochs, "optimizer": opt, "loss": "cross-entropy",
                    "convLayers": 2, "pool": "max", "stride": 1, "lr": 0.01, "batch": b, "failureMode": "none",
                })
            # Cross-opt topology variants for rmsprop/sgd
            if opt != "adam":
                for c, pool, s in [(1, "max", 1), (2, "average", 1), (2, "max", 2), (3, "max", 1)]:
                    specs.append({
                        "runId": f"cnn__{ds}__{opt}__cross-entropy__c{c}-{pool}-s{s}__lr0.01__b32",
                        "dataset": ds, "epochs": epochs, "optimizer": opt, "loss": "cross-entropy",
                        "convLayers": c, "pool": pool, "stride": s, "lr": 0.01, "batch": 32, "failureMode": "none",
                    })
    return specs

# ----------------------------
# Self-contained visual benchmark datasets (no fragile downloads)
# ----------------------------
def make_image_dataset(ds: str):
    rng = np.random.default_rng(SEED + hash(ds) % 997)
    n_train, n_val = 256, 64
    if ds == "mnist":
        ch, size, n_cls = 1, 28, 10
    elif ds == "cifar-10":
        ch, size, n_cls = 3, 24, 10
    else:
        ch, size, n_cls = 1, 28, 2  # medical-scans (normal vs pneumonia pattern)

    def gen_split(n):
        xs = np.zeros((n, ch, size, size), dtype=np.float32)
        ys = np.arange(n) % n_cls
        rng.shuffle(ys)
        grid_y, grid_x = np.mgrid[0:size, 0:size] / float(size)
        for i, c in enumerate(ys):
            angle = (c / max(1, n_cls)) * math.pi
            pattern = np.sin((grid_x * math.cos(angle) + grid_y * math.sin(angle)) * (6 + c % 4))
            cx, cy = 0.25 + 0.5 * ((c * 37) % 10) / 10.0, 0.25 + 0.5 * ((c * 53) % 10) / 10.0
            blob = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / (0.04 if ds != "medical-scans" else (0.08 if c == 1 else 0.03)))
            img = 0.5 * pattern + 0.7 * blob + rng.normal(0, 0.22, (size, size))
            for k in range(ch):
                xs[i, k] = img + (0.15 * k if ch > 1 else 0.0)
        xs = (xs - xs.mean()) / (xs.std() + 1e-6)
        return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)

    tr_x, tr_y = gen_split(n_train)
    va_x, va_y = gen_split(n_val)
    probe_x, probe_y = va_x[0:1], int(va_y[0].item())
    thumb = F.adaptive_avg_pool2d(probe_x.mean(dim=1, keepdim=True), (8, 8))[0, 0].tolist()
    return (tr_x, tr_y), (va_x, va_y), probe_x, probe_y, [[r4(v) for v in row] for row in thumb], ch, size, n_cls

class SmallCNN(nn.Module):
    def __init__(self, in_ch: int, n_cls: int, conv_layers: int, pool: str, stride: int, fm: str):
        super().__init__()
        self.fm = fm
        self.pool_layer = nn.MaxPool2d(2) if pool == "max" else nn.AvgPool2d(2)
        act_cls = nn.Sigmoid if fm == "vanishing-gradients" else nn.ReLU
        layers = []
        c_in = in_ch
        widths = [16, 24, 32]
        for i in range(conv_layers):
            c_out = widths[min(i, len(widths) - 1)]
            conv = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride if i == 0 else 1, padding=1)
            layers.append(conv)
            layers.append(act_cls())
            if i < 2:
                layers.append(self.pool_layer)
            c_in = c_out
        self.features = nn.ModuleList(layers)
        self.gap = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(c_in * 16, n_cls)
        if fm == "vanishing-gradients":
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.normal_(m.weight, std=0.05)
        elif fm == "exploding-gradients":
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.normal_(m.weight, std=2.2)

    def forward(self, x: torch.Tensor):
        first_map = None
        layer_means = []
        h = x
        for mod in self.features:
            h = mod(h)
            if isinstance(mod, nn.Conv2d):
                if first_map is None:
                    first_map = h
                layer_means.append(float(h.detach().abs().mean().item()))
        h = self.gap(h).flatten(1)
        logits = self.fc(h)
        layer_means.append(float(logits.detach().abs().mean().item()))
        return logits, first_map, layer_means

def make_criterion(loss_name: str, n_cls: int):
    if loss_name == "cross-entropy":
        return lambda pred, y: F.cross_entropy(pred, y)
    fn = F.mse_loss if loss_name == "mse" else F.huber_loss
    return lambda pred, y: fn(F.softmax(pred, dim=-1), F.one_hot(y, n_cls).float())

def collect_layer_stats(model: nn.Module, include_grad: bool):
    stats = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.ndim < 2:
            continue
        d = p.detach()
        item = {
            "name": name,
            "mean": r4(d.mean().item()),
            "std": r4(d.std().item() if d.numel() > 1 else 0.0),
            "norm": r4(d.norm().item()),
        }
        if include_grad:
            item["gradNorm"] = r4(p.grad.detach().norm().item() if p.grad is not None else 0.0)
        stats.append(item)
    return stats

@torch.no_grad()
def eval_split(model, x, y, crit):
    model.eval()
    x, y = x.to(DEVICE), y.to(DEVICE)
    logits, _, _ = model(x)
    loss = float(crit(logits, y).item())
    acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    return loss, acc

@torch.no_grad()
def record_probe(model, probe_x, target_cls: int, epoch: int):
    model.eval()
    logits, first_map, layer_means = model(probe_x.to(DEVICE))
    probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
    fmap_list = []
    if first_map is not None:
        pooled = F.adaptive_avg_pool2d(first_map[0, :4], (8, 8)).cpu().tolist()
        fmap_list = [[[r4(v) for v in row] for row in ch_map] for ch_map in pooled]
    return {
        "epoch": epoch,
        "logits": [r4(v) for v in logits[0].cpu().tolist()],
        "probs": [r4(v) for v in probs],
        "targetClass": target_cls,
        "featureMaps": fmap_list,
        "layerMeanActs": [r4(v) for v in layer_means],
    }

def main():
    t0 = time.time()
    print(f"[CNN Probes] Device: {DEVICE} | SMOKE_TEST={SMOKE_TEST}", flush=True)
    for sub in ("metrics", "weights", "probes"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    ds_cache = {ds: make_image_dataset(ds) for ds in ("mnist", "cifar-10", "medical-scans")}
    specs = build_run_specs()
    if SMOKE_TEST:
        specs = [specs[0], specs[70], specs[140]]
    print(f"[CNN Probes] Running {len(specs)} configurations -> {OUT_DIR}", flush=True)

    for idx, spec in enumerate(specs, start=1):
        run_t0 = time.time()
        set_seed(SEED + idx)
        (tr_x, tr_y), (va_x, va_y), probe_x, probe_y, thumb, ch, _, n_cls = ds_cache[spec["dataset"]]
        epochs = 5 if SMOKE_TEST else spec["epochs"]
        fm = spec["failureMode"]
        if fm == "overfitting":
            # Small memorization subset genuinely causes train loss drop / val loss rise
            tr_x_use, tr_y_use = tr_x[:48], tr_y[:48]
        else:
            tr_x_use, tr_y_use = tr_x, tr_y

        model = SmallCNN(ch, n_cls, spec["convLayers"], spec["pool"], spec["stride"], fm).to(DEVICE)
        crit = make_criterion(spec["loss"], n_cls)
        if spec["optimizer"] == "adam":
            opt = torch.optim.Adam(model.parameters(), lr=spec["lr"])
        elif spec["optimizer"] == "rmsprop":
            opt = torch.optim.RMSprop(model.parameters(), lr=spec["lr"])
        else:
            opt = torch.optim.SGD(model.parameters(), lr=spec["lr"], momentum=0.9)

        loader = DataLoader(TensorDataset(tr_x_use, tr_y_use), batch_size=spec["batch"], shuffle=True)
        metrics_rows, weights_epochs, probe_epochs = [], [], []

        tl, ta = eval_split(model, tr_x_use, tr_y_use, crit)
        vl, va = eval_split(model, va_x, va_y, crit)
        metrics_rows.append((0, tl, vl, ta, va))
        weights_epochs.append(collect_layer_stats(model, False))
        probe_epochs.append(record_probe(model, probe_x, probe_y, 0))

        for ep in range(1, epochs + 1):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                logits, _, _ = model(bx)
                loss = crit(logits, by)
                if torch.isfinite(loss):
                    loss.backward()
                    opt.step()
            tl, ta = eval_split(model, tr_x_use, tr_y_use, crit)
            vl, va = eval_split(model, va_x, va_y, crit)
            metrics_rows.append((ep, tl, vl, ta, va))
            weights_epochs.append(collect_layer_stats(model, True))
            probe_epochs.append(record_probe(model, probe_x, probe_y, ep))

        run_id = spec["runId"]
        with open(OUT_DIR / "metrics" / f"{run_id}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
            for ep, a, b, c, d in metrics_rows:
                w.writerow([ep, r4(a), r4(b), r4(c), r4(d)])

        with open(OUT_DIR / "weights" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "weights": weights_epochs}, f)

        with open(OUT_DIR / "probes" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "probeInput": thumb, "epochs": probe_epochs}, f)

        elapsed = time.time() - t0
        eta = (elapsed / idx) * (len(specs) - idx)
        last = metrics_rows[-1]
        print(
            f"[{idx:3d}/{len(specs)}] {run_id} | {time.time()-run_t0:.1f}s | "
            f"val_loss={last[2]:.4f} val_acc={last[4]:.3f} | ETA {eta:.0f}s",
            flush=True,
        )

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(OUT_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(OUT_DIR)))

    print(f"\nDONE! Saved {len(specs)} CNN runs -> {ZIP_PATH} ({ZIP_PATH.stat().st_size/1048576:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

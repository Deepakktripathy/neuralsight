"""
NeuralSight — Kaggle GAN Probe Recorder (All 84 runs, epochs 0..50)
===================================================================
Drop this entire file into a Kaggle notebook cell (GPU T4 recommended) and run.
Prints live progress on every run and writes:
  /kaggle/working/gan_probes.zip
containing:
  metrics/<runId>.csv   (epoch, g_loss, d_loss, d_real_acc, d_fake_acc)
  weights/<runId>.json  (per-epoch layer mean/std/norm/gradNorm)
  probes/<runId>.json   (4 fixed-seed generated 16x16 samples + real D(G(z)) scores)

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
EPOCHS = 5 if SMOKE_TEST else 50
SEED = 42
Z_DIM = 16
OUT_DIR = Path("/kaggle/working/gan_export") if Path("/kaggle/working").exists() else Path("./gan_export")
ZIP_PATH = OUT_DIR.parent / "gan_probes.zip"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def r4(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return round(float(x), 4)

def build_run_specs():
    """Exact 84 GAN runIds matching src/v2/generated/traceIndex.ts."""
    specs = []
    datasets = ["art-landscapes", "celeba", "mnist"]
    opts = ["adam", "rmsprop", "sgd"]
    lrs = [0.0001, 0.001, 0.01, 0.1]

    for ds in datasets:
        # Failure modes (adam, cross-entropy, lr 0.01, b32)
        for fm in ("discriminator-overpowering", "mode-collapse"):
            specs.append({
                "runId": f"gan__{ds}__adam__cross-entropy__{fm}__lr0.01__b32",
                "dataset": ds, "optimizer": "adam", "loss": "cross-entropy",
                "lr": 0.01, "batch": 32, "failureMode": fm,
            })
        for opt in opts:
            # LR sweep
            for lr in lrs:
                specs.append({
                    "runId": f"gan__{ds}__{opt}__cross-entropy__lr{lr}__b32",
                    "dataset": ds, "optimizer": opt, "loss": "cross-entropy",
                    "lr": lr, "batch": 32, "failureMode": "none",
                })
            # Batch sweep
            for b in (64, 128):
                specs.append({
                    "runId": f"gan__{ds}__{opt}__cross-entropy__lr0.01__b{b}",
                    "dataset": ds, "optimizer": opt, "loss": "cross-entropy",
                    "lr": 0.01, "batch": b, "failureMode": "none",
                })
            # Loss variants
            loss_lrs = (0.001, 0.01) if opt == "adam" else (0.01,)
            for lv in ("huber", "mse"):
                for lr in loss_lrs:
                    specs.append({
                        "runId": f"gan__{ds}__{opt}__{lv}__default__lr{lr}__b32",
                        "dataset": ds, "optimizer": opt, "loss": lv,
                        "lr": lr, "batch": 32, "failureMode": "none",
                    })
    return specs

def make_gan_dataset(ds: str):
    rng = np.random.default_rng(SEED + hash(ds) % 997)
    n = 256
    ch = 1 if ds == "mnist" else 3
    size = 16
    grid_y, grid_x = np.mgrid[0:size, 0:size] / float(size)
    imgs = np.zeros((n, ch, size, size), dtype=np.float32)
    for i in range(n):
        if ds == "mnist":
            cx, cy = 0.35 + 0.3 * rng.random(), 0.35 + 0.3 * rng.random()
            rad = 0.18 + 0.12 * rng.random()
            ring = np.exp(-((np.hypot(grid_x - cx, grid_y - cy) - rad) ** 2) / 0.008)
            imgs[i, 0] = ring
        elif ds == "celeba":
            face = np.exp(-((grid_x - 0.5) ** 2 / 0.08 + (grid_y - 0.5) ** 2 / 0.12))
            eyes = np.exp(-((grid_x - 0.36) ** 2 + (grid_y - 0.42) ** 2) / 0.006) + np.exp(-((grid_x - 0.64) ** 2 + (grid_y - 0.42) ** 2) / 0.006)
            imgs[i, 0] = np.clip(0.8 * face - 0.4 * eyes + 0.1 * rng.random(), 0, 1)
            imgs[i, 1] = np.clip(0.65 * face - 0.35 * eyes + 0.1 * rng.random(), 0, 1)
            imgs[i, 2] = np.clip(0.55 * face - 0.3 * eyes + 0.1 * rng.random(), 0, 1)
        else:
            horizon = 0.45 + 0.15 * rng.random()
            sky = (grid_y < horizon).astype(np.float32)
            ground = 1.0 - sky
            imgs[i, 0] = np.clip(0.3 * sky + 0.25 * ground + 0.2 * np.sin(grid_x * 6.0), 0, 1)
            imgs[i, 1] = np.clip(0.5 * sky + 0.55 * ground + 0.1 * np.cos(grid_x * 5.0), 0, 1)
            imgs[i, 2] = np.clip(0.85 * sky + 0.2 * ground, 0, 1)
    imgs = imgs * 2.0 - 1.0  # [-1, 1] for Tanh generator output
    return torch.tensor(imgs, dtype=torch.float32), ch, size

class Generator(nn.Module):
    def __init__(self, z_dim: int, out_ch: int, size: int):
        super().__init__()
        self.out_ch = out_ch
        self.size = size
        self.net = nn.Sequential(
            nn.Linear(z_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, out_ch * size * size),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z).view(-1, self.out_ch, self.size, self.size)

class Discriminator(nn.Module):
    def __init__(self, in_ch: int, size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch * size * size, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x.flatten(1))

def make_opt(params, name: str, lr: float):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, betas=(0.5, 0.999))
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    return torch.optim.SGD(params, lr=lr, momentum=0.5)

def adv_loss(logits, target, loss_name: str):
    if loss_name == "cross-entropy":
        return F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    return F.huber_loss(probs, target) if loss_name == "huber" else F.mse_loss(probs, target)

def collect_layer_stats(g_net: nn.Module, d_net: nn.Module, include_grad: bool):
    stats = []
    for prefix, model in (("G", g_net), ("D", d_net)):
        for name, p in model.named_parameters():
            if not p.requires_grad or p.ndim < 2:
                continue
            d = p.detach()
            item = {"name": f"{prefix}.{name}", "mean": r4(d.mean().item()), "std": r4(d.std().item() if d.numel() > 1 else 0.0), "norm": r4(d.norm().item())}
            if include_grad:
                item["gradNorm"] = r4(p.grad.detach().norm().item() if p.grad is not None else 0.0)
            stats.append(item)
    return stats

@torch.no_grad()
def record_probe(g_net, d_net, fixed_z, real_sample, loss_name, epoch):
    g_net.eval()
    d_net.eval()
    fake = g_net(fixed_z)
    d_fake_logits = d_net(fake)
    d_real_logits = d_net(real_sample)
    d_scores = torch.sigmoid(d_fake_logits).squeeze(-1).cpu().tolist()
    d_fake_acc = float((torch.sigmoid(d_fake_logits) < 0.5).float().mean().item())
    d_real_acc = float((torch.sigmoid(d_real_logits) >= 0.5).float().mean().item())
    g_loss = float(adv_loss(d_fake_logits, torch.ones_like(d_fake_logits), loss_name).item())
    d_loss = float(0.5 * (adv_loss(d_real_logits, torch.ones_like(d_real_logits), loss_name) + adv_loss(d_fake_logits, torch.zeros_like(d_fake_logits), loss_name)).item())
    # Quantize generated 16x16 samples to [0, 1] rounded arrays (channel-last if RGB, 2D if grayscale)
    fake_01 = ((fake.cpu().numpy() + 1.0) * 0.5).clip(0, 1)
    samples = []
    for k in range(fake_01.shape[0]):
        arr = fake_01[k]
        if arr.shape[0] == 1:
            samples.append([[round(float(v), 2) for v in row] for row in arr[0]])
        else:
            hwc = np.transpose(arr, (1, 2, 0))
            samples.append([[[round(float(c), 2) for c in px] for px in row] for row in hwc])
    return {
        "epoch": epoch,
        "gLoss": r4(g_loss),
        "dLoss": r4(d_loss),
        "dRealAcc": r4(d_real_acc),
        "dFakeAcc": r4(d_fake_acc),
        "dScores": [r4(s) for s in d_scores],
        "samples": samples,
    }

def main():
    t0 = time.time()
    print(f"[GAN Probes] Device: {DEVICE} | SMOKE_TEST={SMOKE_TEST} | EPOCHS={EPOCHS}", flush=True)
    for sub in ("metrics", "weights", "probes"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    ds_cache = {ds: make_gan_dataset(ds) for ds in ("art-landscapes", "celeba", "mnist")}
    specs = build_run_specs()
    if SMOKE_TEST:
        specs = [specs[0], specs[28], specs[56]]
    print(f"[GAN Probes] Running {len(specs)} configurations -> {OUT_DIR}", flush=True)

    fixed_z_cpu = torch.randn(4, Z_DIM, generator=torch.Generator().manual_seed(SEED))

    for idx, spec in enumerate(specs, start=1):
        run_t0 = time.time()
        set_seed(SEED + idx)
        real_x, ch, size = ds_cache[spec["dataset"]]
        g_net = Generator(Z_DIM, ch, size).to(DEVICE)
        d_net = Discriminator(ch, size).to(DEVICE)
        fm = spec["failureMode"]
        g_lr = spec["lr"] * (0.05 if fm == "discriminator-overpowering" else 1.0)
        d_lr = spec["lr"] * (4.0 if fm == "discriminator-overpowering" else 1.0)
        opt_g = make_opt(g_net.parameters(), spec["optimizer"], g_lr)
        opt_d = make_opt(d_net.parameters(), spec["optimizer"], d_lr)
        loader = DataLoader(TensorDataset(real_x), batch_size=spec["batch"], shuffle=True)

        fixed_z = fixed_z_cpu.to(DEVICE)
        real_probe = real_x[:8].to(DEVICE)
        metrics_rows, weights_epochs, probe_epochs = [], [], []

        p0 = record_probe(g_net, d_net, fixed_z, real_probe, spec["loss"], 0)
        metrics_rows.append((0, p0["gLoss"], p0["dLoss"], p0["dRealAcc"], p0["dFakeAcc"]))
        weights_epochs.append(collect_layer_stats(g_net, d_net, False))
        probe_epochs.append(p0)

        for ep in range(1, EPOCHS + 1):
            g_net.train()
            d_net.train()
            d_steps = 4 if fm == "discriminator-overpowering" else 1
            for (bx,) in loader:
                bx = bx.to(DEVICE)
                for _ in range(d_steps):
                    z = torch.randn(bx.size(0), Z_DIM, device=DEVICE)
                    if fm == "mode-collapse":
                        z = z * 0.05  # Near-constant latent input induces genuine mode collapse
                    fake = g_net(z).detach()
                    opt_d.zero_grad()
                    d_real = d_net(bx)
                    d_fake = d_net(fake)
                    d_loss = 0.5 * (adv_loss(d_real, torch.ones_like(d_real), spec["loss"]) + adv_loss(d_fake, torch.zeros_like(d_fake), spec["loss"]))
                    if torch.isfinite(d_loss):
                        d_loss.backward()
                        opt_d.step()
                z = torch.randn(bx.size(0), Z_DIM, device=DEVICE)
                if fm == "mode-collapse":
                    z = z * 0.05
                opt_g.zero_grad()
                d_gen = d_net(g_net(z))
                g_loss = adv_loss(d_gen, torch.ones_like(d_gen), spec["loss"])
                if torch.isfinite(g_loss):
                    g_loss.backward()
                    opt_g.step()

            pe = record_probe(g_net, d_net, fixed_z, real_probe, spec["loss"], ep)
            metrics_rows.append((ep, pe["gLoss"], pe["dLoss"], pe["dRealAcc"], pe["dFakeAcc"]))
            weights_epochs.append(collect_layer_stats(g_net, d_net, True))
            probe_epochs.append(pe)

        run_id = spec["runId"]
        with open(OUT_DIR / "metrics" / f"{run_id}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "g_loss", "d_loss", "d_real_acc", "d_fake_acc"])
            for row in metrics_rows:
                w.writerow([row[0], r4(row[1]), r4(row[2]), r4(row[3]), r4(row[4])])

        with open(OUT_DIR / "weights" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "weights": weights_epochs}, f)

        with open(OUT_DIR / "probes" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "fixedSeeds": [0, 1, 2, 3], "epochs": probe_epochs}, f)

        elapsed = time.time() - t0
        eta = (elapsed / idx) * (len(specs) - idx)
        last = metrics_rows[-1]
        print(
            f"[{idx:2d}/{len(specs)}] {run_id} | {time.time()-run_t0:.1f}s | "
            f"G={last[1]:.3f} D={last[2]:.3f} D_real={last[3]:.2f} D_fake={last[4]:.2f} | ETA {eta:.0f}s",
            flush=True,
        )

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(OUT_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(OUT_DIR)))

    print(f"\nDONE! Saved {len(specs)} GAN runs -> {ZIP_PATH} ({ZIP_PATH.stat().st_size/1048576:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

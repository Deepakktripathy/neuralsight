"""
NeuralSight — Kaggle RNN/LSTM/GRU Probe Recorder (All 114 runs, epochs 0..100)
==============================================================================
Drop this entire file into a Kaggle notebook cell and run.
Prints live progress on every run and writes:
  /kaggle/working/rnn_probes.zip
containing:
  metrics/<runId>.csv   (epoch, train_loss, val_loss, train_acc/r2, val_acc/r2, ...)
  weights/<runId>.json  (per-epoch layer mean/std/norm/gradNorm)
  probes/<runId>.json   (per-epoch real hidden/cell states [first 4 dims] & |dL/dh_t|)

Set SMOKE_TEST = True first for a fast ~10s sanity run (3 runs x 10 epochs).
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
EPOCHS = 10 if SMOKE_TEST else 100
SEED = 42
OUT_DIR = Path("/kaggle/working/rnn_export") if Path("/kaggle/working").exists() else Path("./rnn_export")
ZIP_PATH = OUT_DIR.parent / "rnn_probes.zip"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROBE_STRINGS = {
    "en-fr-translation": "The quick brown fox jumps over dog",
    "imdb-sentiment": "The acting was superb and heartwarming",
    "stock-price": "142.50 144.20 143.80 146.10 148.90",
}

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
    """Exact 114 RNN runIds matching src/v2/generated/traceIndex.ts."""
    specs = []
    configs = [
        ("en-fr-translation", "cross-entropy", ["huber", "mse"]),
        ("imdb-sentiment", "cross-entropy", ["huber", "mse"]),
        ("stock-price", "mse", ["huber"]),
    ]
    opts = ["adam", "rmsprop", "sgd"]
    lrs = [0.0001, 0.001, 0.01, 0.1]

    for ds, def_loss, extra_losses in configs:
        # Vanishing gradients (adam, def_loss, vanilla-rnn, u5, lr 0.01, b32)
        specs.append({
            "runId": f"rnn__{ds}__adam__{def_loss}__vanishing-gradients__lr0.01__b32",
            "dataset": ds, "optimizer": "adam", "loss": def_loss,
            "cell": "vanilla-rnn", "unroll": 5, "lr": 0.01, "batch": 32, "failureMode": "vanishing-gradients",
        })
        # Adam cell x unroll grid (excluding default lstm-u5)
        for cell in ("gru", "lstm", "vanilla-rnn"):
            for u in (3, 5, 8):
                if cell == "lstm" and u == 5:
                    continue
                specs.append({
                    "runId": f"rnn__{ds}__adam__{def_loss}__{cell}-u{u}__lr0.01__b32",
                    "dataset": ds, "optimizer": "adam", "loss": def_loss,
                    "cell": cell, "unroll": u, "lr": 0.01, "batch": 32, "failureMode": "none",
                })
        for opt in opts:
            # LR sweep
            for lr in lrs:
                specs.append({
                    "runId": f"rnn__{ds}__{opt}__{def_loss}__lr{lr}__b32",
                    "dataset": ds, "optimizer": opt, "loss": def_loss,
                    "cell": "lstm", "unroll": 5, "lr": lr, "batch": 32, "failureMode": "none",
                })
            # Batch sweep
            for b in (64, 128):
                specs.append({
                    "runId": f"rnn__{ds}__{opt}__{def_loss}__lr0.01__b{b}",
                    "dataset": ds, "optimizer": opt, "loss": def_loss,
                    "cell": "lstm", "unroll": 5, "lr": 0.01, "batch": b, "failureMode": "none",
                })
            # Loss variants at lstm-u5
            for lv in extra_losses:
                specs.append({
                    "runId": f"rnn__{ds}__{opt}__{lv}__lstm-u5__lr0.01__b32",
                    "dataset": ds, "optimizer": opt, "loss": lv,
                    "cell": "lstm", "unroll": 5, "lr": 0.01, "batch": 32, "failureMode": "none",
                })
            # Cross-opt cell variants
            if opt != "adam":
                for cell, u in [("gru", 5), ("lstm", 8), ("vanilla-rnn", 5)]:
                    specs.append({
                        "runId": f"rnn__{ds}__{opt}__{def_loss}__{cell}-u{u}__lr0.01__b32",
                        "dataset": ds, "optimizer": opt, "loss": def_loss,
                        "cell": cell, "unroll": u, "lr": 0.01, "batch": 32, "failureMode": "none",
                    })
    return specs

def make_seq_dataset(ds: str):
    rng = np.random.default_rng(SEED + hash(ds) % 997)
    probe_tokens = PROBE_STRINGS[ds].split()
    if ds == "en-fr-translation":
        vocab = ["<pad>", "The", "quick", "brown", "fox", "jumps", "over", "dog", "lazy", "black", "cat", "runs", "near", "river", "fast", "bird", "flies", "tree"]
        stoi = {w: i for i, w in enumerate(vocab)}
        itos = {i: w for w, i in stoi.items()}
        tmpls = [
            ["The", "quick", "brown", "fox", "jumps", "over", "dog"],
            ["The", "lazy", "black", "dog", "runs", "near", "tree"],
            ["The", "fast", "black", "bird", "flies", "over", "tree"],
            ["The", "quick", "brown", "cat", "jumps", "near", "river"],
        ]
        xs, ys = [], []
        for _ in range(300):
            s = list(tmpls[rng.integers(len(tmpls))])
            ids = [stoi[w] for w in s]
            xs.append(ids[:-1])
            ys.append(ids[1:])
        probe_in = torch.tensor([[stoi[w] for w in probe_tokens]], dtype=torch.long)
        return (torch.tensor(xs[:240]), torch.tensor(ys[:240])), (torch.tensor(xs[240:]), torch.tensor(ys[240:])), probe_tokens, probe_in, len(vocab), "lm", itos
    if ds == "imdb-sentiment":
        pos = ["superb", "heartwarming", "brilliant", "great", "wonderful", "amazing"]
        neg = ["terrible", "boring", "awful", "bad", "weak", "horrible"]
        neu = ["The", "acting", "was", "and", "film", "story", "felt", "movie"]
        vocab = ["<pad>"] + neu + pos + neg
        stoi = {w: i for i, w in enumerate(vocab)}
        xs, ys = [], []
        for i in range(300):
            lbl = i % 2
            pool = pos if lbl == 1 else neg
            w1, w2 = rng.choice(pool, size=2, replace=True)
            xs.append([stoi[w] for w in ["The", "acting", "was", str(w1), "and", str(w2)]])
            ys.append(lbl)
        perm = rng.permutation(300)
        xs = torch.tensor(np.array(xs)[perm])
        ys = torch.tensor(np.array(ys)[perm])
        probe_in = torch.tensor([[stoi[w] for w in probe_tokens]], dtype=torch.long)
        return (xs[:240], ys[:240]), (xs[240:], ys[240:]), probe_tokens, probe_in, len(vocab), "classification", {0: "Negative", 1: "Positive"}
    # stock-price
    vals = np.array([float(t) for t in probe_tokens], dtype=np.float32)
    t = np.linspace(0, 40 * math.pi, 360)
    s = 145.0 + 6.0 * np.sin(t) + 2.5 * np.cos(t * 2.3) + 0.04 * np.arange(len(t)) + rng.normal(0, 0.3, len(t))
    mu, sd = float(s.mean()), float(s.std())
    ns = (s - mu) / sd
    L = len(vals)
    xs = np.array([ns[i : i + L] for i in range(len(ns) - L - 1)], dtype=np.float32)[..., None]
    ys = np.array([ns[i + L] for i in range(len(ns) - L - 1)], dtype=np.float32)[..., None]
    probe_in = torch.tensor(((vals - mu) / sd), dtype=torch.float32).view(1, L, 1)
    return (torch.tensor(xs[:280]), torch.tensor(ys[:280])), (torch.tensor(xs[280:]), torch.tensor(ys[280:])), probe_tokens, probe_in, 1, "regression", {"mu": mu, "sd": sd}

class StepRNN(nn.Module):
    def __init__(self, mode: str, vocab_or_in: int, cell_type: str, fm: str):
        super().__init__()
        self.mode = mode
        self.cell_type = cell_type
        self.hid = 16
        if mode == "regression":
            self.in_proj = nn.Linear(1, 16)
        else:
            self.embed = nn.Embedding(vocab_or_in, 16)
        if cell_type == "lstm":
            self.cell = nn.LSTMCell(16, self.hid)
        elif cell_type == "gru":
            self.cell = nn.GRUCell(16, self.hid)
        else:
            self.cell = nn.RNNCell(16, self.hid, nonlinearity="tanh")
        out_dim = 1 if mode == "regression" else (2 if mode == "classification" else vocab_or_in)
        self.head = nn.Linear(self.hid, out_dim)
        if fm == "vanishing-gradients":
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.RNNCell, nn.LSTMCell, nn.GRUCell)):
                    for p in m.parameters():
                        if p.ndim >= 2:
                            nn.init.normal_(p, std=0.06)

    def forward(self, x: torch.Tensor, capture_states: bool = False):
        e = self.in_proj(x) if self.mode == "regression" else self.embed(x)
        b, T, _ = e.shape
        h = torch.zeros(b, self.hid, device=e.device)
        c = torch.zeros(b, self.hid, device=e.device) if self.cell_type == "lstm" else None
        h_list, c_list = [], []
        for t in range(T):
            xt = e[:, t, :]
            if self.cell_type == "lstm":
                h, c = self.cell(xt, (h, c))
                if capture_states:
                    h.retain_grad()
                    h_list.append(h)
                    c_list.append(c)
            else:
                h = self.cell(xt, h)
                if capture_states:
                    h.retain_grad()
                    h_list.append(h)
        if self.mode == "lm":
            if not capture_states:
                # collect sequentially
                h2 = torch.zeros(b, self.hid, device=e.device)
                c2 = torch.zeros(b, self.hid, device=e.device) if self.cell_type == "lstm" else None
                outs = []
                for t in range(T):
                    if self.cell_type == "lstm":
                        h2, c2 = self.cell(e[:, t, :], (h2, c2))
                    else:
                        h2 = self.cell(e[:, t, :], h2)
                    outs.append(self.head(h2))
                return torch.stack(outs, dim=1), h_list, c_list
            return torch.stack([self.head(ht) for ht in h_list], dim=1), h_list, c_list
        return self.head(h), h_list, c_list

def make_criterion(mode: str, loss_name: str, vocab_size: int):
    if mode == "lm":
        if loss_name == "cross-entropy":
            return lambda pred, y: F.cross_entropy(pred.reshape(-1, vocab_size), y.reshape(-1))
        fn = F.mse_loss if loss_name == "mse" else F.huber_loss
        return lambda pred, y: fn(F.softmax(pred, dim=-1), F.one_hot(y, vocab_size).float())
    if mode == "classification":
        if loss_name == "cross-entropy":
            return lambda pred, y: F.cross_entropy(pred, y)
        fn = F.mse_loss if loss_name == "mse" else F.huber_loss
        return lambda pred, y: fn(F.softmax(pred, dim=-1), F.one_hot(y, 2).float())
    return (lambda p, y: F.huber_loss(p, y)) if loss_name == "huber" else (lambda p, y: F.mse_loss(p, y))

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
    pred, _, _ = model(x.to(DEVICE))
    y = y.to(DEVICE)
    loss = float(crit(pred, y).item())
    if mode == "regression":
        ss_res = float(((y - pred) ** 2).sum().item())
        ss_tot = float(((y - y.mean()) ** 2).sum().item()) + 1e-8
        score = 1.0 - ss_res / ss_tot
    else:
        score = float((pred.argmax(dim=-1) == y).float().mean().item())
    return loss, score

def record_probe(model: StepRNN, probe_in: torch.Tensor, mode: str, meta, epoch: int):
    model.eval()
    model.zero_grad()
    x = probe_in.to(DEVICE)
    pred, h_list, c_list = model(x, capture_states=True)
    # Compute real |dL/dh_t| via a scalar loss on the final timestep
    final_val = pred[0, -1].norm() if mode == "lm" else pred[0].norm()
    final_val.backward()
    grads = [r4(h.grad.detach().norm().item() if h.grad is not None else 0.0) for h in h_list]
    h_vals = [[r4(v) for v in h[0, :4].detach().cpu().tolist()] for h in h_list]
    c_vals = [[r4(v) for v in c[0, :4].detach().cpu().tolist()] for c in c_list] if c_list else None
    if mode == "lm":
        top_id = int(pred[0, -1].argmax().item())
        prediction = meta.get(top_id, str(top_id))
    elif mode == "classification":
        prediction = meta[int(pred[0].argmax().item())]
    else:
        prediction = r4(float(pred[0, 0].item()) * meta["sd"] + meta["mu"])
    model.zero_grad()
    return {"epoch": epoch, "hiddenStates": h_vals, "cellStates": c_vals, "gradNormByStep": grads, "prediction": prediction}

def main():
    t0 = time.time()
    print(f"[RNN Probes] Device: {DEVICE} | SMOKE_TEST={SMOKE_TEST} | EPOCHS={EPOCHS}", flush=True)
    for sub in ("metrics", "weights", "probes"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    ds_cache = {ds: make_seq_dataset(ds) for ds in ("en-fr-translation", "imdb-sentiment", "stock-price")}
    specs = build_run_specs()
    if SMOKE_TEST:
        specs = [specs[0], specs[39], specs[78]]
    print(f"[RNN Probes] Running {len(specs)} configurations -> {OUT_DIR}", flush=True)

    for idx, spec in enumerate(specs, start=1):
        run_t0 = time.time()
        set_seed(SEED + idx)
        (tr_x, tr_y), (va_x, va_y), probe_tokens, probe_in, vocab_or_in, mode, meta = ds_cache[spec["dataset"]]
        model = StepRNN(mode, vocab_or_in, spec["cell"], spec["failureMode"]).to(DEVICE)
        crit = make_criterion(mode, spec["loss"], vocab_or_in)
        if spec["optimizer"] == "adam":
            opt = torch.optim.Adam(model.parameters(), lr=spec["lr"])
        elif spec["optimizer"] == "rmsprop":
            opt = torch.optim.RMSprop(model.parameters(), lr=spec["lr"])
        else:
            opt = torch.optim.SGD(model.parameters(), lr=spec["lr"], momentum=0.9)

        loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=spec["batch"], shuffle=True)
        metrics_rows, weights_epochs, probe_epochs = [], [], []

        tl, ts = eval_split(model, tr_x, tr_y, crit, mode)
        vl, vs = eval_split(model, va_x, va_y, crit, mode)
        metrics_rows.append((0, tl, vl, ts, vs))
        weights_epochs.append(collect_layer_stats(model, False))
        probe_epochs.append(record_probe(model, probe_in, mode, meta, 0))

        for ep in range(1, EPOCHS + 1):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                pred, _, _ = model(bx)
                loss = crit(pred, by)
                if torch.isfinite(loss):
                    loss.backward()
                    opt.step()
            tl, ts = eval_split(model, tr_x, tr_y, crit, mode)
            vl, vs = eval_split(model, va_x, va_y, crit, mode)
            metrics_rows.append((ep, tl, vl, ts, vs))
            weights_epochs.append(collect_layer_stats(model, True))
            probe_epochs.append(record_probe(model, probe_in, mode, meta, ep))

        run_id = spec["runId"]
        with open(OUT_DIR / "metrics" / f"{run_id}.csv", "w", newline="") as f:
            w = csv.writer(f)
            if mode == "regression":
                w.writerow(["epoch", "train_loss", "val_loss", "train_r2", "val_r2", "train_mae", "val_mae"])
                for ep, a, b, c, d in metrics_rows:
                    w.writerow([ep, r4(a), r4(b), r4(c), r4(d), r4(math.sqrt(max(0, a))), r4(math.sqrt(max(0, b)))])
            elif mode == "lm":
                w.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "perplexity"])
                for ep, a, b, c, d in metrics_rows:
                    w.writerow([ep, r4(a), r4(b), r4(c), r4(d), r4(math.exp(min(20.0, b)))])
            else:
                w.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
                for ep, a, b, c, d in metrics_rows:
                    w.writerow([ep, r4(a), r4(b), r4(c), r4(d)])

        with open(OUT_DIR / "weights" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "weights": weights_epochs}, f)

        with open(OUT_DIR / "probes" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "tokens": probe_tokens, "epochs": probe_epochs}, f)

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

    print(f"\nDONE! Saved {len(specs)} RNN runs -> {ZIP_PATH} ({ZIP_PATH.stat().st_size/1048576:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

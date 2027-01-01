"""
NeuralSight — Kaggle Transformer Probe Recorder (All 90 runs, epochs 0..100)
===========================================================================
Drop this entire file into a Kaggle notebook cell (GPU T4 recommended) and run.
It prints live progress on every run and writes:
  /kaggle/working/transformer_probes.zip
containing:
  metrics/<runId>.csv   (epoch, train_loss, val_loss, train_acc/r2, val_acc/r2, ...)
  weights/<runId>.json  (per-epoch layer mean/std/norm/gradNorm)
  probes/<runId>.json   (per-epoch real Q/K/V [first 4 dims] & exact N x N attn)

Set SMOKE_TEST = True first if you want a ~10s sanity run (3 runs x 10 epochs).
"""

import csv
import json
import math
import os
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
SMOKE_TEST = False          # Set True for a fast 3-run verification pass
EPOCHS = 10 if SMOKE_TEST else 100
SEED = 42
OUT_DIR = Path("/kaggle/working/transformer_export") if Path("/kaggle/working").exists() else Path("./transformer_export")
ZIP_PATH = OUT_DIR.parent / "transformer_probes.zip"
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
    """Exact 90 Transformer runIds matching src/v2/generated/traceIndex.ts."""
    specs = []
    opts = ["adam", "rmsprop", "sgd"]
    lrs = [0.0001, 0.001, 0.01, 0.1]

    for ds, default_loss, loss_variants in [
        ("en-fr-translation", "cross-entropy", ["huber", "mse"]),
        ("imdb-sentiment", "cross-entropy", ["huber", "mse"]),
        ("stock-price", "mse", ["huber"]),
    ]:
        # Attention collapse (adam, baseline loss, h2, lr 0.01, b32)
        specs.append({
            "runId": f"transformer__{ds}__adam__{default_loss}__attention-collapse__lr0.01__b32",
            "dataset": ds, "optimizer": "adam", "loss": default_loss,
            "heads": 2, "lr": 0.01, "batch": 32, "failureMode": "Attention Collapse",
        })
        for opt in opts:
            # Heads 1 and 4 at lr 0.01, b32
            for h in (1, 4):
                specs.append({
                    "runId": f"transformer__{ds}__{opt}__{default_loss}__h{h}__lr0.01__b32",
                    "dataset": ds, "optimizer": opt, "loss": default_loss,
                    "heads": h, "lr": 0.01, "batch": 32, "failureMode": "None",
                })
            # LR sweep (h2, b32)
            for lr in lrs:
                specs.append({
                    "runId": f"transformer__{ds}__{opt}__{default_loss}__lr{lr}__b32",
                    "dataset": ds, "optimizer": opt, "loss": default_loss,
                    "heads": 2, "lr": lr, "batch": 32, "failureMode": "None",
                })
            # Batch sweep (h2, lr 0.01)
            for b in (64, 128):
                specs.append({
                    "runId": f"transformer__{ds}__{opt}__{default_loss}__lr0.01__b{b}",
                    "dataset": ds, "optimizer": opt, "loss": default_loss,
                    "heads": 2, "lr": 0.01, "batch": b, "failureMode": "None",
                })
            # Loss variants (h2, lr 0.01, b32)
            for lv in loss_variants:
                specs.append({
                    "runId": f"transformer__{ds}__{opt}__{lv}__h2__lr0.01__b32",
                    "dataset": ds, "optimizer": opt, "loss": lv,
                    "heads": 2, "lr": 0.01, "batch": 32, "failureMode": "None",
                })
    return specs

# ----------------------------
# Self-contained probe-matched datasets
# ----------------------------
def make_en_fr_data():
    probe_tokens = PROBE_STRINGS["en-fr-translation"].split()
    vocab_words = [
        "<pad>", "The", "quick", "brown", "fox", "jumps", "over", "dog",
        "lazy", "black", "cat", "runs", "near", "river", "fast", "small",
        "bird", "flies", "above", "tree", "le", "rapide", "renard", "brun",
        "saute", "sur", "chien", "chat", "court", "oiseau", "vole", "arbre",
    ]
    stoi = {w: i for i, w in enumerate(vocab_words)}
    templates = [
        ["The", "quick", "brown", "fox", "jumps", "over", "dog"],
        ["The", "lazy", "black", "dog", "runs", "near", "tree"],
        ["The", "small", "brown", "cat", "jumps", "above", "river"],
        ["The", "fast", "black", "bird", "flies", "over", "tree"],
        ["The", "quick", "fox", "runs", "near", "brown", "dog"],
        ["The", "small", "cat", "jumps", "over", "lazy", "dog"],
        ["le", "renard", "brun", "saute", "sur", "le", "chien"],
        ["le", "chat", "rapide", "court", "sur", "le", "arbre"],
    ]
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    for _ in range(320):
        seq = list(templates[rng.integers(len(templates))])
        if rng.random() < 0.35:
            swap_i = int(rng.integers(1, len(seq) - 2))
            seq[swap_i], seq[swap_i + 1] = seq[swap_i + 1], seq[swap_i]
        ids = [stoi[w] for w in seq]
        xs.append(ids[:-1])
        ys.append(ids[1:])
    xs = torch.tensor(xs, dtype=torch.long)
    ys = torch.tensor(ys, dtype=torch.long)
    probe_ids = torch.tensor([[stoi[w] for w in probe_tokens]], dtype=torch.long)
    return (xs[:256], ys[:256]), (xs[256:], ys[256:]), probe_tokens, probe_ids, len(vocab_words), "lm"

def make_imdb_data():
    probe_tokens = PROBE_STRINGS["imdb-sentiment"].split()
    pos_words = ["superb", "heartwarming", "brilliant", "great", "wonderful", "amazing", "loved", "excellent"]
    neg_words = ["terrible", "boring", "awful", "bad", "weak", "horrible", "hated", "dull"]
    neutral = ["The", "acting", "was", "and", "film", "story", "felt", "very", "quite", "movie", "plot", "ending"]
    vocab_words = ["<pad>"] + neutral + pos_words + neg_words
    stoi = {w: i for i, w in enumerate(vocab_words)}
    rng = np.random.default_rng(SEED + 1)
    xs, ys = [], []
    for i in range(320):
        label = i % 2
        pool = pos_words if label == 1 else neg_words
        w1, w2 = rng.choice(pool, size=2, replace=True)
        seq = ["The", "acting", "was", str(w1), "and", str(w2)]
        if rng.random() < 0.4:
            seq[1] = str(rng.choice(["film", "story", "movie", "plot"]))
        xs.append([stoi[w] for w in seq])
        ys.append(label)
    perm = rng.permutation(len(xs))
    xs = torch.tensor(np.array(xs)[perm], dtype=torch.long)
    ys = torch.tensor(np.array(ys)[perm], dtype=torch.long)
    probe_ids = torch.tensor([[stoi[w] for w in probe_tokens]], dtype=torch.long)
    return (xs[:256], ys[:256]), (xs[256:], ys[256:]), probe_tokens, probe_ids, len(vocab_words), "classification"

def make_stock_data():
    probe_tokens = PROBE_STRINGS["stock-price"].split()
    probe_vals = np.array([float(t) for t in probe_tokens], dtype=np.float32)
    rng = np.random.default_rng(SEED + 2)
    t = np.linspace(0, 40 * math.pi, 400)
    series = 145.0 + 6.0 * np.sin(t) + 2.5 * np.cos(t * 2.3) + 0.04 * np.arange(len(t)) + rng.normal(0, 0.35, len(t))
    mu, sd = float(series.mean()), float(series.std())
    norm_s = (series - mu) / sd
    seq_len = len(probe_vals)
    xs, ys = [], []
    for i in range(len(norm_s) - seq_len - 1):
        xs.append(norm_s[i : i + seq_len])
        ys.append(norm_s[i + seq_len])
    xs = torch.tensor(np.array(xs), dtype=torch.float32).unsqueeze(-1)
    ys = torch.tensor(np.array(ys), dtype=torch.float32).unsqueeze(-1)
    probe_in = torch.tensor(((probe_vals - mu) / sd), dtype=torch.float32).view(1, seq_len, 1)
    return (xs[:300], ys[:300]), (xs[300:], ys[300:]), probe_tokens, probe_in, 1, "regression"

# ----------------------------
# Self-Attention Model capturing real Q, K, V, and attn
# ----------------------------
class ProbeSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, collapse: bool = False):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.collapse = collapse
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        if collapse:
            # Tiny projections + high softmax temperature genuinely flatten attention to ~1/N
            with torch.no_grad():
                for proj in (self.w_q, self.w_k):
                    proj.weight.mul_(0.02)
                    proj.bias.zero_()

    def forward(self, x: torch.Tensor):
        b, n, _ = x.shape
        q = self.w_q(x).view(b, n, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(b, n, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(b, n, self.num_heads, self.d_k).transpose(1, 2)
        scale = math.sqrt(self.d_k) * (25.0 if self.collapse else 1.0)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, self.d_model)
        return self.w_o(ctx), (q, k, v, attn)

class TinyTransformer(nn.Module):
    def __init__(self, mode: str, vocab_or_in: int, num_heads: int, collapse: bool = False):
        super().__init__()
        self.mode = mode
        self.d_model = 32
        if mode == "regression":
            self.input_proj = nn.Linear(1, self.d_model)
        else:
            self.embed = nn.Embedding(vocab_or_in, self.d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 16, self.d_model) * 0.05)
        self.attn = ProbeSelfAttention(self.d_model, num_heads, collapse=collapse)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.ff = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.GELU(),
            nn.Linear(64, self.d_model),
        )
        self.norm2 = nn.LayerNorm(self.d_model)
        out_dim = 1 if mode == "regression" else (2 if mode == "classification" else vocab_or_in)
        self.head = nn.Linear(self.d_model, out_dim)

    def forward(self, x: torch.Tensor):
        h = self.input_proj(x) if self.mode == "regression" else self.embed(x)
        h = h + self.pos_embed[:, : h.size(1), :]
        a_out, probe = self.attn(h)
        h = self.norm1(h + a_out)
        h = self.norm2(h + self.ff(h))
        if self.mode == "lm":
            return self.head(h), probe
        return self.head(h.mean(dim=1)), probe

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
    if loss_name == "huber":
        return lambda pred, y: F.huber_loss(pred, y)
    return lambda pred, y: F.mse_loss(pred, y)

def make_optimizer(params, name: str, lr: float):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    return torch.optim.SGD(params, lr=lr, momentum=0.9)

def collect_layer_stats(model: nn.Module, include_grad: bool):
    stats = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.ndim < 2:
            continue
        data = p.detach()
        item = {
            "name": name,
            "mean": r4(data.mean().item()),
            "std": r4(data.std().item() if data.numel() > 1 else 0.0),
            "norm": r4(data.norm().item()),
        }
        if include_grad:
            item["gradNorm"] = r4(p.grad.detach().norm().item() if p.grad is not None else 0.0)
        stats.append(item)
    return stats

@torch.no_grad()
def evaluate_split(model, x, y, crit, mode):
    model.eval()
    x, y = x.to(DEVICE), y.to(DEVICE)
    pred, _ = model(x)
    loss = float(crit(pred, y).item())
    if mode == "regression":
        ss_res = float(((y - pred) ** 2).sum().item())
        ss_tot = float(((y - y.mean()) ** 2).sum().item()) + 1e-8
        score = 1.0 - ss_res / ss_tot
    else:
        score = float((pred.argmax(dim=-1) == y).float().mean().item())
    return loss, score

@torch.no_grad()
def record_probe(model: nn.Module, probe_in: torch.Tensor, epoch: int):
    model.eval()
    _, (q, k, v, attn) = model(probe_in.to(DEVICE))
    heads = []
    for h in range(attn.size(1)):
        qh = q[0, h, :, :4]
        kh = k[0, h, :, :4]
        vh = v[0, h, :, :4]
        # Pad if real d_k < 4 (not needed for d_model=32, h<=4, kept safe)
        if qh.size(-1) < 4:
            pad = 4 - qh.size(-1)
            qh, kh, vh = F.pad(qh, (0, pad)), F.pad(kh, (0, pad)), F.pad(vh, (0, pad))
        heads.append({
            "q": [[r4(c) for c in row] for row in qh.cpu().tolist()],
            "k": [[r4(c) for c in row] for row in kh.cpu().tolist()],
            "v": [[r4(c) for c in row] for row in vh.cpu().tolist()],
            "attn": [[r4(c) for c in row] for row in attn[0, h].cpu().tolist()],
        })
    return {"epoch": epoch, "heads": heads}

def main():
    t0 = time.time()
    print(f"[Transformer Probes] Device: {DEVICE} | SMOKE_TEST={SMOKE_TEST} | EPOCHS={EPOCHS}", flush=True)
    for sub in ("metrics", "weights", "probes"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    datasets = {
        "en-fr-translation": make_en_fr_data(),
        "imdb-sentiment": make_imdb_data(),
        "stock-price": make_stock_data(),
    }

    specs = build_run_specs()
    if SMOKE_TEST:
        specs = [specs[0], specs[1], specs[-1]]
    print(f"[Transformer Probes] Running {len(specs)} configurations -> {OUT_DIR}", flush=True)

    for idx, spec in enumerate(specs, start=1):
        run_t0 = time.time()
        set_seed(SEED + idx)
        (tr_x, tr_y), (va_x, va_y), probe_tokens, probe_in, vocab_or_in, mode = datasets[spec["dataset"]]
        model = TinyTransformer(
            mode=mode,
            vocab_or_in=vocab_or_in,
            num_heads=spec["heads"],
            collapse=(spec["failureMode"] == "Attention Collapse"),
        ).to(DEVICE)
        crit = make_criterion(mode, spec["loss"], vocab_or_in)
        opt = make_optimizer(model.parameters(), spec["optimizer"], spec["lr"])
        loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=spec["batch"], shuffle=True)

        metrics_rows = []
        weights_epochs = []
        probe_epochs = []

        # Epoch 0 baseline
        tr_loss, tr_score = evaluate_split(model, tr_x, tr_y, crit, mode)
        va_loss, va_score = evaluate_split(model, va_x, va_y, crit, mode)
        metrics_rows.append((0, tr_loss, va_loss, tr_score, va_score))
        weights_epochs.append(collect_layer_stats(model, include_grad=False))
        probe_epochs.append(record_probe(model, probe_in, 0))

        for ep in range(1, EPOCHS + 1):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                pred, _ = model(bx)
                loss = crit(pred, by)
                if torch.isfinite(loss):
                    loss.backward()
                    opt.step()
            tr_loss, tr_score = evaluate_split(model, tr_x, tr_y, crit, mode)
            va_loss, va_score = evaluate_split(model, va_x, va_y, crit, mode)
            metrics_rows.append((ep, tr_loss, va_loss, tr_score, va_score))
            weights_epochs.append(collect_layer_stats(model, include_grad=True))
            probe_epochs.append(record_probe(model, probe_in, ep))

        run_id = spec["runId"]
        # Save metrics CSV
        with open(OUT_DIR / "metrics" / f"{run_id}.csv", "w", newline="") as f:
            w = csv.writer(f)
            if mode == "regression":
                w.writerow(["epoch", "train_loss", "val_loss", "train_r2", "val_r2", "train_mae", "val_mae"])
                for ep, tl, vl, ts, vs in metrics_rows:
                    w.writerow([ep, r4(tl), r4(vl), r4(ts), r4(vs), r4(math.sqrt(max(0, tl))), r4(math.sqrt(max(0, vl)))])
            elif mode == "lm":
                w.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "perplexity"])
                for ep, tl, vl, ts, vs in metrics_rows:
                    w.writerow([ep, r4(tl), r4(vl), r4(ts), r4(vs), r4(math.exp(min(20.0, vl)))])
            else:
                w.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
                for ep, tl, vl, ts, vs in metrics_rows:
                    w.writerow([ep, r4(tl), r4(vl), r4(ts), r4(vs)])

        # Save weights JSON
        with open(OUT_DIR / "weights" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "weights": weights_epochs}, f)

        # Save probe JSON
        with open(OUT_DIR / "probes" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "tokens": probe_tokens, "d_k": 4, "epochs": probe_epochs}, f)

        elapsed = time.time() - t0
        eta = (elapsed / idx) * (len(specs) - idx)
        last = metrics_rows[-1]
        row_sum = sum(probe_epochs[-1]["heads"][0]["attn"][0])
        print(
            f"[{idx:2d}/{len(specs)}] {run_id} | {time.time()-run_t0:.1f}s | "
            f"val_loss={last[2]:.4f} val_score={last[4]:.3f} attn_sum={row_sum:.3f} | ETA {eta:.0f}s",
            flush=True,
        )

    # Zip archive
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(OUT_DIR.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=str(file_path.relative_to(OUT_DIR)))

    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\nDONE! Saved {len(specs)} Transformer runs -> {ZIP_PATH} ({zip_mb:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

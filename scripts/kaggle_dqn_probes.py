"""
NeuralSight — Kaggle DQN Probe Recorder (All 108 runs, episodes 0..150)
=======================================================================
Drop this entire file into a Kaggle notebook cell (GPU optional; CPU is fast
for small MLP Q-networks) and run. Prints live progress and writes:
  /kaggle/working/dqn_probes.zip
containing:
  metrics/<runId>.csv   (epoch, mean_reward, epsilon, td_loss, episode_length)
  weights/<runId>.json  (per-episode layer mean/std/norm/gradNorm)
  probes/<runId>.json   (per-episode real rollout steps, Q-values, & Gridworld grids)

Set SMOKE_TEST = True first for a ~10s sanity run (3 runs x 15 episodes).
"""

import csv
import json
import math
import random
import time
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import gymnasium as gym
    HAS_GYM = True
except ImportError:
    HAS_GYM = False

# ----------------------------
# Config
# ----------------------------
SMOKE_TEST = False          # Set True for a fast 3-run verification pass
EPISODES = 15 if SMOKE_TEST else 150
SEED = 42
MAX_PROBE_STEPS = 16        # Matches TICKS_PER_EPOCH = 16 in NeuralSight
OUT_DIR = Path("/kaggle/working/dqn_export") if Path("/kaggle/working").exists() else Path("./dqn_export")
ZIP_PATH = OUT_DIR.parent / "dqn_probes.zip"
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
    """Exact 108 DQN runIds matching src/v2/generated/traceIndex.ts."""
    specs = []
    envs = ["cartpole", "gridworld-maze", "market-trading"]
    opts = ["adam", "rmsprop", "sgd"]
    lrs = [0.0001, 0.001, 0.01, 0.1]

    for env in envs:
        # Poor exploration (adam, mse, lr 0.01, b32)
        specs.append({
            "runId": f"dqn__{env}__adam__mse__poor-exploration__lr0.01__b32",
            "env": env, "optimizer": "adam", "loss": "mse",
            "schedule": "Fast (Greedy)", "gamma": 0.9, "lr": 0.01, "batch": 32,
            "failureMode": "Poor Exploration",
        })
        # Adam full schedule x gamma grid (excluding default standard-g0.9 which is lr0.01__b32)
        for sched_slug, sched_name in [("fast", "Fast (Greedy)"), ("high", "High Exploration"), ("standard", "Standard")]:
            for g in (0.5, 0.9, 0.99):
                if sched_slug == "standard" and g == 0.9:
                    continue
                specs.append({
                    "runId": f"dqn__{env}__adam__mse__{sched_slug}-g{g}__lr0.01__b32",
                    "env": env, "optimizer": "adam", "loss": "mse",
                    "schedule": sched_name, "gamma": g, "lr": 0.01, "batch": 32,
                    "failureMode": "None",
                })
        # All optimizers
        for opt in opts:
            # Huber variant
            specs.append({
                "runId": f"dqn__{env}__{opt}__huber__standard-g0.9__lr0.01__b32",
                "env": env, "optimizer": opt, "loss": "huber",
                "schedule": "Standard", "gamma": 0.9, "lr": 0.01, "batch": 32,
                "failureMode": "None",
            })
            # LR sweep
            for lr in lrs:
                specs.append({
                    "runId": f"dqn__{env}__{opt}__mse__lr{lr}__b32",
                    "env": env, "optimizer": opt, "loss": "mse",
                    "schedule": "Standard", "gamma": 0.9, "lr": lr, "batch": 32,
                    "failureMode": "None",
                })
            # Batch sweep
            for b in (64, 128):
                specs.append({
                    "runId": f"dqn__{env}__{opt}__mse__lr0.01__b{b}",
                    "env": env, "optimizer": opt, "loss": "mse",
                    "schedule": "Standard", "gamma": 0.9, "lr": 0.01, "batch": b,
                    "failureMode": "None",
                })
            if opt != "adam":
                for sched_slug, sched_name in [("fast", "Fast (Greedy)"), ("high", "High Exploration")]:
                    specs.append({
                        "runId": f"dqn__{env}__{opt}__mse__{sched_slug}-g0.9__lr0.01__b32",
                        "env": env, "optimizer": opt, "loss": "mse",
                        "schedule": sched_name, "gamma": 0.9, "lr": 0.01, "batch": 32,
                        "failureMode": "None",
                    })
                specs.append({
                    "runId": f"dqn__{env}__{opt}__mse__standard-g0.99__lr0.01__b32",
                    "env": env, "optimizer": opt, "loss": "mse",
                    "schedule": "Standard", "gamma": 0.99, "lr": 0.01, "batch": 32,
                    "failureMode": "None",
                })
    return specs

# ----------------------------
# Environments matching NeuralSight UI coordinates
# ----------------------------
class GridworldEnv:
    SIZE = 6
    START = (0, 0)
    GOAL = (5, 5)
    WALLS = {(2, 1), (2, 2), (4, 3), (1, 4)}
    HAZARDS = {(3, 2), (4, 1)}
    DELTAS = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # UP, DOWN, LEFT, RIGHT
    n_actions = 4
    state_dim = 4

    def __init__(self):
        self.x, self.y = self.START
        self.steps = 0

    def _state(self, x=None, y=None):
        x = self.x if x is None else x
        y = self.y if y is None else y
        return np.array([
            x / (self.SIZE - 1),
            y / (self.SIZE - 1),
            (self.GOAL[0] - x) / self.SIZE,
            (self.GOAL[1] - y) / self.SIZE,
        ], dtype=np.float32)

    def reset(self):
        self.x, self.y = self.START
        self.steps = 0
        return self._state()

    def step(self, action: int):
        dx, dy = self.DELTAS[action]
        nx, ny = max(0, min(self.SIZE - 1, self.x + dx)), max(0, min(self.SIZE - 1, self.y + dy))
        if (nx, ny) not in self.WALLS:
            self.x, self.y = nx, ny
        self.steps += 1
        if (self.x, self.y) == self.GOAL:
            return self._state(), 1.0, True
        if (self.x, self.y) in self.HAZARDS:
            return self._state(), -0.5, False
        done = self.steps >= 40
        return self._state(), -0.01, done

class CartPoleEnv:
    n_actions = 2
    state_dim = 4

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.gym_env = gym.make("CartPole-v1") if HAS_GYM else None
        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0

    def reset(self):
        self.steps = 0
        if self.gym_env is not None:
            obs, _ = self.gym_env.reset(seed=int(self.rng.integers(1_000_000)))
            self.state = np.array(obs, dtype=np.float32)
        else:
            self.state = self.rng.uniform(-0.05, 0.05, size=4).astype(np.float32)
        return self.state.copy()

    def step(self, action: int):
        self.steps += 1
        if self.gym_env is not None:
            obs, reward, terminated, truncated, _ = self.gym_env.step(action)
            self.state = np.array(obs, dtype=np.float32)
            return self.state.copy(), float(reward), bool(terminated or truncated)
        # Standard Barto-Sutton CartPole-v1 physics fallback
        x, x_dot, theta, theta_dot = self.state
        force = 10.0 if action == 1 else -10.0
        costh, sinth = math.cos(theta), math.sin(theta)
        temp = (force + 0.05 * theta_dot ** 2 * sinth) / 1.1
        thetaacc = (9.8 * sinth - costh * temp) / (0.5 * (4.0 / 3.0 - 0.1 * costh ** 2 / 1.1))
        xacc = temp - 0.05 * thetaacc * costh / 1.1
        x += 0.02 * x_dot
        x_dot += 0.02 * xacc
        theta += 0.02 * theta_dot
        theta_dot += 0.02 * thetaacc
        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        done = bool(abs(x) > 2.4 or abs(theta) > 12 * 2 * math.pi / 360 or self.steps >= 200)
        return self.state.copy(), 1.0, done

class MarketTradingEnv:
    n_actions = 3  # 0=BUY, 1=HOLD, 2=SELL
    state_dim = 4

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        t = np.arange(300, dtype=np.float32)
        noise = self.rng.normal(0, 0.8, size=len(t)).astype(np.float32)
        self.prices = np.clip(145.0 + 6.0 * np.cos(t * 0.15) + 3.5 * np.sin(t * 0.4) + 0.08 * t + noise, 110.0, 190.0)
        self.reset()

    def _obs(self):
        i = self.tick
        p = float(self.prices[i])
        prev = float(self.prices[max(0, i - 5)])
        mom = (p - prev) / max(1.0, prev)
        diffs = np.diff(self.prices[max(0, i - 14) : i + 1])
        gains = float(diffs[diffs > 0].sum()) if len(diffs) else 0.0
        losses = float(-diffs[diffs < 0].sum()) if len(diffs) else 1e-6
        rsi = gains / max(1e-6, gains + losses)
        ma_short = float(self.prices[max(0, i - 4) : i + 1].mean())
        ma_long = float(self.prices[max(0, i - 12) : i + 1].mean())
        macd = (ma_short - ma_long) / 10.0
        holdings = min(1.0, self.shares / 50.0)
        return np.array([mom * 10.0, rsi, holdings, macd], dtype=np.float32)

    def reset(self):
        self.tick = 12
        self.cash = 10000.0
        self.shares = 0
        self.prev_val = 10000.0
        self.steps = 0
        return self._obs()

    def step(self, action: int):
        price = float(self.prices[self.tick])
        if action == 0 and self.cash >= price * 10:  # BUY 10
            self.shares += 10
            self.cash -= price * 10
        elif action == 2 and self.shares >= 10:      # SELL 10
            self.shares -= 10
            self.cash += price * 10
        self.tick += 1
        self.steps += 1
        next_p = float(self.prices[min(self.tick, len(self.prices) - 1)])
        val = self.cash + self.shares * next_p
        reward = (val - self.prev_val) / 100.0
        self.prev_val = val
        done = self.steps >= 40 or self.tick >= len(self.prices) - 1
        return self._obs(), float(reward), done

    def snapshot(self):
        i = min(self.tick, len(self.prices) - 1)
        ma = float(self.prices[max(0, i - 4) : i + 1].mean())
        p = float(self.prices[i])
        return p, ma, self.cash, self.shares, self.cash + self.shares * p

def make_env(env_name: str, seed: int):
    if env_name == "gridworld-maze":
        return GridworldEnv()
    if env_name == "cartpole":
        return CartPoleEnv(seed)
    return MarketTradingEnv(seed)

# ----------------------------
# DQN Network & Helpers
# ----------------------------
class QNet(nn.Module):
    def __init__(self, state_dim: int, n_actions: int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 32)
        self.fc2 = nn.Linear(32, 32)
        self.out = nn.Linear(32, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

def get_epsilon(episode: int, schedule: str, poor: bool) -> float:
    if poor:
        return 0.0
    if schedule == "Fast (Greedy)":
        return max(0.05, 1.0 - episode / 40.0)
    if schedule == "High Exploration":
        return max(0.20, 1.0 - episode / 240.0)
    return max(0.05, 1.0 - episode / 120.0)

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
def compute_gridworld_grids(q_net: QNet):
    env = GridworldEnv()
    v_grid, p_grid = [], []
    for y in range(env.SIZE):
        v_row, p_row = [], []
        for x in range(env.SIZE):
            if (x, y) in env.WALLS:
                v_row.append(0.0)
                p_row.append(-1)
            else:
                st = torch.tensor(env._state(x, y), dtype=torch.float32, device=DEVICE).unsqueeze(0)
                q = q_net(st)[0]
                v_row.append(r4(q.max().item()))
                p_row.append(int(q.argmax().item()))
        v_grid.append(v_row)
        p_grid.append(p_row)
    return v_grid, p_grid

def main():
    t0 = time.time()
    print(f"[DQN Probes] Device: {DEVICE} | Gymnasium={HAS_GYM} | SMOKE_TEST={SMOKE_TEST} | EPISODES={EPISODES}", flush=True)
    for sub in ("metrics", "weights", "probes"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    specs = build_run_specs()
    if SMOKE_TEST:
        specs = [specs[0], specs[36], specs[72]]
    print(f"[DQN Probes] Running {len(specs)} configurations -> {OUT_DIR}", flush=True)

    for idx, spec in enumerate(specs, start=1):
        run_t0 = time.time()
        set_seed(SEED + idx)
        env = make_env(spec["env"], SEED + idx)
        q_net = QNet(env.state_dim, env.n_actions).to(DEVICE)
        target_net = QNet(env.state_dim, env.n_actions).to(DEVICE)
        target_net.load_state_dict(q_net.state_dict())

        if spec["optimizer"] == "adam":
            opt = torch.optim.Adam(q_net.parameters(), lr=spec["lr"])
        elif spec["optimizer"] == "rmsprop":
            opt = torch.optim.RMSprop(q_net.parameters(), lr=spec["lr"])
        else:
            opt = torch.optim.SGD(q_net.parameters(), lr=spec["lr"])

        loss_fn = F.huber_loss if spec["loss"] == "huber" else F.mse_loss
        replay = deque(maxlen=4000)
        batch_size = spec["batch"]
        gamma = spec["gamma"]
        poor = spec["failureMode"] == "Poor Exploration"

        metrics_rows = []
        weights_episodes = []
        probe_episodes = []
        env_key = "cartpole" if spec["env"] == "cartpole" else ("gridworld" if spec["env"] == "gridworld-maze" else "market")

        for ep in range(EPISODES + 1):
            eps = get_epsilon(ep, spec["schedule"], poor)
            s = env.reset()
            ep_reward = 0.0
            ep_losses = []
            ep_steps = 0
            probe_steps = []

            done = False
            while not done:
                with torch.no_grad():
                    q_vals = q_net(torch.tensor(s, dtype=torch.float32, device=DEVICE).unsqueeze(0))[0].cpu().numpy()
                exploring = random.random() < eps
                a = random.randrange(env.n_actions) if exploring else int(np.argmax(q_vals))
                ns, r, done = env.step(a)
                ep_reward += r
                ep_steps += 1

                if len(probe_steps) < MAX_PROBE_STEPS:
                    step_rec = {
                        "s": [r4(float(v)) for v in s],
                        "q": [r4(float(v)) for v in q_vals],
                        "a": int(a),
                        "r": r4(float(r)),
                        "exploring": bool(exploring),
                        "done": bool(done),
                    }
                    if env_key == "gridworld":
                        step_rec["x"] = int(env.x)
                        step_rec["y"] = int(env.y)
                    elif env_key == "market":
                        p, ma, cash, shares, val = env.snapshot()
                        step_rec.update({"price": r4(p), "ma": r4(ma), "cash": r4(cash), "shares": int(shares), "portfolio": r4(val)})
                    probe_steps.append(step_rec)

                if ep > 0:
                    replay.append((s, a, r, ns, float(done)))
                    if len(replay) >= batch_size:
                        batch = random.sample(replay, batch_size)
                        bs = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32, device=DEVICE)
                        ba = torch.tensor([b[1] for b in batch], dtype=torch.long, device=DEVICE).unsqueeze(1)
                        br = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=DEVICE)
                        bns = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32, device=DEVICE)
                        bd = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=DEVICE)
                        q_pred = q_net(bs).gather(1, ba).squeeze(1)
                        with torch.no_grad():
                            q_next = target_net(bns).max(1)[0]
                            q_target = br + gamma * q_next * (1.0 - bd)
                        loss = loss_fn(q_pred, q_target)
                        if torch.isfinite(loss):
                            opt.zero_grad()
                            loss.backward()
                            opt.step()
                            ep_losses.append(float(loss.item()))
                s = ns

            if ep > 0 and ep % 10 == 0:
                target_net.load_state_dict(q_net.state_dict())

            mean_td = float(np.mean(ep_losses)) if ep_losses else 0.0
            metrics_rows.append((ep, ep_reward, eps, mean_td, ep_steps))
            weights_episodes.append(collect_layer_stats(q_net, include_grad=bool(ep_losses)))

            ep_probe = {"episode": ep, "eps": r4(eps), "steps": probe_steps}
            if env_key == "gridworld":
                vg, pg = compute_gridworld_grids(q_net)
                ep_probe["valueGrid"] = vg
                ep_probe["policyGrid"] = pg
            probe_episodes.append(ep_probe)

        run_id = spec["runId"]
        with open(OUT_DIR / "metrics" / f"{run_id}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "mean_reward", "epsilon", "td_loss", "episode_length"])
            for ep, rw, eps, td, el in metrics_rows:
                w.writerow([ep, r4(rw), r4(eps), r4(td), int(el)])

        with open(OUT_DIR / "weights" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "weights": weights_episodes}, f)

        with open(OUT_DIR / "probes" / f"{run_id}.json", "w") as f:
            json.dump({"runId": run_id, "env": env_key, "episodes": probe_episodes}, f)

        elapsed = time.time() - t0
        eta = (elapsed / idx) * (len(specs) - idx)
        last = metrics_rows[-1]
        print(
            f"[{idx:3d}/{len(specs)}] {run_id} | {time.time()-run_t0:.1f}s | "
            f"reward={last[1]:.2f} eps={last[2]:.2f} td={last[3]:.4f} len={last[4]} | ETA {eta:.0f}s",
            flush=True,
        )

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(OUT_DIR.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=str(file_path.relative_to(OUT_DIR)))

    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\nDONE! Saved {len(specs)} DQN runs -> {ZIP_PATH} ({zip_mb:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

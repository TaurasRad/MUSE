"""PPO trainer for connectome policies on named flight tasks."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam

from .device import device_label, select_device
from .policy import ConnectomeFlightPolicy

ProgressFn = Callable[[int, int], None]


def _bar(frac: float, width: int) -> str:
    frac = min(1.0, max(0.0, frac))
    filled = int(round(frac * width))
    return "#" * filled + "-" * (width - filled)


class TrainProgress:
    """In-place epoch counter plus a per-epoch loading bar."""

    def __init__(self, total_epochs: int) -> None:
        self.total = max(1, int(total_epochs))
        self._last_draw = 0.0
        self._last_len = 0

    def render(self, epoch: int, epoch_frac: float, phase: str, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_draw < 0.08:
            return
        self._last_draw = now
        epoch_frac = min(1.0, max(0.0, epoch_frac))
        overall = (epoch - 1 + epoch_frac) / self.total
        line = (
            f"epoch {epoch:>4d}/{self.total}  [{_bar(overall, 24)}] {100.0 * overall:5.1f}%"
            f"   [{_bar(epoch_frac, 24)}] {100.0 * epoch_frac:5.1f}%  {phase}"
        )
        pad = max(0, self._last_len - len(line))
        sys.stdout.write("\r" + line + (" " * pad))
        sys.stdout.flush()
        self._last_len = len(line)

    def log(self, message: str) -> None:
        sys.stdout.write("\n" + message + "\n")
        sys.stdout.flush()
        self._last_len = 0

    def close(self) -> None:
        sys.stdout.write("\n")
        sys.stdout.flush()
        self._last_len = 0


def checkpoint_payload(policy: ConnectomeFlightPolicy, task_cls, ev: dict | None = None, batch: int | None = None) -> dict:
    return {
        "model": policy.state_dict(),
        "task": task_cls.name,
        "action_names": list(task_cls.action_names),
        "eval": ev,
        "batch": batch,
    }


def save_checkpoint(path: Path, policy: ConnectomeFlightPolicy, task_cls, ev: dict | None = None, batch: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload(policy, task_cls, ev=ev, batch=batch), path)
    return path


def prune_batch_checkpoints(ckpt_dir: Path, task_name: str, keep: int = 0) -> None:
    """Optionally drop old `{task}_batch####.pt` files. keep<=0 means keep all."""
    if keep <= 0:
        return
    snaps = []
    for path in Path(ckpt_dir).glob(f"{task_name}_batch*.pt"):
        suffix = path.stem.rsplit("batch", 1)[-1]
        if suffix.isdigit():
            snaps.append((int(suffix), path))
    snaps.sort()
    for _, path in snaps[:-keep]:
        path.unlink(missing_ok=True)


def rollout(task, policy: ConnectomeFlightPolicy, horizon: int, on_step: ProgressFn | None = None) -> dict:
    obs = task.reset()
    keys = ("obs", "act", "logp", "rew", "done", "val")
    buf = {k: [] for k in keys}
    for t in range(horizon):
        action, logp, _, value = policy.act(obs)
        nxt, reward, done, _ = task.step(action)
        buf["obs"].append(obs)
        buf["act"].append(action)
        buf["logp"].append(float(logp.detach().cpu()))
        buf["rew"].append(reward)
        buf["done"].append(float(done))
        buf["val"].append(float(value.detach().cpu()))
        obs = nxt
        if done:
            obs = task.reset()
        if on_step is not None:
            on_step(t + 1, horizon)
    return {k: np.asarray(v) for k, v in buf.items()}


def gae(rew: np.ndarray, done: np.ndarray, val: np.ndarray, gamma: float = 0.99, lam: float = 0.95):
    adv = np.zeros_like(rew, dtype=np.float32)
    last = 0.0
    for t in range(len(rew) - 1, -1, -1):
        next_v = 0.0 if done[t] else (val[t + 1] if t + 1 < len(val) else 0.0)
        delta = rew[t] + gamma * next_v - val[t]
        last = delta + gamma * lam * (1.0 - done[t]) * last
        adv[t] = last
    ret = adv + val
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv, ret


def ppo_update(policy: ConnectomeFlightPolicy, opt: Adam, batch: dict, clip: float = 0.2) -> dict:
    device = policy.csr_values.device
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    act = torch.as_tensor(batch["act"], dtype=torch.float32, device=device)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=device)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=device)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32, device=device)

    mean, std, value = policy(obs)
    dist = torch.distributions.Normal(mean, std)
    logp = dist.log_prob(act).sum(-1)
    ratio = (logp - old_logp).exp()
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    policy_loss = -(torch.min(ratio * adv, clipped * adv)).mean()
    value_loss = torch.nn.functional.mse_loss(value, ret)
    entropy = dist.entropy().sum(-1).mean()
    loss = policy_loss + 0.5 * value_loss - 0.02 * entropy
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    return {
        "loss": float(loss.detach()),
        "policy": float(policy_loss.detach()),
        "value": float(value_loss.detach()),
    }


@torch.no_grad()
def evaluate(
    task_cls,
    policy: ConnectomeFlightPolicy,
    episodes: int = 4,
    task=None,
    on_progress: Callable[[float], None] | None = None,
) -> dict:
    lengths, returns, altitudes, path_errs, progresses, lands = [], [], [], [], [], []
    own_task = task is None
    if own_task:
        task = task_cls()
    try:
        max_steps = max(1, int(getattr(task, "max_steps", 1) or 1))
        for i in range(episodes):
            obs = task.reset(seed=2000 + i)
            total = 0.0
            steps = 0
            zs, perrs, dss = [], [], []
            landed = False
            done = False
            while not done:
                action, _, _, _ = policy.act(obs, deterministic=True)
                obs, reward, done, info = task.step(action)
                total += reward
                steps += 1
                zs.append(info.get("z", 0.0))
                if "path_error" in info:
                    perrs.append(info["path_error"])
                if "progress" in info:
                    dss.append(info["progress"])
                landed = landed or bool(info.get("landed"))
                if on_progress is not None:
                    inner = min(1.0, steps / max_steps)
                    on_progress((i + inner) / episodes)
            lengths.append(steps)
            returns.append(total)
            altitudes.append(float(np.mean(zs)) if zs else 0.0)
            path_errs.append(float(np.mean(perrs)) if perrs else 0.0)
            progresses.append(float(np.mean(dss)) if dss else 0.0)
            lands.append(float(landed))
            if on_progress is not None:
                on_progress((i + 1) / episodes)
    finally:
        if own_task and hasattr(task, "close"):
            task.close()
    out = {
        "return": float(np.mean(returns)),
        "length": float(np.mean(lengths)),
        "altitude": float(np.mean(altitudes)),
    }
    if any(path_errs):
        out["path_error"] = float(np.mean(path_errs))
        out["progress"] = float(np.mean(progresses))
    if any(lands) or getattr(task_cls, "name", "") == "cf_eight_land":
        out["land_rate"] = float(np.mean(lands))
    return out


def train(
    task_cls,
    steps: int,
    horizon: int = 512,
    lr: float = 3e-4,
    ckpt: Path | None = None,
    save_every: int = 25,
    keep_last: int = 0,
    epochs: int | None = None,
    device: str | None = "auto",
) -> dict:
    torch_device = select_device(device)
    policy = ConnectomeFlightPolicy().to(torch_device)
    opt = Adam(policy.parameters(), lr=lr)
    n_syn = int(policy.csr_values.numel())
    n_train = sum(int(p.numel()) for p in policy.parameters())
    print(f"device {device_label(torch_device)}")
    print(f"trainable {n_train}  connectome weights {n_syn}  (unlocked)")
    collected = 0
    n_batch = 0
    best = -1e18
    history = []
    total_epochs = epochs if epochs is not None else max(1, (steps + horizon - 1) // horizon)
    progress = TrainProgress(total_epochs)
    task = task_cls()
    eval_task = task_cls()
    try:
        while collected < steps:
            epoch = n_batch + 1

            def on_roll(step: int, total: int, epoch: int = epoch) -> None:
                progress.render(epoch, 0.72 * step / total, f"rollout {step}/{total}")

            batch = rollout(task, policy, horizon, on_step=on_roll)
            progress.render(epoch, 0.74, "update", force=True)
            adv, ret = gae(batch["rew"], batch["done"], batch["val"])
            batch["adv"] = adv
            batch["ret"] = ret
            stats = ppo_update(policy, opt, batch)
            collected += horizon
            n_batch += 1

            def on_eval(frac: float, epoch: int = epoch) -> None:
                progress.render(epoch, 0.74 + 0.26 * frac, f"eval {frac:.0%}")

            ev = evaluate(task_cls, policy, episodes=2, task=eval_task, on_progress=on_eval)
            progress.render(n_batch, 1.0, "done", force=True)
            history.append({"step": collected, "batch": n_batch, **stats, **ev})
            if ckpt is not None and save_every > 0 and n_batch % save_every == 0:
                snap = save_checkpoint(
                    ckpt.parent / f"{task_cls.name}_batch{n_batch:04d}.pt",
                    policy,
                    task_cls,
                    ev=ev,
                    batch=n_batch,
                )
                latest = ckpt.parent / f"{task_cls.name}_latest.pt"
                save_checkpoint(latest, policy, task_cls, ev=ev, batch=n_batch)
                prune_batch_checkpoints(ckpt.parent, task_cls.name, keep=keep_last)
                keep_msg = "all" if keep_last <= 0 else str(keep_last)
                progress.log(f"saved {snap.name}  latest {latest.name}  keep {keep_msg}")
            if ckpt is not None and ev["return"] > best:
                best = ev["return"]
                save_checkpoint(ckpt, policy, task_cls, ev=ev, batch=n_batch)
    finally:
        progress.close()
        if hasattr(task, "close"):
            task.close()
        if hasattr(eval_task, "close"):
            eval_task.close()
    final = evaluate(task_cls, policy, episodes=5)
    if ckpt is not None:
        latest = ckpt.parent / f"{task_cls.name}_latest.pt"
        save_checkpoint(latest, policy, task_cls, ev=final, batch=n_batch)
        print(f"saved {latest}")
    print(json.dumps(final, indent=2))
    return {"history": history, "eval": final, "pools": policy.motor.pool_sizes()}

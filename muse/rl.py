"""PPO trainer for connectome policies on named flight tasks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam

from .policy import ConnectomeFlightPolicy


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


def rollout(task, policy: ConnectomeFlightPolicy, horizon: int) -> dict:
    obs = task.reset()
    keys = ("obs", "act", "logp", "rew", "done", "val")
    buf = {k: [] for k in keys}
    for _ in range(horizon):
        action, logp, _, value = policy.act(obs)
        nxt, reward, done, _ = task.step(action)
        buf["obs"].append(obs)
        buf["act"].append(action)
        buf["logp"].append(float(logp.detach()))
        buf["rew"].append(reward)
        buf["done"].append(float(done))
        buf["val"].append(float(value.detach()))
        obs = nxt
        if done:
            obs = task.reset()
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
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32)
    act = torch.as_tensor(batch["act"], dtype=torch.float32)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32)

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
def evaluate(task_cls, policy: ConnectomeFlightPolicy, episodes: int = 4) -> dict:
    lengths, returns, altitudes, path_errs, progresses, lands = [], [], [], [], [], []
    task = task_cls()
    try:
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
            lengths.append(steps)
            returns.append(total)
            altitudes.append(float(np.mean(zs)) if zs else 0.0)
            path_errs.append(float(np.mean(perrs)) if perrs else 0.0)
            progresses.append(float(np.mean(dss)) if dss else 0.0)
            lands.append(float(landed))
    finally:
        if hasattr(task, "close"):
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
    save_every: int = 50,
) -> dict:
    policy = ConnectomeFlightPolicy()
    opt = Adam(policy.parameters(), lr=lr)
    collected = 0
    n_batch = 0
    best = -1e18
    history = []
    task = task_cls()
    try:
        if ckpt is not None:
            snap = save_checkpoint(ckpt.parent / f"{task_cls.name}_batch{n_batch:04d}.pt", policy, task_cls, batch=0)
            print(f"saved {snap}")
        while collected < steps:
            batch = rollout(task, policy, horizon)
            adv, ret = gae(batch["rew"], batch["done"], batch["val"])
            batch["adv"] = adv
            batch["ret"] = ret
            stats = ppo_update(policy, opt, batch)
            collected += horizon
            n_batch += 1
            ev = evaluate(task_cls, policy, episodes=2)
            row = {"step": collected, "batch": n_batch, **stats, **ev}
            history.append(row)
            extra = ""
            if "path_error" in ev:
                extra = f"  path {ev['path_error']:.2f}  prog {ev['progress']:.2f}"
            if "land_rate" in ev:
                extra += f"  land {ev['land_rate']:.2f}"
            print(
                f"batch {n_batch:4d}  step {collected:6d}  loss {stats['loss']:7.3f}  "
                f"return {ev['return']:7.2f}  len {ev['length']:6.1f}  z {ev['altitude']:.2f}{extra}"
            )
            if ckpt is not None and save_every > 0 and n_batch % save_every == 0:
                snap = save_checkpoint(
                    ckpt.parent / f"{task_cls.name}_batch{n_batch:04d}.pt",
                    policy,
                    task_cls,
                    ev=ev,
                    batch=n_batch,
                )
                print(f"saved {snap}")
            if ckpt is not None and ev["return"] > best:
                best = ev["return"]
                save_checkpoint(ckpt, policy, task_cls, ev=ev, batch=n_batch)
    finally:
        if hasattr(task, "close"):
            task.close()
    final = evaluate(task_cls, policy, episodes=5)
    if ckpt is not None:
        latest = ckpt.parent / f"{task_cls.name}_latest.pt"
        save_checkpoint(latest, policy, task_cls, ev=final, batch=n_batch)
        print(f"saved {latest}")
    print(json.dumps(final, indent=2))
    return {"history": history, "eval": final, "pools": policy.motor.pool_sizes()}

"""Train the MaleCNS graph to hover a two-wing FWMAV.

Usage:
    py -3 scripts/build_flight_weights.py
    py -3 scripts/train_flight.py
    py -3 scripts/train_flight.py --steps 40000 --eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.fwmav import FlappingWingHoverEnv  # noqa: E402
from muse.policy import ConnectomeFlightPolicy  # noqa: E402

CKPT_DIR = ROOT / "data" / "flight"


def rollout(env: FlappingWingHoverEnv, policy: ConnectomeFlightPolicy, horizon: int) -> dict:
    obs = env.reset()
    buf = {k: [] for k in ("obs", "act", "logp", "rew", "done")}
    for _ in range(horizon):
        action, logp, _ = policy.act(obs)
        nxt, reward, done, _ = env.step(action)
        buf["obs"].append(obs)
        buf["act"].append(action)
        buf["logp"].append(float(logp.detach()))
        buf["rew"].append(reward)
        buf["done"].append(float(done))
        obs = nxt
        if done:
            obs = env.reset()
    return {k: np.asarray(v) for k, v in buf.items()}


def advantages(rew: np.ndarray, done: np.ndarray, gamma: float = 0.99, lam: float = 0.95) -> np.ndarray:
    adv = np.zeros_like(rew, dtype=np.float32)
    gae = 0.0
    for t in range(len(rew) - 1, -1, -1):
        next_nonterminal = 1.0 - done[t]
        delta = rew[t]
        if t + 1 < len(rew):
            delta = rew[t]  # bootstrap-free 1-step; GAE still damps
        gae = delta + gamma * lam * next_nonterminal * gae
        adv[t] = gae
    ret = adv.copy()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv, ret


def ppo_update(policy: ConnectomeFlightPolicy, opt: Adam, batch: dict, clip: float = 0.2) -> float:
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32)
    act = torch.as_tensor(batch["act"], dtype=torch.float32)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32)

    mean, std = policy(obs)
    dist = torch.distributions.Normal(mean, std)
    logp = dist.log_prob(act).sum(-1)
    ratio = (logp - old_logp).exp()
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    policy_loss = -(torch.min(ratio * adv, clipped * adv)).mean()
    entropy = dist.entropy().sum(-1).mean()
    # Value-free: match return magnitude with a small action regularizer.
    loss = policy_loss - 0.01 * entropy + 0.001 * (mean.pow(2).mean())
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(policy: ConnectomeFlightPolicy, episodes: int = 5) -> dict:
    env = FlappingWingHoverEnv()
    lengths, returns, altitudes = [], [], []
    for i in range(episodes):
        obs = env.reset(seed=1000 + i)
        total = 0.0
        steps = 0
        zs = []
        done = False
        while not done and steps < env.max_steps:
            action, _, _ = policy.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total += reward
            steps += 1
            zs.append(info["z"])
        lengths.append(steps)
        returns.append(total)
        altitudes.append(float(np.mean(zs)))
    return {
        "return": float(np.mean(returns)),
        "length": float(np.mean(lengths)),
        "altitude": float(np.mean(altitudes)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--ckpt", type=Path, default=CKPT_DIR / "flight_policy.pt")
    args = parser.parse_args()

    policy = ConnectomeFlightPolicy()
    if args.ckpt.exists() and args.eval:
        policy.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        print(json.dumps(evaluate(policy), indent=2))
        return

    env = FlappingWingHoverEnv()
    opt = Adam(policy.parameters(), lr=args.lr)
    collected = 0
    best = -1e9
    while collected < args.steps:
        batch = rollout(env, policy, args.horizon)
        adv, ret = advantages(batch["rew"], batch["done"])
        batch["adv"] = adv
        batch["ret"] = ret
        loss = ppo_update(policy, opt, batch)
        collected += args.horizon
        stats = evaluate(policy, episodes=2)
        print(
            f"step {collected:6d}  loss {loss:7.3f}  "
            f"return {stats['return']:7.2f}  len {stats['length']:6.1f}  z {stats['altitude']:.2f}"
        )
        if stats["return"] > best:
            best = stats["return"]
            args.ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(policy.state_dict(), args.ckpt)
    print(f"saved {args.ckpt}")
    print(json.dumps(evaluate(policy), indent=2))


if __name__ == "__main__":
    main()

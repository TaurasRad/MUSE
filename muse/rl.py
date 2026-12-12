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
        "policy_kind": getattr(policy, "policy_kind", "connectome"),
        "weight_mode": policy.weight_mode,
        "circuit_mode": policy.circuit_mode,
        "action_names": list(task_cls.action_names),
        "eval": ev,
        "batch": batch,
    }


def save_checkpoint(path: Path, policy: ConnectomeFlightPolicy, task_cls, ev: dict | None = None, batch: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload(policy, task_cls, ev=ev, batch=batch), path)
    return path


def append_history(path: Path, record: dict) -> None:
    """Append one epoch record. The heavy checkpoints can be pruned; this line stays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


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
    policy.reset_memory()
    obs = task.reset()
    keys = ("obs", "act", "prev", "logp", "rew", "done", "val")
    buf = {k: [] for k in keys}
    done = False
    for t in range(horizon):
        prev = np.array(policy.prev_action.detach().cpu().numpy(), dtype=np.float32, copy=True).reshape(-1)
        action, logp, _, value = policy.act(obs)
        action = np.array(action, dtype=np.float32, copy=True)
        task.saccade_active = bool(policy.saccade_active)
        nxt, reward, done, info = task.step(action)
        policy.note_reward(obs, float(info.get("reward_pulse", 0.0)))
        buf["obs"].append(obs)
        buf["act"].append(action)
        buf["prev"].append(prev)
        buf["logp"].append(float(logp.detach().cpu()))
        buf["rew"].append(reward)
        buf["done"].append(float(done))
        buf["val"].append(float(value.detach().cpu()))
        obs = nxt
        if done:
            policy.reset_memory()
            obs = task.reset()
        if on_step is not None:
            on_step(t + 1, horizon)
    last_val = 0.0
    if not done:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=policy.bio_values.device).unsqueeze(0)
            _, _, val_t = policy(x, policy.prev_action)
            last_val = float(val_t.squeeze(0).detach().cpu())
    out = {k: np.asarray(v, dtype=np.float32) for k, v in buf.items()}
    out["last_val"] = float(last_val)
    return out


def gae(
    rew: np.ndarray,
    done: np.ndarray,
    val: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
    last_val: float = 0.0,
):
    adv = np.zeros_like(rew, dtype=np.float32)
    last = 0.0
    for t in range(len(rew) - 1, -1, -1):
        next_v = 0.0 if done[t] else (val[t + 1] if t + 1 < len(val) else last_val)
        delta = rew[t] + gamma * next_v - val[t]
        last = delta + gamma * lam * (1.0 - done[t]) * last
        adv[t] = last
    ret = adv + val
    return adv, ret


class _VecRollout:
    """Keep N parallel task instances and per-env previous actions across epochs."""

    def __init__(self, task_cls, n_envs: int, device: torch.device, act_dim: int) -> None:
        self.tasks = [task_cls() for _ in range(max(1, int(n_envs)))]
        self.n_envs = len(self.tasks)
        self.device = device
        self.obs = np.stack([t.reset() for t in self.tasks], axis=0).astype(np.float32)
        self.prev = torch.zeros(self.n_envs, act_dim, dtype=torch.float32, device=device)

    def collect(
        self,
        policy: ConnectomeFlightPolicy,
        steps_per_env: int,
        gamma: float = 0.99,
        lam: float = 0.95,
        on_step: ProgressFn | None = None,
    ) -> dict:
        n = self.n_envs
        obs_dim = self.obs.shape[1]
        act_dim = int(self.prev.shape[1])
        obs_b = np.empty((steps_per_env, n, obs_dim), dtype=np.float32)
        act_b = np.empty((steps_per_env, n, act_dim), dtype=np.float32)
        prev_b = np.empty((steps_per_env, n, act_dim), dtype=np.float32)
        logp_b = np.empty((steps_per_env, n), dtype=np.float32)
        rew_b = np.empty((steps_per_env, n), dtype=np.float32)
        done_b = np.empty((steps_per_env, n), dtype=np.float32)
        val_b = np.empty((steps_per_env, n), dtype=np.float32)

        for t in range(steps_per_env):
            prev_np = self.prev.detach().cpu().numpy().astype(np.float32, copy=True)
            actions, logps, vals, saccades, next_prev = policy.act_batch(self.obs, self.prev)
            obs_b[t] = self.obs
            act_b[t] = actions
            prev_b[t] = prev_np
            logp_b[t] = logps
            val_b[t] = vals
            self.prev = next_prev

            for i, task in enumerate(self.tasks):
                task.saccade_active = bool(saccades[i])
                nxt, reward, done, info = task.step(actions[i])
                pulse = float(info.get("reward_pulse", 0.0))
                if pulse > 0.0:
                    policy.note_reward(self.obs[i], pulse)
                rew_b[t, i] = float(reward)
                done_b[t, i] = float(done)
                if done:
                    self.obs[i] = task.reset()
                    self.prev[i].zero_()
                else:
                    self.obs[i] = nxt
            if on_step is not None:
                on_step((t + 1) * n, steps_per_env * n)

        with torch.no_grad():
            x = torch.as_tensor(self.obs, dtype=torch.float32, device=self.device)
            _, _, last_v_t = policy(x, self.prev)
            last_vals = last_v_t.detach().cpu().numpy().astype(np.float32)

        adv_b = np.empty_like(rew_b)
        ret_b = np.empty_like(rew_b)
        for i in range(n):
            adv_i, ret_i = gae(rew_b[:, i], done_b[:, i], val_b[:, i], gamma=gamma, lam=lam, last_val=float(last_vals[i]))
            adv_b[:, i] = adv_i
            ret_b[:, i] = ret_i

        total = steps_per_env * n
        return {
            "obs": obs_b.reshape(total, obs_dim),
            "act": act_b.reshape(total, act_dim),
            "prev": prev_b.reshape(total, act_dim),
            "logp": logp_b.reshape(total),
            "rew": rew_b.reshape(total),
            "done": done_b.reshape(total),
            "val": val_b.reshape(total),
            "adv": adv_b.reshape(total),
            "ret": ret_b.reshape(total),
        }

    def close(self) -> None:
        for task in self.tasks:
            if hasattr(task, "close"):
                task.close()


def _snapshot(opt: Adam, params: list[torch.nn.Parameter]):
    weights = [(p, p.detach().clone()) for p in params]
    states = []
    for p in params:
        state = opt.state.get(p)
        if not state:
            states.append((p, None))
            continue
        states.append(
            (
                p,
                {key: value.detach().clone() if torch.is_tensor(value) else value for key, value in state.items()},
            )
        )
    return weights, states


def _restore(opt: Adam, weights, states) -> None:
    with torch.no_grad():
        for param, saved in weights:
            param.copy_(saved)
        for param, state in states:
            if state is None:
                opt.state.pop(param, None)
                continue
            dest = opt.state[param]
            for key, value in state.items():
                if torch.is_tensor(value):
                    dest[key].copy_(value)
                else:
                    dest[key] = value


def _kl_step(policy, opt, actor_ids, obs, prev, act, old_logp, target_kl: float) -> float:
    """Step Adam, shrinking the actor lr until the batch stays inside the KL limit."""
    from .policy import _squash_log_prob

    params = [p for group in opt.param_groups for p in group["params"] if p.requires_grad]
    weights, states = _snapshot(opt, params)
    base_lrs = [group["lr"] for group in opt.param_groups]
    scales = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001)
    accepted = 0.0
    kept = None
    try:
        for i, scale in enumerate(scales):
            for group, base in zip(opt.param_groups, base_lrs):
                actor_group = any(id(p) in actor_ids for p in group["params"])
                group["lr"] = base * scale if actor_group else base
            opt.step()
            with torch.no_grad():
                mean, std, value = policy(obs, prev)
                new_logp, dist = _squash_log_prob(mean, std, act)
                accepted = float((old_logp - new_logp).mean())
                kept = (new_logp.detach(), value.detach(), dist.entropy().sum(-1).mean().detach())
            if accepted <= target_kl or i == len(scales) - 1:
                return accepted, kept
            _restore(opt, weights, states)
        return accepted, kept
    finally:
        for group, base in zip(opt.param_groups, base_lrs):
            group["lr"] = base


def ppo_update(
    policy: ConnectomeFlightPolicy,
    opt: Adam,
    batch: dict,
    clip: float = 0.2,
    ppo_epochs: int = 4,
    minibatch: int = 256,
    target_kl: float = 0.03,
    prior_coef: float = 1e-3,
    ent_coef: float = 0.002,
) -> dict:
    from .policy import _squash_log_prob

    device = policy.bio_values.device
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    act = torch.as_tensor(batch["act"], dtype=torch.float32, device=device)
    prev = torch.as_tensor(batch["prev"], dtype=torch.float32, device=device)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=device)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=device)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32, device=device)
    n = int(obs.shape[0])
    mb = max(1, min(int(minibatch), n))
    last = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "kl": 0.0, "prior": 0.0}
    stopped = False
    actor_ids = {id(p) for p in policy.actor_parameters()}
    for _epoch in range(max(1, int(ppo_epochs))):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, mb):
            idx = perm[start : start + mb]
            adv_mb = adv[idx]
            adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
            mean, std, value = policy(obs[idx], prev[idx])
            logp, dist = _squash_log_prob(mean, std, act[idx])
            ratio = (logp - old_logp[idx]).exp()
            clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
            policy_loss = -(torch.min(ratio * adv_mb, clipped * adv_mb)).mean()
            value_loss = torch.nn.functional.mse_loss(value, ret[idx])
            entropy = dist.entropy().sum(-1).mean()
            prior = policy.weight_prior()
            loss = policy_loss + 0.5 * value_loss - ent_coef * entropy + prior_coef * prior
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.actor_parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(policy.critic_parameters(), 1.0)
            approx_kl, kept = _kl_step(
                policy, opt, actor_ids, obs[idx], prev[idx], act[idx], old_logp[idx], target_kl
            )
            policy.clamp_log_std()
            if kept is not None:
                new_logp, new_value, new_entropy = kept
                ratio = (new_logp - old_logp[idx]).exp()
                clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
                policy_loss = -(torch.min(ratio * adv_mb, clipped * adv_mb)).mean()
                value_loss = torch.nn.functional.mse_loss(new_value, ret[idx])
                entropy = new_entropy
            last = {
                "policy": float(policy_loss.detach()),
                "value": float(value_loss.detach()),
                "entropy": float(entropy.detach()),
                "kl": approx_kl,
                "prior": float(prior.detach()),
            }
            if approx_kl > target_kl:
                stopped = True
                break
        if stopped:
            break
    with torch.no_grad():
        _mean, _std, value = policy(obs, prev)
        resid = ret - value
        explained = 1.0 - float(resid.var() / (ret.var() + 1e-8))
    last["explained_variance"] = explained
    last["loss"] = last["policy"] + 0.5 * last["value"]
    return last


@torch.no_grad()
def evaluate(
    task_cls,
    policy: ConnectomeFlightPolicy,
    episodes: int = 4,
    task=None,
    on_progress: Callable[[float], None] | None = None,
) -> dict:
    lengths, returns, altitudes, path_errs, progresses, lands = [], [], [], [], [], []
    finisheds, collideds, reds, pefs, agvs, energies, rgss, proc_ms = [], [], [], [], [], [], [], []
    layout_hits: dict[str, list[bool]] = {}
    own_task = task is None
    if own_task:
        task = task_cls()
    was_training = policy.training
    policy.eval()
    try:
        max_steps = max(1, int(getattr(task, "max_steps", 1) or 1))
        for i in range(episodes):
            policy.reset_memory()
            obs = task.reset(seed=2000 + i)
            total = 0.0
            steps = 0
            zs, perrs, dss = [], [], []
            landed = False
            done = False
            last_info: dict = {}
            while not done:
                t0 = time.perf_counter()
                action, _, _, _ = policy.act(obs, deterministic=True)
                proc_ms.append((time.perf_counter() - t0) * 1000.0)
                task.saccade_active = bool(policy.saccade_active)
                obs, reward, done, info = task.step(action)
                last_info = info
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
            if "red" in last_info:
                fin = bool(last_info.get("finished", False))
                finisheds.append(float(fin))
                collideds.append(float(last_info.get("collided", False)))
                reds.append(float(last_info["red"]))
                layout = str(last_info.get("layout", ""))
                if layout:
                    layout_hits.setdefault(layout, []).append(fin)
                energies.append(float(last_info.get("energy_cost", 0.0)))
                if "rgs" in last_info:
                    rgss.append(float(last_info["rgs"]))
                if fin:
                    pefs.append(float(last_info.get("pef", 0.0)))
                    agvs.append(float(last_info.get("agv", 0.0)))
            if on_progress is not None:
                on_progress((i + 1) / episodes)
    finally:
        policy.train(was_training)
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
    if reds:
        out["success_rate"] = float(np.mean(finisheds))
        out["collision_rate"] = float(np.mean(collideds))
        out["relative_end_distance"] = float(np.mean(reds))
        out["energy_cost"] = float(np.mean(energies))
        out["proc_time_ms"] = float(np.mean(proc_ms)) if proc_ms else 0.0
        if rgss:
            out["rgs"] = float(np.mean(rgss))
        if pefs:
            out["path_excess_factor"] = float(np.mean(pefs))
            out["avg_goal_velocity"] = float(np.mean(agvs))
        if layout_hits:
            cleared = [name for name, flags in layout_hits.items() if any(flags)]
            out["layouts_cleared"] = len(cleared)
            out["layout_success"] = {name: float(np.mean(flags)) for name, flags in sorted(layout_hits.items())}
    return out


def _is_better(ev: dict, best: dict | None) -> bool:
    """AvoidBench prefers more layouts cleared, then success rate, then a shorter remaining distance.

    Other tasks keep the higher return.
    """
    if best is None:
        return True
    if "layouts_cleared" in ev and "layouts_cleared" in best:
        cleared = int(ev["layouts_cleared"])
        best_cleared = int(best["layouts_cleared"])
        if cleared != best_cleared:
            return cleared > best_cleared
    if "success_rate" in ev and "success_rate" in best:
        sr = float(ev["success_rate"])
        best_sr = float(best["success_rate"])
        if sr > best_sr + 1e-6:
            return True
        if sr < best_sr - 1e-6:
            return False
        red = float(ev.get("relative_end_distance", 1.0))
        best_red = float(best.get("relative_end_distance", 1.0))
        return red < best_red - 1e-6
    return float(ev.get("return", -1e18)) > float(best.get("return", -1e18))


def _make_policy(kind: str, weight_mode: str, circuit_mode: str, device: torch.device):
    if kind == "tiny":
        from .tiny import TinyFlightPolicy

        return TinyFlightPolicy().to(device)
    return ConnectomeFlightPolicy(weight_mode=weight_mode, circuit_mode=circuit_mode).to(device)


def _apply_curriculum(tasks, frac: float) -> None:
    for task in tasks:
        if hasattr(task, "set_curriculum"):
            task.set_curriculum(frac)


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
    weight_mode: str = "unlocked",
    circuit_mode: str = "learnable",
    init_ckpt: Path | None = None,
    prior_coef: float = 1e-3,
    ppo_epochs: int = 4,
    minibatch: int = 256,
    target_kl: float = 0.03,
    critic_lr_mult: float = 3.0,
    history_path: Path | None = None,
    run_id: str | None = None,
    n_envs: int = 1,
    eval_every: int = 1,
    policy_kind: str = "connectome",
) -> dict:
    torch_device = select_device(device)
    if init_ckpt is not None and Path(init_ckpt).exists():
        packed = torch.load(init_ckpt, map_location=torch_device, weights_only=False)
        policy = _make_policy(policy_kind, weight_mode, circuit_mode, torch_device)
        state = packed["model"] if isinstance(packed, dict) and "model" in packed else packed
        policy.load_state_dict(state)
        # Keep stage handoff exploration moderate even if the previous stage drifted.
        policy.clamp_log_std(hi=-1.0)
    else:
        policy = _make_policy(policy_kind, weight_mode, circuit_mode, torch_device)
    policy.train()
    opt = Adam(
        [
            *policy.actor_param_groups(lr),
            {"params": policy.critic_parameters(), "lr": lr * critic_lr_mult},
        ]
    )
    n_envs = max(1, int(n_envs))
    steps_per_env = max(1, int(horizon) // n_envs)
    batch_steps = steps_per_env * n_envs
    n_syn = int(policy.bio_values.numel())
    n_train = sum(int(p.numel()) for p in policy.parameters() if p.requires_grad)
    print(f"device {device_label(torch_device)}  envs {n_envs}  batch {batch_steps}")
    print(
        f"trainable {n_train}  synapses {n_syn}  weight_mode {policy.weight_mode}"
        f"  circuit_mode {policy.circuit_mode}  sensory {int(policy.sensory_idx.numel())}"
    )
    collected = 0
    n_batch = 0
    best_ev: dict | None = None
    history = []
    total_epochs = epochs if epochs is not None else max(1, (steps + batch_steps - 1) // batch_steps)
    target_steps = total_epochs * batch_steps if epochs is not None else steps
    progress = TrainProgress(total_epochs)
    vec = _VecRollout(task_cls, n_envs=n_envs, device=torch_device, act_dim=policy.act_dim)
    if getattr(task_cls, "name", "") == "avoidbench":
        eval_task = task_cls(randomize=True, physics="nominal")
    else:
        eval_task = task_cls()
    last_ev: dict = {}
    try:
        while collected < target_steps:
            epoch = n_batch + 1
            if getattr(task_cls, "name", "") == "avoidbench":
                _apply_curriculum(vec.tasks, n_batch / 400.0)
            else:
                _apply_curriculum(vec.tasks, n_batch / max(1, total_epochs))

            def on_roll(step: int, total: int, epoch: int = epoch) -> None:
                progress.render(epoch, 0.72 * step / total, f"rollout {step}/{total}")

            batch = vec.collect(policy, steps_per_env, on_step=on_roll)
            progress.render(epoch, 0.74, "update", force=True)
            stats = ppo_update(
                policy,
                opt,
                batch,
                ppo_epochs=ppo_epochs,
                minibatch=minibatch,
                target_kl=target_kl,
                prior_coef=prior_coef,
            )
            progress.log(
                "  "
                + "  ".join(
                    f"{key} {stats[key]:.4f}"
                    for key in ("policy", "value", "entropy", "kl", "explained_variance")
                )
            )
            policy.obs_norm.update(torch.as_tensor(batch["obs"], dtype=torch.float32, device=torch_device))
            collected += batch_steps
            n_batch += 1

            eval_episodes = 10 if getattr(task_cls, "name", "") == "avoidbench" else 2
            do_eval = (eval_every <= 1) or (n_batch % eval_every == 0) or (collected >= target_steps)
            if do_eval:
                def on_eval(frac: float, epoch: int = epoch) -> None:
                    progress.render(epoch, 0.74 + 0.26 * frac, f"eval {frac:.0%}")

                ev = evaluate(task_cls, policy, episodes=eval_episodes, task=eval_task, on_progress=on_eval)
                last_ev = ev
            else:
                ev = last_ev
            progress.render(n_batch, 1.0, "done", force=True)
            row = {"step": collected, "batch": n_batch, **stats, **ev}
            history.append(row)
            if history_path is not None and do_eval:
                append_history(
                    history_path,
                    {
                        "run_id": run_id or "",
                        "task": task_cls.name,
                        "weight_mode": policy.weight_mode,
                        "epoch": n_batch,
                        "kind": "epoch",
                        "eval_episodes": eval_episodes,
                        **row,
                    },
                )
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
            if ckpt is not None and do_eval and ev and _is_better(ev, best_ev):
                best_ev = dict(ev)
                save_checkpoint(ckpt, policy, task_cls, ev=ev, batch=n_batch)
    finally:
        progress.close()
        vec.close()
        if hasattr(eval_task, "close"):
            eval_task.close()
    final_episodes = 10 if getattr(task_cls, "name", "") == "avoidbench" else 5
    final = evaluate(task_cls, policy, episodes=final_episodes)
    if history_path is not None:
        append_history(
            history_path,
            {
                **(history[-1] if history else {}),
                **final,
                "run_id": run_id or "",
                "task": task_cls.name,
                "weight_mode": policy.weight_mode,
                "epoch": n_batch,
                "kind": "final",
                "eval_episodes": final_episodes,
            },
        )
    if ckpt is not None:
        latest = ckpt.parent / f"{task_cls.name}_latest.pt"
        save_checkpoint(latest, policy, task_cls, ev=final, batch=n_batch)
        print(f"saved {latest}")
    print(json.dumps(final, indent=2))
    pools = policy.motor.pool_sizes() if hasattr(policy, "motor") else {}
    return {"history": history, "eval": final, "pools": pools}

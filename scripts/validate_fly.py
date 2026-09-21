"""GUI to evaluate fly-graph checkpoints on named flight tasks.

Usage:
    py -3 scripts/validate_fly.py
    ValidateFly.exe
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CKPT_DIR = ROOT / "data" / "flight"
UNTRAINED = "(untrained)"


def _load_policy(ckpt_name: str):
    import torch
    from muse.device import select_device
    from muse.policy import ConnectomeFlightPolicy

    policy = ConnectomeFlightPolicy().to(select_device("auto"))
    if ckpt_name != UNTRAINED:
        packed = torch.load(CKPT_DIR / ckpt_name, map_location=policy.csr_values.device, weights_only=False)
        policy.load_state_dict(packed["model"] if isinstance(packed, dict) and "model" in packed else packed)
    return policy


def _checkpoints() -> list[str]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    names = [p.name for p in sorted(CKPT_DIR.glob("*.pt"))]
    return [UNTRAINED, *names]


class ValidatorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("MUSE fly validator")
        self.geometry("640x520")
        self.minsize(520, 420)
        from muse.tasks import available_tasks

        self.tasks = available_tasks()
        pad = {"padx": 8, "pady": 6}
        frm = ttk.Frame(self)
        frm.pack(fill=tk.BOTH, expand=True, **pad)

        ttk.Label(frm, text="Task").grid(row=0, column=0, sticky="w")
        self.task_var = tk.StringVar(value="cf_eight_land" if "cf_eight_land" in self.tasks else next(iter(self.tasks)))
        self.task_box = ttk.Combobox(frm, textvariable=self.task_var, values=sorted(self.tasks), state="readonly")
        self.task_box.grid(row=0, column=1, sticky="ew")

        ttk.Label(frm, text="Checkpoint").grid(row=1, column=0, sticky="w")
        self.ckpt_var = tk.StringVar()
        self.ckpt_box = ttk.Combobox(frm, textvariable=self.ckpt_var, values=_checkpoints(), state="readonly")
        self.ckpt_box.grid(row=1, column=1, sticky="ew")
        ttk.Button(frm, text="Refresh", command=self.refresh).grid(row=1, column=2, sticky="ew")

        ttk.Label(frm, text="Episodes").grid(row=2, column=0, sticky="w")
        self.ep_var = tk.IntVar(value=4)
        ttk.Spinbox(frm, from_=1, to=20, textvariable=self.ep_var, width=8).grid(row=2, column=1, sticky="w")

        btns = ttk.Frame(frm)
        btns.grid(row=3, column=0, columnspan=3, sticky="ew", pady=8)
        ttk.Button(btns, text="Evaluate", command=self.evaluate).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btns, text="Watch 3D", command=self.watch).pack(side=tk.LEFT)

        self.log = tk.Text(frm, height=18, wrap="word")
        self.log.grid(row=4, column=0, columnspan=3, sticky="nsew")
        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(4, weight=1)
        self.refresh()
        self._busy = False

    def refresh(self) -> None:
        values = _checkpoints()
        self.ckpt_box["values"] = values
        if self.ckpt_var.get() not in values:
            preferred = f"{self.task_var.get()}_policy.pt"
            self.ckpt_var.set(preferred if preferred in values else values[0])

    def _say(self, text: str) -> None:
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)
        self.update_idletasks()

    def evaluate(self) -> None:
        if self._busy:
            return
        task_name = self.task_var.get()
        ckpt_name = self.ckpt_var.get()
        episodes = int(self.ep_var.get())
        self._busy = True
        self._say(f"Evaluating {task_name} with {ckpt_name} ({episodes} episodes)...")

        def work() -> None:
            try:
                from muse.rl import evaluate

                policy = _load_policy(ckpt_name)
                ev = evaluate(self.tasks[task_name], policy, episodes=episodes)
                self.after(0, lambda: self._finish(json.dumps(ev, indent=2)))
            except Exception as exc:
                msg = str(exc)
                self.after(0, lambda m=msg: self._fail(m))

        threading.Thread(target=work, daemon=True).start()

    def watch(self) -> None:
        task_name = self.task_var.get()
        ckpt_name = self.ckpt_var.get()
        cmd = [sys.executable, str(ROOT / "scripts" / "demo_task.py"), "--task", task_name, "--gui", "--once"]
        if ckpt_name != UNTRAINED:
            cmd.extend(["--ckpt", str(CKPT_DIR / ckpt_name)])
        self._say("Opening PyBullet window...")
        subprocess.Popen(cmd, cwd=str(ROOT))

    def _finish(self, text: str) -> None:
        self._busy = False
        self._say(text)

    def _fail(self, text: str) -> None:
        self._busy = False
        self._say(text)
        messagebox.showerror("Evaluate failed", text)


def main() -> None:
    ValidatorApp().mainloop()


if __name__ == "__main__":
    main()

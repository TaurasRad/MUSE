"""Deprecated entry point. Use scripts/train_task.py --task hover."""

from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("train_task.py")), run_name="__main__")

#!/usr/bin/env python3
"""Piper dual-D455 recorder preset that stores RGB but no depth."""

from __future__ import annotations

import sys

from piper_master_slave_collect import main


if __name__ == "__main__":
    if "--no-depth" not in sys.argv:
        sys.argv.append("--no-depth")
    if "--task-name" not in sys.argv:
        sys.argv.extend(("--task-name", "piper_teleop_d455_wo_depth"))
    raise SystemExit(main())

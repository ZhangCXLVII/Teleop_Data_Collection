#!/usr/bin/env python3
"""One Piper teach arm (master) drives one Piper follower arm (slave).

The master is put in the AGX gravity-compensation/teach mode.  The slave is
kept in motion mode and receives the master joint angles and gripper opening.
It intentionally does not include cameras, data collection, multiprocessing,
or the repository's ``TestArmController``: those are unrelated to real-time
arm teleoperation.

Run from the repository root:
    python example/teleop/piper_master_slave_teleop.py

The CAN interface names can be changed with ``--master-can`` and
``--slave-can``.  Stop with Ctrl-C or the hardware emergency stop.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time

def require_runtime() -> None:
    """Fail before touching CAN when the real Piper runtime is unavailable."""
    missing = [
        package
        for package in ("numpy", "pinocchio", "pyAgxArm")
        if importlib.util.find_spec(package) is None
    ]
    if missing:
        raise RuntimeError(
            "Missing Piper AGX runtime package(s): "
            + ", ".join(missing)
            + ". Activate the same Python environment used by the official "
            "Piper examples, then run this script again."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Piper master-slave joint teleoperation")
    parser.add_argument("--master-can", default="can_master", help="teach-arm SocketCAN name")
    parser.add_argument("--slave-can", default="can_slave", help="follower-arm SocketCAN name")
    parser.add_argument("--rate", type=float, default=50.0, help="command rate in Hz (default: 50)")
    parser.add_argument("--arm-type", choices=("piper", "piper_x"), default="piper")
    args = parser.parse_args()
    if args.rate <= 0:
        parser.error("--rate must be positive")
    if args.master_can == args.slave_can:
        parser.error("master and slave CAN names must be different")
    return args


def main() -> int:
    args = parse_args()
    require_runtime()
    import numpy as np

    # Import only after dependency validation so a configuration error cannot
    # partially initialise either arm.
    from robot.controller.PiperAgx_controller import PiperAgxController

    master = PiperAgxController("piper_master")
    slave = PiperAgxController("piper_slave")
    period = 1.0 / args.rate
    last_gripper = None

    print(f"Connecting master={args.master_can}, slave={args.slave_can} ...")
    # teleop=True enables the controller's gravity-compensation thread: the
    # teaching arm can be moved by hand.  The slave must remain False, or it
    # will also enter teach mode and ignore position tracking commands.
    master.set_up(args.master_can, arm_type=args.arm_type, teleop=True)
    slave.set_up(args.slave_can, arm_type=args.arm_type, teleop=False)

    try:
        # A first read seeds the master controller's feedback cache, which its
        # gravity-compensation thread relies on.  Do not command the slave yet.
        master_state = master.get_state()
        slave_state = slave.get_state()
        print("Connected.")
        print("Master joints:", np.round(master_state["joint"], 3))
        print("Slave joints: ", np.round(slave_state["joint"], 3))
        input("Check the workspace is clear. Press Enter to begin tracking (Ctrl-C to abort): ")

        print("Tracking started. Move only the master arm; Ctrl-C stops commands.")
        while True:
            started = time.monotonic()
            master_state = master.get_state()
            joint = np.asarray(master_state["joint"], dtype=float)
            if joint.shape != (6,) or not np.all(np.isfinite(joint)):
                raise RuntimeError(f"Invalid master joint feedback: {joint!r}")

            # Joint space avoids frame/calibration assumptions and is the
            # appropriate first validation for two identical Piper arms.
            slave.set_joint(joint)

            gripper = float(np.asarray(master_state["gripper"]).squeeze())
            if np.isfinite(gripper) and (last_gripper is None or abs(gripper - last_gripper) >= 0.02):
                slave.set_gripper(gripper)
                last_gripper = gripper

            remaining = period - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nStopped by user. No further tracking commands will be sent.")
    finally:
        # This turns off only the master gravity-compensation loop.  It does
        # not issue a new slave motion command, so the slave holds its last
        # target. Use the physical E-stop whenever a stop must remove power.
        master.change_mode(False)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

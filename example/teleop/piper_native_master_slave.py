#!/usr/bin/env python3
"""Bridge a Piper teaching arm to a follower across two SocketCAN buses.

Piper's native leader arm does not publish normal joint feedback. Instead it
publishes follower control frames directly. The official hardware setup puts
both arms on one CAN bus; this program provides the equivalent one-way bridge
when the arms are exposed as two Linux interfaces.

    can_master (leader/teaching arm) -> can_slave (motion output arm)
"""

from __future__ import annotations

import argparse
import sys
import time

import can
from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config


# Native Piper leader control frames documented by AgileX. Do not forward
# arbitrary frames in reverse: feedback IDs overlap and a bidirectional bridge
# can produce a CAN storm.
PIPER_LEADER_CONTROL_IDS = {0x151, 0x155, 0x156, 0x157, 0x159}


def connect_arm(channel: str, firmware: str):
    config = create_agx_arm_config(
        robot=ArmModel.PIPER,
        firmeware_version=firmware,
        interface="socketcan",
        channel=channel,
    )
    arm = AgxArmFactory.create_arm(config)
    arm.connect()
    return arm


def clone_message(message: can.Message) -> can.Message:
    """Copy a received frame for transmission on the other CAN interface."""
    return can.Message(
        arbitration_id=message.arbitration_id,
        data=bytes(message.data),
        is_extended_id=message.is_extended_id,
        is_remote_frame=message.is_remote_frame,
        is_error_frame=False,
        is_fd=message.is_fd,
        bitrate_switch=message.bitrate_switch,
        error_state_indicator=message.error_state_indicator,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Piper native CAN master-slave bridge")
    parser.add_argument("--master-can", default="can_master")
    parser.add_argument("--slave-can", default="can_slave")
    parser.add_argument(
        "--firmware",
        default=PiperFW.V189,
        choices=(PiperFW.DEFAULT, PiperFW.V183, PiperFW.V188, PiperFW.V189),
    )
    args = parser.parse_args()
    if args.master_can == args.slave_can:
        parser.error("master and slave CAN interfaces must be different")

    print(f"Connecting leader={args.master_can}, follower={args.slave_can}")
    master = connect_arm(args.master_can, args.firmware)
    slave = connect_arm(args.slave_can, args.firmware)

    # Configure the native Piper master/slave protocol. Missing normal
    # feedback/enable status on the leader is expected in this mode.
    slave.set_follower_mode()
    slave.enable()
    time.sleep(0.2)
    master.set_leader_mode()
    master.restore_leader_drag_mode()
    time.sleep(0.5)

    print("Leader zero-force mode configured; follower mode configured.")
    input(
        "Align both arms, clear the follower workspace, then press Enter "
        "to start the one-way CAN bridge: "
    )

    filters = [
        {"can_id": frame_id, "can_mask": 0x7FF, "extended": False}
        for frame_id in sorted(PIPER_LEADER_CONTROL_IDS)
    ]
    forwarded = 0
    last_report = time.monotonic()

    # pyAgxArm may stay connected: SocketCAN distributes received frames to
    # every open socket on the interface.
    with can.Bus(interface="socketcan", channel=args.master_can, can_filters=filters) as master_bus, can.Bus(
        interface="socketcan", channel=args.slave_can
    ) as slave_bus:
        print("Bridge active. Move can_master; Ctrl-C stops forwarding.")
        try:
            while True:
                message = master_bus.recv(timeout=0.1)
                if message is not None:
                    slave_bus.send(clone_message(message), timeout=0.1)
                    forwarded += 1

                now = time.monotonic()
                if now - last_report >= 1.0:
                    print(f"forwarded {forwarded} leader control frames")
                    if forwarded == 0:
                        print("WARNING: can_master is not emitting native leader control frames")
                    last_report = now
        except KeyboardInterrupt:
            print(f"\nBridge stopped after forwarding {forwarded} frames.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

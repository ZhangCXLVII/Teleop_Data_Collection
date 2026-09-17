#!/usr/bin/env python3
"""Piper native master/slave teleoperation with D455 HDF5 recording.

Saved semantics:
  action              = master command [j1..j6 radians, gripper width metres]
  observations/qpos   = slave state  [j1..j6 radians, gripper width metres]
  observations/eef    = slave flange pose [x,y,z metres, rx,ry,rz radians]
  observations/images = D455 RGB and aligned uint16 depth

The master emits native Piper control frames rather than ordinary joint
feedback. Those frames are decoded for ``action`` while being forwarded from
``can_master`` to ``can_slave``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import struct
import sys
import threading
import time
from pathlib import Path

import can
import h5py
import numpy as np
import pyrealsense2 as rs
from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config


PIPER_LEADER_CONTROL_IDS = {0x151, 0x155, 0x156, 0x157, 0x159}
JOINT_FRAME_SLICES = {0x155: slice(0, 2), 0x156: slice(2, 4), 0x157: slice(4, 6)}
MILLI_DEG_TO_RAD = np.pi / 180_000.0
DEFAULT_WRIST_CAMERA_SERIAL = "260722303168"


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


def copy_can_message(message: can.Message) -> can.Message:
    return can.Message(
        arbitration_id=message.arbitration_id,
        data=bytes(message.data),
        is_extended_id=message.is_extended_id,
        is_remote_frame=message.is_remote_frame,
        is_fd=message.is_fd,
        bitrate_switch=message.bitrate_switch,
        error_state_indicator=message.error_state_indicator,
    )


class MasterAction:
    """Thread-safe decoder for Piper leader joint/gripper control frames."""

    def __init__(self):
        self._lock = threading.Lock()
        self._joints = np.zeros(6, dtype=np.float64)
        self._joint_mask = 0
        self._gripper = 0.0
        self._has_gripper = False
        self._timestamp_ns = 0

    def update(self, message: can.Message) -> None:
        if message.arbitration_id in JOINT_FRAME_SLICES and len(message.data) >= 8:
            pair = np.asarray(struct.unpack(">ii", bytes(message.data[:8])), dtype=np.float64)
            frame_index = (message.arbitration_id - 0x155) * 2
            with self._lock:
                self._joints[JOINT_FRAME_SLICES[message.arbitration_id]] = pair * MILLI_DEG_TO_RAD
                self._joint_mask |= 0b11 << frame_index
                self._timestamp_ns = time.time_ns()
        elif message.arbitration_id == 0x159 and len(message.data) >= 4:
            # Piper gripper control value is signed int32 in micrometres.
            gripper_raw = struct.unpack(">i", bytes(message.data[:4]))[0]
            with self._lock:
                self._gripper = gripper_raw * 1e-6
                self._has_gripper = True
                self._timestamp_ns = time.time_ns()

    def snapshot(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            if self._joint_mask != 0b11_1111:
                return None, self._timestamp_ns
            gripper = self._gripper if self._has_gripper else 0.0
            return np.concatenate((self._joints.copy(), [gripper])), self._timestamp_ns


class CanBridge(threading.Thread):
    def __init__(self, master_can: str, slave_can: str, action: MasterAction):
        super().__init__(name="piper-can-bridge", daemon=True)
        self.master_can = master_can
        self.slave_can = slave_can
        self.action = action
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.error: Exception | None = None
        self.forwarded = 0

    def run(self) -> None:
        filters = [
            {"can_id": frame_id, "can_mask": 0x7FF, "extended": False}
            for frame_id in sorted(PIPER_LEADER_CONTROL_IDS)
        ]
        try:
            with can.Bus(
                interface="socketcan", channel=self.master_can, can_filters=filters
            ) as master_bus, can.Bus(interface="socketcan", channel=self.slave_can) as slave_bus:
                self.ready_event.set()
                while not self.stop_event.is_set():
                    message = master_bus.recv(timeout=0.1)
                    if message is None:
                        continue
                    self.action.update(message)
                    slave_bus.send(copy_can_message(message), timeout=0.1)
                    self.forwarded += 1
        except Exception as exc:
            self.error = exc
            self.ready_event.set()

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=2.0)


class D455Camera:
    def __init__(
        self, serial: str | None, width: int, height: int, fps: int,
        save_depth: bool = True,
    ):
        context = rs.context()
        devices = list(context.query_devices())
        if not devices:
            raise RuntimeError("no Intel RealSense camera found")

        available = [dev.get_info(rs.camera_info.serial_number) for dev in devices]
        if serial is None:
            raise RuntimeError(f"camera serial must be selected from available={available}")
        if serial not in available:
            raise RuntimeError(f"RealSense serial {serial!r} not found; available={available}")

        self.serial = serial
        self.save_depth = save_depth
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        if save_depth:
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color) if save_depth else None
        self.depth_scale = (
            profile.get_device().first_depth_sensor().get_depth_scale()
            if save_depth else None
        )

        # Warm up auto-exposure and validate both streams before arming motion.
        for _ in range(15):
            self.get()

    def get(self) -> tuple[np.ndarray, np.ndarray | None, int]:
        frames = self.pipeline.wait_for_frames(2000)
        if self.align is not None:
            frames = self.align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame() if self.save_depth else None
        if not color_frame or (self.save_depth and not depth_frame):
            raise RuntimeError("D455 returned an incomplete frameset")
        color = np.asanyarray(color_frame.get_data()).copy()
        depth = np.asanyarray(depth_frame.get_data()).copy() if depth_frame else None
        return color, depth, time.time_ns()

    def stop(self) -> None:
        self.pipeline.stop()


def list_realsense_serials() -> list[str]:
    context = rs.context()
    return [
        device.get_info(rs.camera_info.serial_number)
        for device in context.query_devices()
    ]


def select_camera_serials(
    wrist_serial: str | None, third_serial: str | None
) -> tuple[str, str, list[str]]:
    available = list_realsense_serials()
    if len(available) < 2:
        raise RuntimeError(
            f"two RealSense cameras are required, but found {len(available)}: {available}"
        )

    if wrist_serial is None:
        wrist_serial = (
            DEFAULT_WRIST_CAMERA_SERIAL
            if DEFAULT_WRIST_CAMERA_SERIAL in available
            else available[0]
        )
    if wrist_serial not in available:
        raise RuntimeError(
            f"wrist camera serial {wrist_serial!r} not found; available={available}"
        )

    remaining = [serial for serial in available if serial != wrist_serial]
    if third_serial is None:
        third_serial = remaining[0]
    if third_serial not in available:
        raise RuntimeError(
            f"third-view camera serial {third_serial!r} not found; available={available}"
        )
    if third_serial == wrist_serial:
        raise RuntimeError("wrist and third-view camera serials must be different")
    return wrist_serial, third_serial, available


def next_episode_path(save_root: Path, task_name: str) -> Path:
    task_dir = save_root.expanduser().resolve() / task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    episode = 0
    while (task_dir / f"{episode}.hdf5").exists():
        episode += 1
    return task_dir / f"{episode}.hdf5"


class HDF5Recorder:
    def __init__(
        self,
        path: Path,
        camera_shapes: dict[
            str, tuple[tuple[int, int, int], tuple[int, int] | None]
        ],
        metadata: dict,
    ):
        self.path = path
        self.file = h5py.File(path, "w")
        self.file.attrs["format"] = "piper_master_action_slave_state_v1"
        self.file.attrs["sim"] = False
        self.file.attrs["metadata_json"] = json.dumps(metadata, ensure_ascii=False)

        self.action = self.file.create_dataset(
            "action", shape=(0, 7), maxshape=(None, 7), chunks=(256, 7), dtype="f4"
        )
        self.action_timestamp = self.file.create_dataset(
            "action_timestamp_ns", shape=(0,), maxshape=(None,), chunks=(256,), dtype="i8"
        )
        observations = self.file.create_group("observations")
        self.qpos = observations.create_dataset(
            "qpos", shape=(0, 7), maxshape=(None, 7), chunks=(256, 7), dtype="f4"
        )
        self.eef = observations.create_dataset(
            "eef", shape=(0, 6), maxshape=(None, 6), chunks=(256, 6), dtype="f4"
        )
        self.state_timestamp = observations.create_dataset(
            "timestamp_ns", shape=(0,), maxshape=(None,), chunks=(256,), dtype="i8"
        )
        images = observations.create_group("images")
        self.camera_datasets = {}
        for camera_name, (image_shape, depth_shape) in camera_shapes.items():
            camera_datasets = {
                "color": images.create_dataset(
                    f"{camera_name}_color",
                    shape=(0, *image_shape), maxshape=(None, *image_shape),
                    chunks=(1, *image_shape), compression="lzf", dtype="u1",
                ),
                "timestamp": images.create_dataset(
                    f"{camera_name}_timestamp_ns",
                    shape=(0,), maxshape=(None,), chunks=(256,), dtype="i8",
                ),
            }
            if depth_shape is not None:
                camera_datasets["depth"] = images.create_dataset(
                    f"{camera_name}_depth",
                    shape=(0, *depth_shape), maxshape=(None, *depth_shape),
                    chunks=(1, *depth_shape), compression="lzf", dtype="u2",
                )
            self.camera_datasets[camera_name] = camera_datasets
        self.count = 0

    def append(
        self,
        action: np.ndarray,
        action_timestamp_ns: int,
        qpos: np.ndarray,
        eef: np.ndarray,
        state_timestamp_ns: int,
        camera_frames: dict[str, tuple[np.ndarray, np.ndarray | None, int]],
    ) -> None:
        index = self.count
        datasets = [
            self.action, self.action_timestamp, self.qpos, self.eef,
            self.state_timestamp,
        ]
        for camera_datasets in self.camera_datasets.values():
            datasets.extend(camera_datasets.values())
        for dataset in datasets:
            dataset.resize(index + 1, axis=0)
        self.action[index] = action
        self.action_timestamp[index] = action_timestamp_ns
        self.qpos[index] = qpos
        self.eef[index] = eef
        self.state_timestamp[index] = state_timestamp_ns
        for camera_name, (color, depth, timestamp_ns) in camera_frames.items():
            camera_datasets = self.camera_datasets[camera_name]
            camera_datasets["color"][index] = color
            if depth is not None and "depth" in camera_datasets:
                camera_datasets["depth"][index] = depth
            camera_datasets["timestamp"][index] = timestamp_ns
        self.count += 1
        if self.count % 30 == 0:
            self.file.flush()

    def close(self) -> None:
        self.file.attrs["num_frames"] = self.count
        self.file.flush()
        self.file.close()


def wait_message(getter, label: str, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        message = getter()
        if message is not None:
            return message
        time.sleep(0.01)
    raise RuntimeError(f"no {label} feedback from slave within {timeout:.0f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="Piper teleoperation and D455 recording")
    parser.add_argument("--master-can", default="can_master")
    parser.add_argument("--slave-can", default="can_slave")
    parser.add_argument("--firmware", default=PiperFW.V189)
    parser.add_argument(
        "--camera-serial", "--wrist-camera-serial",
        dest="wrist_camera_serial", default=None,
        help="wrist D455 serial (legacy --camera-serial is also accepted)",
    )
    parser.add_argument(
        "--third-camera-serial", default=None,
        help="third-view D455 serial; defaults to the other detected camera",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--no-depth", action="store_true",
        help="disable D455 depth streams and omit depth datasets",
    )
    parser.add_argument("--save-path", default="./save/pick_and_place_rope")
    parser.add_argument("--task-name", default="piper_teleop_d455")
    args = parser.parse_args()

    cameras = {}
    bridge = None
    recorder = None
    output_path = None
    try:
        print(f"Connecting leader={args.master_can}, follower={args.slave_can}")
        master = connect_arm(args.master_can, args.firmware)
        slave = connect_arm(args.slave_can, args.firmware)
        slave_gripper = slave.init_effector(slave.OPTIONS.EFFECTOR.AGX_GRIPPER)

        slave.set_follower_mode()
        slave.enable()
        time.sleep(0.2)
        master.set_leader_mode()
        master.restore_leader_drag_mode()

        wrist_serial, third_serial, available_serials = select_camera_serials(
            args.wrist_camera_serial, args.third_camera_serial
        )
        print(f"Detected RealSense cameras: {available_serials}")
        cameras["cam_wrist"] = D455Camera(
            wrist_serial, args.width, args.height, args.fps,
            save_depth=not args.no_depth,
        )
        cameras["cam_third"] = D455Camera(
            third_serial, args.width, args.height, args.fps,
            save_depth=not args.no_depth,
        )
        for camera_name, camera in cameras.items():
            print(
                f"{camera_name} ready: serial={camera.serial}, "
                f"depth_scale={camera.depth_scale}"
            )
        input("Clear the follower workspace; press Enter to start teleoperation and recording: ")
        collection_started_at = datetime.now()
        timestamped_task_name = (
            f"{args.task_name}_{collection_started_at.strftime('%Y%m%d-%H-%M-%S')}"
        )

        action_state = MasterAction()
        bridge = CanBridge(args.master_can, args.slave_can, action_state)
        bridge.start()
        if not bridge.ready_event.wait(timeout=2.0) or bridge.error is not None:
            raise RuntimeError(f"CAN bridge failed to start: {bridge.error}")

        # A stationary Piper leader does not necessarily repeat all three
        # joint-control frames. Keep the bridge active and wait for the first
        # complete action instead of incorrectly failing after three seconds.
        print("Waiting for the first complete master action; move the master arm to begin...")
        while action_state.snapshot()[0] is None:
            if bridge.error is not None:
                raise RuntimeError(f"CAN bridge stopped: {bridge.error}")
            time.sleep(0.01)

        first_camera_frames = {
            camera_name: camera.get()
            for camera_name, camera in cameras.items()
        }
        camera_shapes = {
            camera_name: (color.shape, None if depth is None else depth.shape)
            for camera_name, (color, depth, _) in first_camera_frames.items()
        }
        output_path = next_episode_path(Path(args.save_path), timestamped_task_name)
        recorder = HDF5Recorder(
            output_path, camera_shapes,
            {
                "master_can": args.master_can, "slave_can": args.slave_can,
                "firmware": args.firmware,
                "camera_serials": {
                    camera_name: camera.serial
                    for camera_name, camera in cameras.items()
                },
                "camera_depth_scales": {
                    camera_name: camera.depth_scale
                    for camera_name, camera in cameras.items()
                },
                "save_depth": not args.no_depth,
                "fps": args.fps,
                "collection_started_at": collection_started_at.isoformat(),
                "state": "slave feedback", "action": "master native control frame",
            },
        )

        print(f"Recording to {output_path}; Ctrl-C finishes and closes the episode.")
        while True:
            camera_frames = {
                camera_name: camera.get()
                for camera_name, camera in cameras.items()
            }
            action, action_timestamp_ns = action_state.snapshot()
            if action is None:
                continue

            joint_msg = wait_message(slave.get_joint_angles, "joint")
            eef_msg = wait_message(slave.get_flange_pose, "flange pose")
            gripper_msg = slave_gripper.get_gripper_status()
            joint = np.asarray(joint_msg.msg, dtype=np.float32)
            eef = np.asarray(eef_msg.msg, dtype=np.float32)
            gripper = 0.0 if gripper_msg is None else float(gripper_msg.msg.value)
            qpos = np.concatenate((joint, [gripper])).astype(np.float32)

            recorder.append(
                action.astype(np.float32), action_timestamp_ns, qpos, eef,
                time.time_ns(), camera_frames,
            )
            if bridge.error is not None:
                raise RuntimeError(f"CAN bridge stopped: {bridge.error}")
    except KeyboardInterrupt:
        print("\nStopping and saving...")
    finally:
        if bridge is not None:
            bridge.stop()
        if recorder is not None:
            recorder.close()
            print(f"Saved {recorder.count} frames to {output_path}")
        for camera in cameras.values():
            camera.stop()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

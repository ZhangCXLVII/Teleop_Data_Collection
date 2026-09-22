#!/usr/bin/env python3
"""Collect a compact LeRobot v3 Piper master/slave dataset.

This program keeps native Piper CAN-frame forwarding active continuously, but
records only during the episode windows.  It automatically alternates between
record and reset windows and announces both transitions.  RGB is encoded while
recording; depth is intentionally not enabled.

Dataset semantics (all SI units):
  observation.state             follower joints[6] + gripper width
  observation.eef_pose          follower official-MDH FK xyz + roll/pitch/yaw
  observation.eef_pose_sdk      raw follower controller flange feedback (diagnostic)
  observation.leader_state      leader joints[6] + gripper width
  observation.leader_eef_pose   leader official-MDH FK xyz + roll/pitch/yaw
  action                        follower-to-leader EEF delta
                                [dx,dy,dz, rotation-vector xyz, gripper width]
  action.joint_absolute         unmodified leader joint/gripper command

LeRobot v3 appends all episode fragments into size-bounded shared Parquet and
MP4 files.  The default file limit is deliberately high, so 100 episodes are
stored in one Parquet file and one MP4 per camera (not one video per episode).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import can
import numpy as np
import pyrealsense2 as rs
from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config
from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh


PIPER_LEADER_CONTROL_IDS = {0x151, 0x155, 0x156, 0x157, 0x159}
JOINT_FRAME_SLICES = {0x155: slice(0, 2), 0x156: slice(2, 4), 0x157: slice(4, 6)}
MILLI_DEG_TO_RAD = np.pi / 180_000.0
DEFAULT_WRIST_CAMERA_SERIAL = "260722303168"
KEY_LEFT = "left"
KEY_RIGHT = "right"
EEF_SANITY_JOINT_DIFF_RAD = 0.05
EEF_SANITY_TRANSLATION_M = 0.08
EEF_SANITY_ROTATION_RAD = 0.50


@dataclass
class CollectionProgress:
    """Track saved episodes separately from discarded recording attempts."""

    target_episodes: int
    completed_episodes: int = 0
    discarded_attempts: int = 0
    early_finished_episodes: int = 0
    skipped_resets: int = 0

    @property
    def human_episode_number(self) -> int:
        return self.completed_episodes + 1

    @property
    def done(self) -> bool:
        return self.completed_episodes >= self.target_episodes

    def mark_discarded(self) -> None:
        self.discarded_attempts += 1

    def mark_saved(self, *, early: bool) -> None:
        self.completed_episodes += 1
        if early:
            self.early_finished_episodes += 1


class EpisodeKeyboard:
    """Non-blocking arrow-key input with terminal restoration and repeat suppression."""

    _SEQUENCES = {"\x1b[D": KEY_LEFT, "\x1b[C": KEY_RIGHT}

    def __init__(self, release_quiet_seconds: float = 0.25) -> None:
        self.enabled = sys.stdin.isatty()
        self.release_quiet_seconds = float(release_quiet_seconds)
        self._fd: int | None = None
        self._settings = None
        self._buffer = ""
        self._suppress_until_release = False
        self._last_input_time = 0.0

    def start(self) -> None:
        if not self.enabled:
            print(
                "WARNING: stdin is not a TTY; arrow-key episode controls are disabled",
                file=sys.stderr,
            )
            return
        self._fd = sys.stdin.fileno()
        self._settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self.drain()
        print(
            "Keyboard controls: LEFT=discard current episode, "
            "RIGHT=finish recording/skip reset",
            flush=True,
        )

    def drain(self) -> None:
        if not self.enabled or self._fd is None:
            return
        while select.select([self._fd], [], [], 0.0)[0]:
            os.read(self._fd, 64)
        self._buffer = ""

    @classmethod
    def extract_event(cls, buffer: str) -> tuple[str | None, str]:
        """Extract the first complete left/right escape sequence from a buffer."""
        matches = [
            (buffer.find(sequence), event, sequence)
            for sequence, event in cls._SEQUENCES.items()
            if sequence in buffer
        ]
        if matches:
            position, event, sequence = min(matches, key=lambda item: item[0])
            return event, buffer[position + len(sequence) :]
        # Keep only a possible incomplete escape-sequence suffix.
        keep = ""
        for length in (2, 1):
            suffix = buffer[-length:]
            if any(sequence.startswith(suffix) for sequence in cls._SEQUENCES):
                keep = suffix
                break
        return None, keep

    def poll(self) -> str | None:
        if not self.enabled or self._fd is None:
            return None
        now = time.monotonic()
        received = False
        while select.select([self._fd], [], [], 0.0)[0]:
            chunk = os.read(self._fd, 64).decode(errors="ignore")
            if not chunk:
                break
            received = True
            self._last_input_time = now
            if not self._suppress_until_release:
                self._buffer += chunk

        if self._suppress_until_release:
            if not received and now - self._last_input_time >= self.release_quiet_seconds:
                self._suppress_until_release = False
                self._buffer = ""
            return None

        event, self._buffer = self.extract_event(self._buffer)
        if event is not None:
            self._suppress_until_release = True
            self._last_input_time = now
            self._buffer = ""
        return event

    def close(self) -> None:
        if self._settings is not None and self._fd is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._settings)
            except (termios.error, OSError) as exc:
                # Never let a disappearing terminal prevent dataset.finalize().
                print(f"WARNING: could not restore terminal settings: {exc}", file=sys.stderr)
        self._settings = None
        self._fd = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def connect_arm(channel: str, firmware: str):
    """Connect using the same AGX/Piper API used by deployment scripts."""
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
    """Thread-safe decoder for native Piper leader control frames."""

    def __init__(self) -> None:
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
                self._joints[JOINT_FRAME_SLICES[message.arbitration_id]] = (
                    pair * MILLI_DEG_TO_RAD
                )
                self._joint_mask |= 0b11 << frame_index
                self._timestamp_ns = time.time_ns()
        elif message.arbitration_id == 0x159 and len(message.data) >= 4:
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
    """Forward native leader frames to the follower and decode their action."""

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
            ) as master_bus, can.Bus(
                interface="socketcan", channel=self.slave_can
            ) as slave_bus:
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
    """RGB-only D455 reader; signature stays compatible with deploy code."""

    def __init__(
        self,
        serial: str | None,
        width: int,
        height: int,
        fps: int,
        save_depth: bool = False,
    ) -> None:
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
            # Kept only for API compatibility with deployment.  Collection
            # below always passes False and therefore never stores depth.
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color) if save_depth else None
        self.depth_scale = (
            profile.get_device().first_depth_sensor().get_depth_scale()
            if save_depth
            else None
        )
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


class PiperCanonicalKinematics:
    """One canonical Piper FK for both leader and follower joint states.

    The MDH table and implementation come from the already-installed pyAgxArm
    package used to communicate with both arms.  In particular, controller
    flange feedback is deliberately not mixed with this model output.
    """

    def __init__(self) -> None:
        self.mdh = get_mdh("piper")

    def pose(self, joints: np.ndarray) -> np.ndarray:
        q = np.asarray(joints, dtype=np.float64)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise RuntimeError(f"invalid Piper joints for canonical FK: {q!r}")
        pose = np.asarray(fk_from_mdh(self.mdh, q.tolist()), dtype=np.float32)
        if pose.shape != (6,) or not np.all(np.isfinite(pose)):
            raise RuntimeError(f"canonical Piper FK returned an invalid pose: {pose!r}")
        return pose


def relative_eef_action(
    follower_pose: np.ndarray, leader_pose: np.ndarray, gripper: float
) -> np.ndarray:
    """Return world-frame xyz delta and robust relative orientation rotvec."""
    from scipy.spatial.transform import Rotation

    follower_pose = np.asarray(follower_pose, dtype=np.float64)
    leader_pose = np.asarray(leader_pose, dtype=np.float64)
    if follower_pose.shape != (6,) or leader_pose.shape != (6,):
        raise ValueError("EEF poses must both have shape (6,)")
    position_delta = leader_pose[:3] - follower_pose[:3]
    follower_rotation = Rotation.from_euler("xyz", follower_pose[3:])
    leader_rotation = Rotation.from_euler("xyz", leader_pose[3:])
    rotation_delta = (leader_rotation * follower_rotation.inv()).as_rotvec()
    return np.concatenate((position_delta, rotation_delta, [gripper])).astype(np.float32)


def validate_canonical_eef_pair(
    follower_joints: np.ndarray,
    leader_joints: np.ndarray,
    action: np.ndarray,
) -> None:
    """Catch frame/model mismatches without clipping valid teleoperation data."""
    joint_diff = float(
        np.max(
            np.abs(
                np.asarray(leader_joints, dtype=np.float64)
                - np.asarray(follower_joints, dtype=np.float64)
            )
        )
    )
    translation = float(np.linalg.norm(np.asarray(action[:3], dtype=np.float64)))
    rotation = float(np.linalg.norm(np.asarray(action[3:6], dtype=np.float64)))
    if not np.all(np.isfinite(action)):
        raise RuntimeError("canonical EEF action contains NaN or infinity")
    if joint_diff <= EEF_SANITY_JOINT_DIFF_RAD and (
        translation > EEF_SANITY_TRANSLATION_M
        or rotation > EEF_SANITY_ROTATION_RAD
    ):
        raise RuntimeError(
            "canonical EEF consistency check failed: "
            f"max joint delta={joint_diff:.4f} rad, "
            f"translation delta={translation:.4f} m, "
            f"rotation delta={rotation:.4f} rad. "
            "Recording stopped before saving inconsistent action data."
        )


def wait_message(getter, label: str, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        message = getter()
        if message is not None:
            return message
        time.sleep(0.005)
    raise RuntimeError(f"no {label} feedback from follower within {timeout:.0f}s")


def dataset_features(width: int, height: int) -> dict:
    vector = lambda size: {"dtype": "float32", "shape": (size,), "names": None}
    scalar_i64 = {"dtype": "int64", "shape": (1,), "names": None}
    video = {
        "dtype": "video",
        "shape": (height, width, 3),
        "names": ["height", "width", "channel"],
    }
    return {
        "observation.state": vector(7),
        "observation.eef_pose": vector(6),
        "observation.eef_pose_sdk": vector(6),
        "observation.leader_state": vector(7),
        "observation.leader_eef_pose": vector(6),
        "action": vector(7),
        "action.joint_absolute": vector(7),
        "timestamp.action_ns": scalar_i64,
        "timestamp.state_ns": scalar_i64,
        "timestamp.cam_wrist_ns": scalar_i64,
        "timestamp.cam_third_ns": scalar_i64,
        "observation.images.wrist": video,
        "observation.images.third": video,
    }


def speak(message: str, enabled: bool) -> None:
    print(message, flush=True)
    if not enabled:
        return
    command = shutil.which("spd-say")
    if command is None:
        print("WARNING: spd-say not found; continuing without voice", file=sys.stderr)
        return
    try:
        result = subprocess.run(
            [command, "--wait", "--rate", "-10", message],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            suffix = f": {detail}" if detail else ""
            print(
                f"WARNING: spd-say exited with code {result.returncode}{suffix}",
                file=sys.stderr,
            )
    except subprocess.TimeoutExpired:
        print("WARNING: voice announcement timed out", file=sys.stderr)


def sleep_until(deadline: float, bridge: CanBridge) -> None:
    while True:
        if bridge.error is not None:
            raise RuntimeError(f"CAN bridge stopped: {bridge.error}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.1, remaining))


def wait_for_reset(
    deadline: float, bridge: CanBridge, keyboard: EpisodeKeyboard
) -> bool:
    """Wait for reset time; return True when RIGHT skips the remaining wait."""
    while True:
        if bridge.error is not None:
            raise RuntimeError(f"CAN bridge stopped: {bridge.error}")
        event = keyboard.poll()
        if event == KEY_RIGHT:
            print("RIGHT pressed: reset finished early", flush=True)
            return True
        if event == KEY_LEFT:
            print("LEFT is ignored during reset; press RIGHT to continue", flush=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.03, remaining))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automatic Piper dual-RGB collection in LeRobot v3 format"
    )
    parser.add_argument("--master-can", default="can_master")
    parser.add_argument("--slave-can", default="can_slave")
    parser.add_argument("--firmware", default=PiperFW.V189)
    parser.add_argument(
        "--camera-serial", "--wrist-camera-serial",
        dest="wrist_camera_serial", default=None,
    )
    parser.add_argument("--third-camera-serial", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--episode-seconds", type=float, default=60.0)
    parser.add_argument("--reset-seconds", type=float, default=60.0)
    parser.add_argument("--start-delay-seconds", type=float, default=3.0)
    parser.add_argument(
        "--save-path", default="./save/pick_and_place_the_black_block_lerobot_v3",
        help="parent directory for timestamped dataset sessions",
    )
    parser.add_argument("--dataset-name", default="pick_and_place_the_black_block_")
    parser.add_argument("--task", default="Pick up and place the the_black_block_")
    parser.add_argument(
        "--video-codec", default="libsvtav1",
        help="FFmpeg/PyAV codec; libsvtav1 gives compact CPU AV1 video",
    )
    parser.add_argument(
        "--video-gop",
        type=int,
        default=2,
        help="video keyframe interval; default 2 matches LeRobot v3",
    )
    parser.add_argument(
        "--video-preset",
        type=int,
        default=12,
        help="SVT-AV1 speed preset (0 slowest/best compression, 13 fastest)",
    )
    parser.add_argument("--encoder-threads", type=int, default=2)
    parser.add_argument("--encoder-queue-size", type=int, default=120)
    parser.add_argument(
        "--single-file-limit-mb", type=int, default=100_000,
        help="high default keeps all episodes in one file per camera",
    )
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--yes", action="store_true", help="skip initial Enter prompt")
    args = parser.parse_args()
    positive = {
        "fps": args.fps,
        "num-episodes": args.num_episodes,
        "episode-seconds": args.episode_seconds,
        "single-file-limit-mb": args.single_file_limit_mb,
        "video-gop": args.video_gop,
        "encoder-threads": args.encoder_threads,
        "encoder-queue-size": args.encoder_queue_size,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if args.width <= 0 or args.height <= 0:
        parser.error("camera width and height must be positive")
    if args.reset_seconds < 0 or args.start_delay_seconds < 0:
        parser.error("reset/start-delay seconds cannot be negative")
    if not 0 <= args.video_preset <= 13:
        parser.error("--video-preset must be between 0 and 13")
    if args.master_can == args.slave_can:
        parser.error("master and slave CAN interfaces must be different")
    return args


def configure_streaming_video_encoder(dataset, gop: int, preset: int) -> None:
    """Apply capture-time settings before the first streaming frame is queued."""
    encoder = getattr(dataset, "_streaming_encoder", None)
    if encoder is None:
        raise RuntimeError(
            "this LeRobot version did not create a streaming video encoder"
        )
    encoder.g = int(gop)
    encoder.preset = int(preset)


def read_follower_state(slave, slave_gripper) -> tuple[np.ndarray, np.ndarray, int]:
    joint_msg = wait_message(slave.get_joint_angles, "joint")
    eef_msg = wait_message(slave.get_flange_pose, "flange pose")
    gripper_msg = slave_gripper.get_gripper_status()
    joints = np.asarray(joint_msg.msg, dtype=np.float32)
    eef_sdk = np.asarray(eef_msg.msg, dtype=np.float32)
    gripper = 0.0 if gripper_msg is None else float(gripper_msg.msg.value)
    qpos = np.concatenate((joints, [gripper])).astype(np.float32)
    if qpos.shape != (7,) or eef_sdk.shape != (6,):
        raise RuntimeError(
            f"unexpected follower feedback: qpos={qpos.shape}, eef={eef_sdk.shape}"
        )
    return qpos, eef_sdk, time.time_ns()


def main() -> int:
    # Deployment imports the camera/arm helpers from this file from a leaner
    # environment, so keep LeRobot as a collection-only lazy dependency.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    args = parse_args()
    cameras: dict[str, D455Camera] = {}
    bridge: CanBridge | None = None
    dataset: LeRobotDataset | None = None
    dataset_root: Path | None = None
    keyboard: EpisodeKeyboard | None = None
    progress = CollectionProgress(args.num_episodes)
    interrupted = False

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

        wrist_serial, third_serial, available = select_camera_serials(
            args.wrist_camera_serial, args.third_camera_serial
        )
        print(f"Detected RealSense cameras: {available}")
        cameras["wrist"] = D455Camera(
            wrist_serial, args.width, args.height, args.fps, save_depth=False
        )
        cameras["third"] = D455Camera(
            third_serial, args.width, args.height, args.fps, save_depth=False
        )
        for name, camera in cameras.items():
            print(f"{name} RGB camera ready: serial={camera.serial}")

        canonical_fk = PiperCanonicalKinematics()
        print(
            "EEF convention: the current Piper MDH FK from pyAgxArm is applied to both "
            "leader and follower joints; raw SDK flange pose is diagnostics only"
        )
        action_state = MasterAction()
        bridge = CanBridge(args.master_can, args.slave_can, action_state)
        bridge.start()
        if not bridge.ready_event.wait(timeout=2.0) or bridge.error is not None:
            raise RuntimeError(f"CAN bridge failed to start: {bridge.error}")

        print("Waiting for a complete leader command; move the leader arm if needed...")
        while action_state.snapshot()[0] is None:
            if bridge.error is not None:
                raise RuntimeError(f"CAN bridge stopped: {bridge.error}")
            time.sleep(0.01)

        spoken_task = " ".join(args.task.replace("_", " ").split())
        speak(f"Task: {spoken_task}", not args.no_voice)
        if not args.yes:
            input(
                "Clear the follower workspace. Press Enter once to start the fully "
                "automatic episode cycle: "
            )

        started_at = datetime.now()
        session_name = f"{args.dataset_name}_{started_at.strftime('%Y%m%d-%H-%M-%S')}"
        dataset_root = Path(args.save_path).expanduser().resolve() / session_name
        repo_id = f"local/{session_name}"
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=args.fps,
            features=dataset_features(args.width, args.height),
            root=dataset_root,
            robot_type="piper_master_slave",
            use_videos=True,
            video_backend="pyav",
            batch_encoding_size=1,
            vcodec=args.video_codec,
            streaming_encoding=True,
            encoder_queue_maxsize=args.encoder_queue_size,
            encoder_threads=args.encoder_threads,
        )
        configure_streaming_video_encoder(
            dataset, gop=args.video_gop, preset=args.video_preset
        )
        dataset.meta.update_chunk_settings(
            video_files_size_in_mb=args.single_file_limit_mb,
            data_files_size_in_mb=args.single_file_limit_mb,
        )
        print(
            f"Video encoder: codec={args.video_codec}, pix_fmt=yuv420p, "
            f"crf=30, gop={args.video_gop}, preset={args.video_preset}"
        )

        session_metadata = {
            "format": "lerobot_v3_piper_master_slave_v2",
            "created_at": started_at.isoformat(),
            "repo_id": repo_id,
            "master_can": args.master_can,
            "slave_can": args.slave_can,
            "firmware": str(args.firmware),
            "camera_serials": {name: camera.serial for name, camera in cameras.items()},
            "depth_saved": False,
            "fps": args.fps,
            "requested_episodes": args.num_episodes,
            "episode_seconds": args.episode_seconds,
            "reset_seconds": args.reset_seconds,
            "video_encoding": {
                "codec": args.video_codec,
                "pixel_format": "yuv420p",
                "crf": 30,
                "gop": args.video_gop,
                "preset": args.video_preset,
                "encoder_threads": args.encoder_threads,
            },
            "action_semantics": (
                "canonical official-MDH world-frame follower-to-leader delta xyz; "
                "relative orientation "
                "rotation vector R_leader*inverse(R_follower); leader gripper width metres"
            ),
            "action_joint_absolute_semantics": (
                "leader native joints radians plus gripper width metres"
            ),
            "observation_semantics": (
                "follower joint/gripper feedback; observation.eef_pose uses the "
                "pyAgxArm Piper MDH FK matching current official DH parameters; "
                "observation.eef_pose_sdk is raw controller flange feedback for "
                "diagnostics only"
            ),
            "leader_observation_semantics": (
                "leader native joint/gripper command and the same pyAgxArm "
                "Piper MDH FK"
            ),
            "eef_kinematics": {
                "implementation": "pyAgxArm.utiles.mdh_kinematics",
                "preset": "piper",
                "canonical_inputs": ["follower joints", "leader joints"],
                "controller_flange_used_for_action": False,
            },
            "eef_consistency_guard": {
                "joint_difference_rad": EEF_SANITY_JOINT_DIFF_RAD,
                "max_translation_m": EEF_SANITY_TRANSLATION_M,
                "max_rotation_rad": EEF_SANITY_ROTATION_RAD,
            },
        }
        sidecar = dataset_root / "meta" / "piper_capture.json"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(
            json.dumps(session_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if args.start_delay_seconds:
            print(
                f"Collection starts in {args.start_delay_seconds:g} seconds",
                flush=True,
            )
            sleep_until(time.monotonic() + args.start_delay_seconds, bridge)

        frames_per_episode = round(args.episode_seconds * args.fps)
        print(f"Dataset root: {dataset_root}")
        print(
            f"Automatic cycle: {args.num_episodes} episodes, "
            f"{frames_per_episode} frames each, {args.reset_seconds:g}s reset"
        )
        keyboard = EpisodeKeyboard()
        keyboard.start()

        while not progress.done:
            human_index = progress.human_episode_number
            speak(
                f"Start recording episode {human_index}",
                not args.no_voice,
            )
            episode_start = time.monotonic()
            recorded_frames = 0
            discard_current = False
            finish_early = False

            for frame_index in range(frames_per_episode):
                target_time = episode_start + frame_index / args.fps
                sleep_until(target_time, bridge)
                event = keyboard.poll()
                if event == KEY_LEFT:
                    discard_current = True
                    print(
                        f"LEFT pressed: discard recording attempt for episode "
                        f"{human_index}",
                        flush=True,
                    )
                    break
                if event == KEY_RIGHT:
                    if recorded_frames == 0:
                        print(
                            "RIGHT ignored: record at least one frame before finishing",
                            flush=True,
                        )
                    else:
                        finish_early = True
                        print(
                            f"RIGHT pressed: finish episode {human_index} early",
                            flush=True,
                        )
                        break
                wrist_rgb, _, wrist_timestamp_ns = cameras["wrist"].get()
                third_rgb, _, third_timestamp_ns = cameras["third"].get()
                leader_state, action_timestamp_ns = action_state.snapshot()
                if leader_state is None:
                    raise RuntimeError("leader command became unavailable")

                follower_state, follower_eef_sdk, state_timestamp_ns = (
                    read_follower_state(slave, slave_gripper)
                )
                follower_eef = canonical_fk.pose(follower_state[:6])
                leader_eef = canonical_fk.pose(leader_state[:6])
                action = relative_eef_action(
                    follower_eef, leader_eef, float(leader_state[6])
                )
                validate_canonical_eef_pair(
                    follower_state[:6], leader_state[:6], action
                )
                dataset.add_frame(
                    {
                        "observation.state": follower_state,
                        "observation.eef_pose": follower_eef,
                        "observation.eef_pose_sdk": follower_eef_sdk,
                        "observation.leader_state": leader_state.astype(np.float32),
                        "observation.leader_eef_pose": leader_eef,
                        "action": action,
                        "action.joint_absolute": leader_state.astype(np.float32),
                        "timestamp.action_ns": np.asarray(
                            [action_timestamp_ns], dtype=np.int64
                        ),
                        "timestamp.state_ns": np.asarray(
                            [state_timestamp_ns], dtype=np.int64
                        ),
                        "timestamp.cam_wrist_ns": np.asarray(
                            [wrist_timestamp_ns], dtype=np.int64
                        ),
                        "timestamp.cam_third_ns": np.asarray(
                            [third_timestamp_ns], dtype=np.int64
                        ),
                        "observation.images.wrist": wrist_rgb,
                        "observation.images.third": third_rgb,
                        "task": args.task,
                    }
                )
                recorded_frames += 1

            if discard_current:
                dataset.clear_episode_buffer(delete_images=True)
                progress.mark_discarded()
                speak(
                    f"Discard episode {human_index}. Now reset environment",
                    not args.no_voice,
                )
                if args.reset_seconds > 0:
                    reset_deadline = time.monotonic() + args.reset_seconds
                    if wait_for_reset(reset_deadline, bridge, keyboard):
                        progress.skipped_resets += 1
                # Discarding does not advance completed_episodes, so the next
                # recording attempt keeps exactly the same spoken number.
                continue

            final_episode = human_index == args.num_episodes
            end_message = (
                f"End recording episode {human_index}. Collection complete"
                if final_episode
                else f"End recording episode {human_index}. Now reset environment"
            )
            speak(end_message, not args.no_voice)
            dataset.save_episode()
            progress.mark_saved(early=finish_early)
            print(
                f"Episode {human_index}/{args.num_episodes} saved "
                f"({recorded_frames} frames)"
            )
            # Saving the requested final episode ends the program immediately;
            # RIGHT during that episode therefore behaves as save-and-exit.
            if progress.done:
                break
            if args.reset_seconds > 0:
                reset_deadline = time.monotonic() + args.reset_seconds
                if wait_for_reset(reset_deadline, bridge, keyboard):
                    progress.skipped_resets += 1

    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted: completed episodes will be finalized; partial episode discarded.")
        if dataset is not None and dataset.episode_buffer.get("size", 0) > 0:
            dataset.clear_episode_buffer(delete_images=True)
    except Exception:
        # A camera/CAN/encoder failure must never turn an incomplete attempt
        # into a nominal episode.  Completed episodes remain recoverable.
        if dataset is not None and dataset.episode_buffer.get("size", 0) > 0:
            dataset.clear_episode_buffer(delete_images=True)
        raise
    finally:
        if keyboard is not None:
            keyboard.close()
        if dataset is not None:
            dataset.finalize()
            if dataset_root is not None:
                sidecar = dataset_root / "meta" / "piper_capture.json"
                if sidecar.exists():
                    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                    metadata["completed_episodes"] = progress.completed_episodes
                    metadata["discarded_attempts"] = progress.discarded_attempts
                    metadata["early_finished_episodes"] = (
                        progress.early_finished_episodes
                    )
                    metadata["skipped_resets"] = progress.skipped_resets
                    metadata["interrupted"] = interrupted
                    metadata["finished_at"] = datetime.now().isoformat()
                    sidecar.write_text(
                        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                print(
                    f"Finalized {progress.completed_episodes} episodes at "
                    f"{dataset_root}; discarded attempts={progress.discarded_attempts}"
                )
        if bridge is not None:
            bridge.stop()
        for camera in cameras.values():
            camera.stop()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

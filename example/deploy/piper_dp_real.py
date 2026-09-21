#!/usr/bin/env python3
"""Deploy joint-absolute or EEF-delta Diffusion Policy on one Piper arm.

Supported policy semantics:
  joint-absolute:
    observation = two RGB cameras + follower joints[6] + gripper width
    action      = absolute joints[6] + absolute gripper width
  eef-delta-world-rotvec:
    observation = two RGB cameras + follower EEF xyz+rpy + gripper width
    action      = world-frame delta xyz + relative rotation-vector + gripper

Safety defaults:
  * without --execute this program never sends a motion command;
  * --offline-hdf5 does not open CAN or RealSense devices;
  * execution is bounded by joint/gripper limits, per-frame step limits,
    feedback tracking checks, an inference watchdog, and a time limit.
"""

from __future__ import annotations

import argparse
from collections import deque
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DP_ROOT = PROJECT_ROOT / "Policy" / "DP"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_CHECKPOINT = Path("/home/qikang/20.ckpt")
DEFAULT_WRIST_SERIAL = "260722303168"

# From piper_description_with_teach.urdf. A margin is applied below.
PIPER_JOINT_LOWER = np.array([-2.618, 0.0, -2.967, -1.745, -1.22, -2.0944])
PIPER_JOINT_UPPER = np.array([2.618, 3.14, 0.0, 1.745, 1.22, 2.0944])
PIPER_GRIPPER_LOWER = 0.0
PIPER_GRIPPER_UPPER = 0.07
PIPER_EEF_LOWER = np.array([-0.10, -0.55, 0.03], dtype=np.float64)
PIPER_EEF_UPPER = np.array([0.65, 0.55, 0.70], dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real Piper deployment for the trained two-camera Diffusion Policy"
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--device", default="auto", help="auto, cuda, cuda:0, or cpu (default: auto)"
    )
    parser.add_argument(
        "--weights",
        choices=("auto", "ema", "model"),
        default="auto",
        help="checkpoint weights; auto follows training.use_ema",
    )
    parser.add_argument(
        "--action-mode",
        choices=(
            "auto",
            "joint-absolute",
            "eef-delta-world-rotvec",
            "eef-delta-local-rpy",
        ),
        default="auto",
        help=(
            "checkpoint action semantics; auto distinguishes the known joint and "
            "EEF checkpoints from their normalizer ranges"
        ),
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=20,
        help="diffusion sampling steps (default: 20 for responsive real-time control)",
    )

    offline = parser.add_argument_group("offline validation")
    offline.add_argument(
        "--offline-hdf5",
        type=Path,
        default=None,
        help="run one prediction from a recorded episode; opens no hardware",
    )
    offline.add_argument(
        "--offline-frame",
        type=int,
        default=None,
        help="last observation frame; default is the middle of its annotated valid range",
    )
    offline.add_argument(
        "--offline-max-joint-error",
        type=float,
        default=0.35,
        help="fail if first prediction differs from recorded action by more than this (rad)",
    )
    offline.add_argument(
        "--offline-max-gripper-error",
        type=float,
        default=0.03,
        help="fail if first gripper prediction error exceeds this (metres)",
    )

    hardware = parser.add_argument_group("hardware")
    hardware.add_argument("--can", default="can_slave", help="follower SocketCAN interface")
    hardware.add_argument("--firmware", default="v189")
    hardware.add_argument("--wrist-camera-serial", default=DEFAULT_WRIST_SERIAL)
    hardware.add_argument("--third-camera-serial", default=None)
    hardware.add_argument("--camera-width", type=int, default=640)
    hardware.add_argument("--camera-height", type=int, default=480)
    hardware.add_argument("--camera-fps", type=int, default=30)
    hardware.add_argument("--show-cameras", action="store_true")

    execution = parser.add_argument_group("motion execution")
    execution.add_argument(
        "--execute",
        action="store_true",
        help="actually send commands; omission means inference-only dry-run",
    )
    execution.add_argument("--yes", action="store_true", help="skip the final RUN prompt")
    execution.add_argument("--rate", type=float, default=30.0)
    execution.add_argument(
        "--action-steps",
        type=int,
        default=None,
        help="actions executed per prediction; default uses checkpoint n_action_steps",
    )
    execution.add_argument(
        "--max-seconds",
        type=float,
        default=600.0,
        help="maximum real execution time in seconds (default: 600 = 10 minutes)",
    )
    execution.add_argument("--dry-run-cycles", type=int, default=1)
    execution.add_argument("--max-inference-seconds", type=float, default=0.4)
    execution.add_argument("--max-initial-jump", type=float, default=0.25)
    execution.add_argument("--max-joint-step", type=float, default=0.05)
    execution.add_argument("--max-gripper-step", type=float, default=0.005)
    execution.add_argument("--max-tracking-error", type=float, default=0.50)
    execution.add_argument("--max-eef-translation-step", type=float, default=0.015)
    execution.add_argument("--max-eef-rotation-step", type=float, default=0.08)
    execution.add_argument("--max-eef-position-error", type=float, default=0.15)
    execution.add_argument("--max-eef-rotation-error", type=float, default=0.80)
    execution.add_argument("--joint-limit-margin", type=float, default=0.005)
    execution.add_argument(
        "--chunk-blend-steps",
        type=int,
        default=4,
        help="blend the start of each new action chunk over this many commands",
    )
    execution.add_argument("--gripper-force", type=float, default=1.0)
    execution.add_argument(
        "--allow-cpu-execute",
        action="store_true",
        help="allow real motion on CPU; normally refused because inference is too slow",
    )
    execution.add_argument(
        "--log-dir", type=Path, default=PROJECT_ROOT / "save" / "dp_deploy_logs"
    )
    args = parser.parse_args()

    positive = {
        "rate": args.rate,
        "max_seconds": args.max_seconds,
        "max_inference_seconds": args.max_inference_seconds,
        "max_initial_jump": args.max_initial_jump,
        "max_joint_step": args.max_joint_step,
        "max_gripper_step": args.max_gripper_step,
        "max_tracking_error": args.max_tracking_error,
        "max_eef_translation_step": args.max_eef_translation_step,
        "max_eef_rotation_step": args.max_eef_rotation_step,
        "max_eef_position_error": args.max_eef_position_error,
        "max_eef_rotation_error": args.max_eef_rotation_error,
        "gripper_force": args.gripper_force,
        "offline_max_joint_error": args.offline_max_joint_error,
        "offline_max_gripper_error": args.offline_max_gripper_error,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_inference_steps is not None and args.num_inference_steps <= 0:
        parser.error("--num-inference-steps must be positive")
    if args.action_steps is not None and args.action_steps <= 0:
        parser.error("--action-steps must be positive")
    if args.dry_run_cycles <= 0:
        parser.error("--dry-run-cycles must be positive")
    if args.chunk_blend_steps < 0:
        parser.error("--chunk-blend-steps must be non-negative")
    if not 0 <= args.joint_limit_margin < 0.5:
        parser.error("--joint-limit-margin must be in [0, 0.5)")
    if args.offline_hdf5 is not None and args.execute:
        parser.error("--offline-hdf5 and --execute cannot be used together")
    return args


def require_model_runtime() -> None:
    required = ("torch", "torchvision", "hydra", "omegaconf", "dill", "diffusers", "zarr")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            "missing DP runtime packages: "
            + ", ".join(missing)
            + ". Run: bash Policy/DP/setup_piper_deploy_env.sh"
        )


def select_device(requested: str):
    import torch

    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but PyTorch cannot see a GPU. Check nvidia-smi/driver, "
            "then reactivate piper_dp_deploy."
        )
    return device


class RealPiperDP:
    """Minimal checkpoint loader: policy + EMA weights, without training optimizer."""

    def __init__(
        self,
        checkpoint: Path,
        device_name: str,
        inference_steps: int | None,
        weights: str = "auto",
        action_mode: str = "auto",
    ):
        require_model_runtime()
        import dill
        import hydra
        import torch

        checkpoint = checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if str(DP_ROOT) not in sys.path:
            sys.path.insert(0, str(DP_ROOT))

        self.device = select_device(device_name)
        print(f"Loading checkpoint metadata/weights: {checkpoint}", flush=True)
        load_kwargs = dict(map_location="cpu", pickle_module=dill, weights_only=False)
        try:
            payload = torch.load(str(checkpoint), mmap=True, **load_kwargs)
        except TypeError:
            payload = torch.load(str(checkpoint), **load_kwargs)

        cfg = payload["cfg"]
        # A checkpoint can remember that training started from ImageNet weights.
        # All final ResNet parameters are already present in the checkpoint, so
        # downloading the initialization again is unnecessary and breaks fully
        # offline deployment. Instantiate an uninitialized backbone, then load
        # the complete checkpoint state dict strictly below.
        rgb_model_cfg = cfg.policy.obs_encoder.rgb_model
        if "weights" in rgb_model_cfg:
            rgb_model_cfg.weights = None
        self.policy = hydra.utils.instantiate(cfg.policy)
        use_ema = bool(cfg.training.use_ema)
        if weights == "auto":
            state_key = "ema_model" if use_ema else "model"
        else:
            state_key = "ema_model" if weights == "ema" else "model"
        if state_key not in payload["state_dicts"]:
            raise KeyError(f"checkpoint has no state_dicts[{state_key!r}]")
        self.policy.load_state_dict(payload["state_dicts"][state_key], strict=True)
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.n_action_steps = int(cfg.n_action_steps)
        self.horizon = int(cfg.horizon)
        self.image_shapes = {
            key: tuple(int(x) for x in cfg.shape_meta.obs[key].shape)
            for key in ("cam_third", "cam_wrist")
        }
        self.action_dim = int(cfg.shape_meta.action.shape[0])
        self.state_dim = int(cfg.shape_meta.obs.agent_pos.shape[0])
        if self.action_dim != 7 or self.state_dim != 7:
            raise RuntimeError(
                f"expected 7-D Piper state/action, got state={self.state_dim}, "
                f"action={self.action_dim}"
            )
        if inference_steps is not None:
            self.policy.num_inference_steps = int(inference_steps)

        del payload
        gc.collect()
        self.policy.to(self.device)
        self.policy.eval()
        self.action_min, self.action_max = self._normalizer_range("action")
        self.state_min, self.state_max = self._normalizer_range("agent_pos")
        self.action_mode = self._resolve_action_mode(action_mode)
        print(
            f"Loaded {state_key} policy on {self.device}; "
            f"obs_steps={self.n_obs_steps}, action_steps={self.n_action_steps}, "
            f"horizon={self.horizon}, diffusion_steps={self.policy.num_inference_steps}, "
            f"action_mode={self.action_mode}"
        )
        print("training state min: ", np.round(self.state_min, 5))
        print("training state max: ", np.round(self.state_max, 5))
        print("training action min:", np.round(self.action_min, 5))
        print("training action max:", np.round(self.action_max, 5))

    def _normalizer_range(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        stats = self.policy.normalizer[key].get_input_stats()
        lower = stats["min"].detach().cpu().numpy().astype(np.float64)
        upper = stats["max"].detach().cpu().numpy().astype(np.float64)
        return lower, upper

    def _resolve_action_mode(self, requested: str) -> str:
        if requested != "auto":
            return requested
        # EEF observations have metre-scale xyz in the first three entries;
        # the known delta policy also has centimetre-scale first-three actions.
        state_xyz_is_workspace = bool(
            np.all(self.state_min[:3] > -0.75)
            and np.all(self.state_max[:3] < 1.25)
        )
        action_xyz_is_delta = bool(
            np.max(np.abs(np.r_[self.action_min[:3], self.action_max[:3]])) < 0.25
        )
        if state_xyz_is_workspace and action_xyz_is_delta:
            # This is the convention produced by
            # piper_master_slave_collect.relative_eef_action.
            return "eef-delta-world-rotvec"
        return "joint-absolute"

    def predict(self, history: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, float]:
        import torch

        if not history:
            raise ValueError("observation history is empty")
        selected = history[-self.n_obs_steps :]
        while len(selected) < self.n_obs_steps:
            selected.insert(0, selected[0])
        obs_np = {
            key: np.stack([item[key] for item in selected], axis=0).astype(np.float32)
            for key in ("cam_third", "cam_wrist", "agent_pos")
        }
        obs = {
            key: torch.from_numpy(value).unsqueeze(0).to(self.device)
            for key, value in obs_np.items()
        }
        started = time.monotonic()
        with torch.inference_mode():
            result = self.policy.predict_action(obs)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.monotonic() - started
        actions = result["action"][0].detach().cpu().numpy().astype(np.float64)
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.all(np.isfinite(actions)):
            raise RuntimeError(f"invalid model action output: shape={actions.shape}")
        return actions, elapsed


def preprocess_rgb(image: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    import cv2

    channels, height, width = shape
    if channels != 3 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected RGB HWC image, got {image.shape}; model expects {shape}")
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(np.moveaxis(image, -1, 0), dtype=np.float32) / 255.0


def make_observation(
    cam_third: np.ndarray,
    cam_wrist: np.ndarray,
    agent_pos: np.ndarray,
    model: RealPiperDP,
) -> dict[str, np.ndarray]:
    agent_pos = np.asarray(agent_pos, dtype=np.float32)
    if agent_pos.shape != (7,) or not np.all(np.isfinite(agent_pos)):
        raise RuntimeError(f"invalid Piper agent_pos: {agent_pos!r}")
    return {
        "cam_third": preprocess_rgb(cam_third, model.image_shapes["cam_third"]),
        "cam_wrist": preprocess_rgb(cam_wrist, model.image_shapes["cam_wrist"]),
        "agent_pos": agent_pos,
    }


def offline_validate(args: argparse.Namespace, model: RealPiperDP) -> int:
    import h5py

    path = args.offline_hdf5.expanduser().resolve()
    default_index = None
    range_path = path.with_suffix(".valid_range.json")
    if args.offline_frame is None and range_path.is_file():
        annotation = json.loads(range_path.read_text(encoding="utf-8"))
        valid_start = int(annotation["valid_start"])
        valid_end = int(annotation["valid_end"])
        default_index = (valid_start + valid_end - 1) // 2
    with h5py.File(path, "r") as h5:
        paths = {
            "third": "observations/images/cam_third_color",
            "wrist": "observations/images/cam_wrist_color",
            "qpos": "observations/qpos",
            "eef": "observations/eef",
            "action": "action",
        }
        missing = [value for value in paths.values() if value not in h5]
        if missing:
            raise KeyError(f"{path} is missing {missing}")
        count = int(h5[paths["action"]].shape[0])
        requested_index = (
            args.offline_frame
            if args.offline_frame is not None
            else (default_index if default_index is not None else count // 2)
        )
        index = min(max(int(requested_index), 0), count - 1)
        history = []
        for frame_index in range(index - model.n_obs_steps + 1, index + 1):
            frame_index = max(0, frame_index)
            qpos = np.asarray(h5[paths["qpos"]][frame_index])
            if model.action_mode.startswith("eef-delta"):
                agent_pos = np.concatenate(
                    (np.asarray(h5[paths["eef"]][frame_index]), [qpos[6]])
                )
            else:
                agent_pos = qpos
            history.append(
                make_observation(
                    np.asarray(h5[paths["third"]][frame_index]),
                    np.asarray(h5[paths["wrist"]][frame_index]),
                    agent_pos,
                    model,
                )
            )
        recorded = np.asarray(h5[paths["action"]][index], dtype=np.float64)
    predicted, elapsed = model.predict(history)
    clipped = np.clip(predicted, model.action_min, model.action_max)
    pose_error = np.abs(clipped[0, :6] - recorded[:6])
    gripper_error = abs(float(clipped[0, 6] - recorded[6]))
    print(f"OFFLINE RESULT: {path}")
    print(f"frame={index}/{count-1}, inference={elapsed:.3f}s")
    print("recorded action: ", np.round(recorded, 5))
    print("predicted first: ", np.round(predicted[0], 5))
    print("range-clipped:   ", np.round(clipped[0], 5))
    print("predicted chunk shape:", predicted.shape)
    print(
        f"max first-six error={pose_error.max():.4f}, "
        f"gripper error={gripper_error:.4f} m"
    )
    if pose_error.max() > args.offline_max_joint_error or gripper_error > args.offline_max_gripper_error:
        raise RuntimeError(
            "OFFLINE MODEL QUALITY CHECK FAILED: prediction does not match an "
            "in-distribution recorded action. Do not use --execute on real hardware."
        )
    print("OFFLINE MODEL QUALITY CHECK PASSED")
    return 0


def wait_for(getter, label: str, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = getter()
        if value is not None:
            return value
        time.sleep(0.01)
    raise RuntimeError(f"no valid {label} feedback within {timeout:.1f}s")


def read_robot_feedback(arm, gripper) -> dict[str, np.ndarray]:
    joint_msg = wait_for(arm.get_joint_angles, "joint")
    eef_msg = wait_for(arm.get_flange_pose, "flange pose")
    gripper_msg = wait_for(gripper.get_gripper_status, "gripper")
    joints = np.asarray(joint_msg.msg, dtype=np.float64)
    eef = np.asarray(eef_msg.msg, dtype=np.float64)
    width = getattr(gripper_msg.msg, "value", None)
    if width is None:
        width = getattr(gripper_msg.msg, "width", None)
    if joints.shape != (6,) or eef.shape != (6,) or width is None:
        raise RuntimeError(
            f"invalid feedback: joints={joints}, eef={eef}, gripper={gripper_msg.msg}"
        )
    qpos = np.concatenate((joints, [float(width)]))
    eef_state = np.concatenate((eef, [float(width)]))
    if not np.all(np.isfinite(qpos)) or not np.all(np.isfinite(eef_state)):
        raise RuntimeError(f"non-finite feedback: qpos={qpos}, eef_state={eef_state}")
    return {"qpos": qpos, "eef_state": eef_state}


def read_qpos(arm, gripper) -> np.ndarray:
    """Backward-compatible helper used by joint-absolute deployment."""
    return read_robot_feedback(arm, gripper)["qpos"]


def enable_follower(arm, timeout: float = 5.0) -> None:
    arm.set_follower_mode()
    deadline = time.monotonic() + timeout
    states = []
    while time.monotonic() < deadline:
        arm.enable()
        states = list(arm.get_joints_enable_status_list())
        if len(states) == 6 and all(states):
            arm.set_motion_mode()
            return
        time.sleep(0.1)
    raise RuntimeError(f"unable to enable all Piper joints: {states}")


def check_state_distribution(agent_pos: np.ndarray, model: RealPiperDP) -> None:
    if model.action_mode.startswith("eef-delta"):
        # xyz metres, rpy radians, gripper metres.
        margin = np.array([0.06, 0.06, 0.06, 0.35, 0.35, 0.35, 0.01])
        label = "eef+gripper"
    else:
        margin = np.array([0.15] * 6 + [0.01])
        label = "qpos"
    outside = (agent_pos < model.state_min - margin) | (
        agent_pos > model.state_max + margin
    )
    if np.any(outside):
        raise RuntimeError(
            "current robot state is outside the training distribution. "
            f"{label}={np.round(agent_pos, 5)}, train_min={np.round(model.state_min, 5)}, "
            f"train_max={np.round(model.state_max, 5)}. Move the arm to the demonstrated "
            "start area before deployment."
        )


def sanitize_action(
    raw: np.ndarray,
    previous: np.ndarray,
    model: RealPiperDP,
    args: argparse.Namespace,
    execution_target: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (7,) or not np.all(np.isfinite(raw)):
        raise RuntimeError(f"invalid action: {raw!r}")
    if execution_target is None:
        execution_target = raw
    execution_target = np.asarray(execution_target, dtype=np.float64)
    if execution_target.shape != (7,) or not np.all(np.isfinite(execution_target)):
        raise RuntimeError(f"invalid blended action: {execution_target!r}")
    train_clipped = np.clip(execution_target, model.action_min, model.action_max)
    lower = np.concatenate(
        (PIPER_JOINT_LOWER + args.joint_limit_margin, [PIPER_GRIPPER_LOWER])
    )
    upper = np.concatenate(
        (PIPER_JOINT_UPPER - args.joint_limit_margin, [PIPER_GRIPPER_UPPER])
    )
    hard_clipped = np.clip(train_clipped, lower, upper)
    max_step = np.array([args.max_joint_step] * 6 + [args.max_gripper_step])
    safe = previous + np.clip(hard_clipped - previous, -max_step, max_step)
    return safe, {
        "raw": raw.tolist(),
        "blended_target": execution_target.tolist(),
        "train_clipped": train_clipped.tolist(),
        "hard_clipped": hard_clipped.tolist(),
        "safe": safe.tolist(),
    }


def apply_eef_delta(
    base_pose: np.ndarray, delta_pose: np.ndarray, mode: str
) -> np.ndarray:
    """Compose a relative EEF action with an absolute flange pose."""
    from scipy.spatial.transform import Rotation

    base_pose = np.asarray(base_pose, dtype=np.float64)
    delta_pose = np.asarray(delta_pose, dtype=np.float64)
    if mode == "eef-delta-local-rpy":
        base_rotation = Rotation.from_euler("XYZ", base_pose[3:])
        delta_rotation = Rotation.from_euler("XYZ", delta_pose[3:])
        target_xyz = base_pose[:3] + base_rotation.apply(delta_pose[:3])
        target_rotation = base_rotation * delta_rotation
        target_rpy = target_rotation.as_euler("XYZ")
    elif mode == "eef-delta-world-rotvec":
        base_rotation = Rotation.from_euler("xyz", base_pose[3:])
        delta_rotation = Rotation.from_rotvec(delta_pose[3:])
        target_xyz = base_pose[:3] + delta_pose[:3]
        target_rotation = delta_rotation * base_rotation
        target_rpy = target_rotation.as_euler("xyz")
    else:
        raise ValueError(f"not an EEF delta mode: {mode}")
    return np.concatenate((target_xyz, target_rpy))


def scale_rotation_delta(
    delta_rotation: np.ndarray, mode: str, scale: float, max_angle: float
) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    delta_rotation = np.asarray(delta_rotation, dtype=np.float64)
    if mode == "eef-delta-world-rotvec":
        rotvec = delta_rotation * float(scale)
    elif mode == "eef-delta-local-rpy":
        rotvec = Rotation.from_euler("XYZ", delta_rotation).as_rotvec() * float(scale)
    else:
        raise ValueError(f"not an EEF delta mode: {mode}")
    angle = float(np.linalg.norm(rotvec))
    if angle > max_angle:
        rotvec *= max_angle / angle
    if mode == "eef-delta-world-rotvec":
        return rotvec
    return Rotation.from_rotvec(rotvec).as_euler("XYZ")


def eef_tracking_errors(actual_pose: np.ndarray, target_pose: np.ndarray) -> tuple[float, float]:
    from scipy.spatial.transform import Rotation

    actual_pose = np.asarray(actual_pose, dtype=np.float64)
    target_pose = np.asarray(target_pose, dtype=np.float64)
    position_error = float(np.linalg.norm(actual_pose[:3] - target_pose[:3]))
    actual_rotation = Rotation.from_euler("xyz", actual_pose[3:])
    target_rotation = Rotation.from_euler("xyz", target_pose[3:])
    rotation_error = float((target_rotation * actual_rotation.inv()).magnitude())
    return position_error, rotation_error


def sanitize_eef_delta(
    raw: np.ndarray,
    previous_command: np.ndarray,
    model: RealPiperDP,
    args: argparse.Namespace,
    blend_alpha: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Turn a relative EEF action into a bounded absolute Piper pose command."""
    raw = np.asarray(raw, dtype=np.float64)
    previous_command = np.asarray(previous_command, dtype=np.float64)
    if raw.shape != (7,) or previous_command.shape != (7,):
        raise RuntimeError(f"invalid EEF action/state: raw={raw.shape}, prev={previous_command.shape}")
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(previous_command)):
        raise RuntimeError(f"non-finite EEF action/state: raw={raw}, prev={previous_command}")

    train_clipped = np.clip(raw, model.action_min, model.action_max)
    delta = train_clipped[:6].copy()
    delta[:3] *= float(blend_alpha)
    translation_norm = float(np.linalg.norm(delta[:3]))
    if translation_norm > args.max_eef_translation_step:
        delta[:3] *= args.max_eef_translation_step / translation_norm
    delta[3:] = scale_rotation_delta(
        delta[3:], model.action_mode, blend_alpha, args.max_eef_rotation_step
    )

    target_pose = apply_eef_delta(
        previous_command[:6], delta, model.action_mode
    )
    unclipped_target_pose = target_pose.copy()
    target_pose[:3] = np.clip(target_pose[:3], PIPER_EEF_LOWER, PIPER_EEF_UPPER)

    requested_gripper = float(
        np.clip(train_clipped[6], PIPER_GRIPPER_LOWER, PIPER_GRIPPER_UPPER)
    )
    blended_gripper = previous_command[6] + float(blend_alpha) * (
        requested_gripper - previous_command[6]
    )
    gripper = previous_command[6] + np.clip(
        blended_gripper - previous_command[6],
        -args.max_gripper_step,
        args.max_gripper_step,
    )
    safe = np.concatenate((target_pose, [gripper]))
    return safe, {
        "raw_delta": raw.tolist(),
        "train_clipped_delta": train_clipped.tolist(),
        "applied_delta": delta.tolist(),
        "unclipped_target_pose": unclipped_target_pose.tolist(),
        "safe_eef_target": safe.tolist(),
    }


class JsonlLogger:
    def __init__(self, directory: Path):
        directory = directory.expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H-%M-%S")
        self.path = directory / f"piper_dp_{stamp}.jsonl"
        self.handle = self.path.open("a", encoding="utf-8")

    def write(self, event: dict[str, Any]) -> None:
        event = {"time": time.time(), **event}
        self.handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def hardware_run(args: argparse.Namespace, model: RealPiperDP) -> int:
    if args.execute and model.device.type == "cpu" and not args.allow_cpu_execute:
        raise RuntimeError(
            "real execution on CPU is refused because DP inference can stall the control loop. "
            "Fix CUDA first; --allow-cpu-execute is available only for deliberate testing."
        )

    # Importing these modules is intentionally delayed until after the model/checkpoint
    # has passed validation, so a model error cannot partially initialize hardware.
    import cv2
    from pyAgxArm import PiperFW
    from example.teleop.piper_master_slave_collect import (
        D455Camera,
        connect_arm,
        select_camera_serials,
    )

    firmware_choices = {
        "default": PiperFW.DEFAULT,
        "v183": PiperFW.V183,
        "v188": PiperFW.V188,
        "v189": PiperFW.V189,
    }
    firmware = firmware_choices.get(str(args.firmware).lower())
    if firmware is None:
        raise RuntimeError(f"unsupported firmware {args.firmware!r}")

    cameras: dict[str, Any] = {}
    logger: JsonlLogger | None = None
    arm = None
    try:
        wrist_serial, third_serial, available = select_camera_serials(
            args.wrist_camera_serial, args.third_camera_serial
        )
        print(f"RealSense serials: {available}")
        cameras["cam_wrist"] = D455Camera(
            wrist_serial,
            args.camera_width,
            args.camera_height,
            args.camera_fps,
            save_depth=False,
        )
        cameras["cam_third"] = D455Camera(
            third_serial,
            args.camera_width,
            args.camera_height,
            args.camera_fps,
            save_depth=False,
        )
        print(f"Connecting follower on {args.can} (execute={args.execute})")
        arm = connect_arm(args.can, firmware)
        gripper = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
        if args.execute:
            enable_follower(arm)

        def capture() -> dict[str, np.ndarray]:
            frames = {name: camera.get()[0] for name, camera in cameras.items()}
            feedback = read_robot_feedback(arm, gripper)
            agent_pos = (
                feedback["eef_state"]
                if model.action_mode.startswith("eef-delta")
                else feedback["qpos"]
            )
            if args.show_cameras:
                # RealSense was configured as rgb8; convert only for OpenCV display.
                shown = np.hstack(
                    [cv2.cvtColor(frames[name], cv2.COLOR_RGB2BGR) for name in ("cam_wrist", "cam_third")]
                )
                cv2.imshow("Piper DP: wrist | third", shown)
                cv2.waitKey(1)
            return make_observation(
                frames["cam_third"], frames["cam_wrist"], agent_pos, model
            )

        history: deque[dict[str, np.ndarray]] = deque(maxlen=model.n_obs_steps)
        for _ in range(model.n_obs_steps):
            history.append(capture())
        current = history[-1]["agent_pos"].astype(np.float64)
        current_label = (
            "current eef+gripper"
            if model.action_mode.startswith("eef-delta")
            else "current qpos"
        )
        print(f"{current_label}:", np.round(current, 5))
        check_state_distribution(current, model)

        actions, inference_time = model.predict(list(history))
        print(f"first inference: {inference_time:.3f}s, output={actions.shape}")
        print("first raw action:", np.round(actions[0], 5))
        if inference_time > args.max_inference_seconds:
            raise RuntimeError(
                f"inference took {inference_time:.3f}s > watchdog "
                f"{args.max_inference_seconds:.3f}s; reduce --num-inference-steps or fix CUDA"
            )

        if model.action_mode.startswith("eef-delta"):
            first_safe, _ = sanitize_eef_delta(actions[0], current, model, args)
            print("first bounded EEF target:", np.round(first_safe, 5))
        else:
            first_target = np.clip(actions[0], model.action_min, model.action_max)
            initial_jump = float(np.max(np.abs(first_target[:6] - current[:6])))
            if initial_jump > args.max_initial_jump:
                raise RuntimeError(
                    f"first predicted joint jump {initial_jump:.3f} rad exceeds "
                    f"--max-initial-jump={args.max_initial_jump:.3f}. The robot/cameras are likely "
                    "not at the demonstrated initial condition. No commands were sent."
                )

        if not args.execute:
            for cycle in range(1, args.dry_run_cycles):
                history.append(capture())
                actions, inference_time = model.predict(list(history))
                print(
                    f"dry-run {cycle+1}/{args.dry_run_cycles}: {inference_time:.3f}s "
                    f"first={np.round(actions[0], 5)}"
                )
            print("DRY RUN PASS: cameras, feedback and model worked; zero commands were sent.")
            return 0

        if not args.yes:
            answer = input(
                "Workspace clear, physical E-stop reachable. Type RUN to start bounded motion: "
            )
            if answer.strip() != "RUN":
                print("Not armed; zero commands were sent.")
                return 0

        action_steps = args.action_steps or model.n_action_steps
        if action_steps > actions.shape[0]:
            raise RuntimeError(
                f"--action-steps={action_steps} exceeds predicted chunk {actions.shape[0]}"
            )
        logger = JsonlLogger(args.log_dir)
        logger.write(
            {
                "event": "start",
                "checkpoint": str(args.checkpoint.resolve()),
                "device": str(model.device),
                "action_mode": model.action_mode,
                "diffusion_steps": int(model.policy.num_inference_steps),
                "initial_agent_pos": current.tolist(),
            }
        )
        print(f"EXECUTING for at most {args.max_seconds:.1f}s; Ctrl-C stops new commands.")
        started = time.monotonic()
        previous_command = current.copy()
        chunk_index = 0
        while time.monotonic() - started < args.max_seconds:
            if chunk_index > 0:
                actions, inference_time = model.predict(list(history))
                if inference_time > args.max_inference_seconds:
                    raise RuntimeError(
                        f"inference watchdog: {inference_time:.3f}s > "
                        f"{args.max_inference_seconds:.3f}s"
                    )
            logger.write(
                {
                    "event": "prediction",
                    "chunk": chunk_index,
                    "inference_seconds": inference_time,
                    "actions": actions.tolist(),
                }
            )

            chunk_origin = previous_command.copy()
            blend_steps = min(args.chunk_blend_steps, action_steps)
            for action_index, raw in enumerate(actions[:action_steps]):
                loop_started = time.monotonic()
                feedback = read_robot_feedback(arm, gripper)
                if model.action_mode.startswith("eef-delta"):
                    position_error, rotation_error = eef_tracking_errors(
                        feedback["eef_state"][:6], previous_command[:6]
                    )
                    if (
                        position_error > args.max_eef_position_error
                        or rotation_error > args.max_eef_rotation_error
                    ):
                        raise RuntimeError(
                            "EEF tracking error exceeds limit: "
                            f"position={position_error:.3f}m/"
                            f"{args.max_eef_position_error:.3f}m, "
                            f"rotation={rotation_error:.3f}rad/"
                            f"{args.max_eef_rotation_error:.3f}rad; stopping new commands"
                        )
                    blend_alpha = (
                        float(action_index + 1) / float(blend_steps)
                        if blend_steps and action_index < blend_steps
                        else 1.0
                    )
                    # Training labels are follower-to-leader deltas at each
                    # timestep, so compose each predicted delta with the live
                    # follower pose. Keep the previous commanded gripper only
                    # for its independent rate limiter.
                    delta_base = np.concatenate(
                        (feedback["eef_state"][:6], [previous_command[6]])
                    )
                    command, details = sanitize_eef_delta(
                        raw, delta_base, model, args, blend_alpha=blend_alpha
                    )
                    details["chunk_blend_alpha"] = blend_alpha
                    details["eef_position_tracking_error"] = position_error
                    details["eef_rotation_tracking_error"] = rotation_error
                    arm.move_p(command[:6].tolist())
                else:
                    joint_feedback = feedback["qpos"]
                    tracking_error = float(
                        np.max(np.abs(joint_feedback[:6] - previous_command[:6]))
                    )
                    if tracking_error > args.max_tracking_error:
                        raise RuntimeError(
                            f"tracking error {tracking_error:.3f} rad exceeds "
                            f"{args.max_tracking_error:.3f}; stopping new commands"
                        )
                    if blend_steps and action_index < blend_steps:
                        blend_alpha = float(action_index + 1) / float(blend_steps)
                        execution_target = chunk_origin + blend_alpha * (
                            raw - chunk_origin
                        )
                    else:
                        blend_alpha = 1.0
                        execution_target = raw
                    command, details = sanitize_action(
                        raw,
                        previous_command,
                        model,
                        args,
                        execution_target=execution_target,
                    )
                    details["chunk_blend_alpha"] = blend_alpha
                    details["tracking_error"] = tracking_error
                    arm.move_js(command[:6].tolist())
                gripper.move_gripper_m(
                    value=float(command[6]), force=float(args.gripper_force)
                )
                previous_command = command
                history.append(capture())
                logger.write(
                    {
                        "event": "command",
                        "chunk": chunk_index,
                        "feedback_qpos": feedback["qpos"].tolist(),
                        "feedback_eef_state": feedback["eef_state"].tolist(),
                        **details,
                    }
                )
                remaining = 1.0 / args.rate - (time.monotonic() - loop_started)
                if remaining > 0:
                    time.sleep(remaining)
                if time.monotonic() - started >= args.max_seconds:
                    break
            chunk_index += 1
        print("Time limit reached; no further commands will be sent.")
        return 0
    except KeyboardInterrupt:
        print("\nStopped by Ctrl-C; no further commands will be sent.")
        return 130
    finally:
        if logger is not None:
            logger.write({"event": "stop"})
            print(f"deployment log: {logger.path}")
            logger.close()
        for camera in cameras.values():
            try:
                camera.stop()
            except Exception:
                pass
        if args.show_cameras:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if arm is not None and args.execute:
            print(
                "Piper remains enabled and holds its last target. Use the physical E-stop "
                "if power must be removed; automatic disable can make the arm fall."
            )


def main() -> int:
    args = parse_args()
    model = RealPiperDP(
        args.checkpoint,
        args.device,
        args.num_inference_steps,
        weights=args.weights,
        action_mode=args.action_mode,
    )
    if args.offline_hdf5 is not None:
        return offline_validate(args, model)
    return hardware_run(args, model)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

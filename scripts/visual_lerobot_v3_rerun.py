#!/usr/bin/env python3
"""Visualize one local LeRobot v3 Piper episode in Rerun.

The collector stores many episodes in the same Parquet and in one long MP4 per
camera.  This script uses the episode metadata to select the correct Parquet
rows and the correct time range from both videos.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


FOLLOWER_STATE_NAMES = [
    "joint_1_rad",
    "joint_2_rad",
    "joint_3_rad",
    "joint_4_rad",
    "joint_5_rad",
    "joint_6_rad",
    "gripper_m",
]
EEF_NAMES = ["x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad"]
DELTA_ACTION_NAMES = [
    "delta_x_m",
    "delta_y_m",
    "delta_z_m",
    "rotvec_x_rad",
    "rotvec_y_rad",
    "rotvec_z_rad",
    "gripper_m",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize a Piper LeRobot v3 dataset episode with Rerun"
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="dataset session root containing meta/info.json",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=0,
        help="zero-based episode index to show (default: 0)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list available episodes and exit",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="save a self-contained .rrd instead of spawning the viewer",
    )
    return parser.parse_args()


def resolve_dataset_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_file() and path.name == "info.json" and path.parent.name == "meta":
        return path.parent.parent
    if (path / "meta" / "info.json").is_file():
        return path
    if path.is_dir():
        candidates = sorted(
            info.parent.parent for info in path.glob("*/meta/info.json")
        )
        if len(candidates) == 1:
            print(f"Using dataset session: {candidates[0]}")
            return candidates[0]
        if len(candidates) > 1:
            shown = "\n".join(f"  {candidate}" for candidate in candidates)
            raise RuntimeError(
                "The supplied directory contains multiple dataset sessions. "
                f"Pass one of these session directories:\n{shown}"
            )
    raise FileNotFoundError(f"not a LeRobot v3 dataset root: {path}")


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def read_episode_rows(root: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required; activate the control_your_robot environment"
        ) from exc

    paths = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"episode metadata not found below {root}")
    tables = [pq.read_table(path) for path in paths]
    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    rows = table.to_pylist()
    rows.sort(key=lambda row: int(row["episode_index"]))
    return rows


def format_data_path(info: dict[str, Any], episode: dict[str, Any]) -> Path:
    relative = info["data_path"].format(
        chunk_index=int(episode["data/chunk_index"]),
        file_index=int(episode["data/file_index"]),
    )
    return Path(relative)


def format_video_path(
    info: dict[str, Any], episode: dict[str, Any], video_key: str
) -> Path:
    relative = info["video_path"].format(
        video_key=video_key,
        chunk_index=int(episode[f"videos/{video_key}/chunk_index"]),
        file_index=int(episode[f"videos/{video_key}/file_index"]),
    )
    return Path(relative)


def load_episode_data(
    root: Path, info: dict[str, Any], episode: dict[str, Any]
) -> dict[str, np.ndarray]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required; activate the control_your_robot environment"
        ) from exc

    episode_index = int(episode["episode_index"])
    data_path = root / format_data_path(info, episode)
    if not data_path.is_file():
        raise FileNotFoundError(f"episode data file is missing: {data_path}")
    table = pq.read_table(
        data_path,
        filters=[("episode_index", "=", episode_index)],
    )
    if table.num_rows == 0:
        raise RuntimeError(f"episode {episode_index} has no rows in {data_path}")

    required = (
        "observation.state",
        "observation.eef_pose",
        "observation.leader_state",
        "observation.leader_eef_pose",
        "action",
        "action.joint_absolute",
        "timestamp.action_ns",
        "timestamp.state_ns",
        "timestamp.cam_wrist_ns",
        "timestamp.cam_third_ns",
        "timestamp",
        "frame_index",
    )
    missing = [name for name in required if name not in table.column_names]
    if missing:
        raise RuntimeError(f"episode data is missing columns: {missing}")

    data: dict[str, np.ndarray] = {}
    vector_columns = set(required[:6])
    for name in required:
        values = table[name].to_pylist()
        dtype = np.float64 if name in vector_columns or name == "timestamp" else np.int64
        data[name] = np.asarray(values, dtype=dtype)

    optional_vector_columns = ("observation.eef_pose_sdk",)
    for name in optional_vector_columns:
        if name in table.column_names:
            data[name] = np.asarray(table[name].to_pylist(), dtype=np.float64)

    order = np.argsort(data["frame_index"], kind="stable")
    data = {name: values[order] for name, values in data.items()}
    expected = int(episode["length"])
    if len(order) != expected:
        raise RuntimeError(
            f"episode metadata says {expected} frames, Parquet contains {len(order)}"
        )
    return data


def list_episodes(rows: list[dict[str, Any]]) -> None:
    print(f"Available episodes: {len(rows)}")
    for row in rows:
        tasks = ", ".join(row.get("tasks") or [])
        print(
            f"  episode {int(row['episode_index']):3d}: "
            f"frames={int(row['length']):5d}, task={tasks!r}"
        )


def log_vector(rr, path: str, values: np.ndarray, names: list[str]) -> None:
    if len(values) != len(names):
        raise RuntimeError(
            f"cannot log {path}: vector length {len(values)} != {len(names)}"
        )
    for name, value in zip(names, values, strict=True):
        rr.log(f"{path}/{name}", rr.Scalars(float(value)))


def send_blueprint(rr, rrb) -> None:
    cameras = rrb.Horizontal(
        rrb.Spatial2DView(origin="cameras/wrist", name="Wrist D455"),
        rrb.Spatial2DView(origin="cameras/third", name="Third-person D455"),
        column_shares=[1, 1],
        name="RGB cameras",
    )
    plots = rrb.Tabs(
        rrb.TimeSeriesView(origin="robot/action/eef_delta", name="EEF delta action"),
        rrb.TimeSeriesView(origin="robot/follower/eef", name="Follower EEF"),
        rrb.TimeSeriesView(origin="robot/follower/state", name="Follower joints"),
        rrb.TimeSeriesView(origin="robot/leader/state", name="Leader joints/action"),
        rrb.TimeSeriesView(origin="timing", name="Sensor timing"),
        name="Signals",
    )
    rr.send_blueprint(
        rrb.Blueprint(
            rrb.Vertical(
                cameras,
                rrb.Horizontal(
                    rrb.Spatial3DView(origin="world", name="EEF trajectories"),
                    plots,
                    column_shares=[1, 2],
                ),
                row_shares=[2, 1],
            ),
            rrb.TimePanel(
                expanded=True,
                timeline="episode_time",
                playback_speed=1.0,
                fps=30.0,
            ),
        )
    )


def visualize(
    root: Path,
    info: dict[str, Any],
    episode: dict[str, Any],
    data: dict[str, np.ndarray],
    save_path: Path | None,
) -> None:
    try:
        import rerun as rr
        import rerun.blueprint as rrb
        from scipy.spatial.transform import Rotation
    except ImportError as exc:
        raise RuntimeError(
            "rerun-sdk and scipy are required; activate control_your_robot"
        ) from exc

    episode_index = int(episode["episode_index"])
    app_id = f"piper_lerobot_v3/{root.name}/episode_{episode_index:06d}"
    if save_path is None:
        rr.init(app_id, spawn=True)
    else:
        save_path = save_path.expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        rr.init(app_id, spawn=False)
        rr.save(save_path)
    send_blueprint(rr, rrb)

    video_keys = {
        "wrist": "observation.images.wrist",
        "third": "observation.images.third",
    }
    video_starts: dict[str, float] = {}
    for camera_name, video_key in video_keys.items():
        path = root / format_video_path(info, episode, video_key)
        if not path.is_file():
            raise FileNotFoundError(f"{camera_name} video is missing: {path}")
        asset_path = f"video_assets/{camera_name}"
        rr.log(asset_path, rr.AssetVideo(path=path), static=True)
        video_starts[camera_name] = float(
            episode[f"videos/{video_key}/from_timestamp"]
        )

    follower_eef = data["observation.eef_pose"]
    leader_eef = data["observation.leader_eef_pose"]
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "world/follower_trajectory",
        rr.LineStrips3D([follower_eef[:, :3]], colors=[40, 210, 80]),
        static=True,
    )
    rr.log(
        "world/leader_trajectory",
        rr.LineStrips3D([leader_eef[:, :3]], colors=[255, 145, 30]),
        static=True,
    )

    count = len(data["frame_index"])
    print(f"Logging episode {episode_index}: {count} frames")
    for row in range(count):
        frame_index = int(data["frame_index"][row])
        timestamp = float(data["timestamp"][row])
        rr.set_time("frame", sequence=frame_index)
        rr.set_time("episode_time", duration=timestamp)

        for camera_name in video_keys:
            rr.log(
                f"cameras/{camera_name}",
                rr.VideoFrameReference(
                    seconds=video_starts[camera_name] + timestamp,
                    video_reference=f"video_assets/{camera_name}",
                ),
            )

        follower_state = data["observation.state"][row]
        leader_state = data["observation.leader_state"][row]
        follower_pose = follower_eef[row]
        leader_pose = leader_eef[row]
        log_vector(rr, "robot/follower/state", follower_state, FOLLOWER_STATE_NAMES)
        log_vector(rr, "robot/leader/state", leader_state, FOLLOWER_STATE_NAMES)
        log_vector(rr, "robot/follower/eef", follower_pose, EEF_NAMES)
        if "observation.eef_pose_sdk" in data:
            log_vector(
                rr,
                "robot/follower/eef_sdk_diagnostic",
                data["observation.eef_pose_sdk"][row],
                EEF_NAMES,
            )
        log_vector(rr, "robot/leader/eef", leader_pose, EEF_NAMES)
        log_vector(rr, "robot/action/eef_delta", data["action"][row], DELTA_ACTION_NAMES)
        log_vector(
            rr,
            "robot/action/joint_absolute",
            data["action.joint_absolute"][row],
            FOLLOWER_STATE_NAMES,
        )

        follower_quat = Rotation.from_euler("xyz", follower_pose[3:]).as_quat()
        leader_quat = Rotation.from_euler("xyz", leader_pose[3:]).as_quat()
        rr.log(
            "world/follower_eef",
            rr.Transform3D(
                translation=follower_pose[:3],
                quaternion=rr.Quaternion(xyzw=follower_quat),
                axis_length=0.04,
            ),
        )
        rr.log(
            "world/leader_eef",
            rr.Transform3D(
                translation=leader_pose[:3],
                quaternion=rr.Quaternion(xyzw=leader_quat),
                axis_length=0.04,
            ),
        )

        state_ns = int(data["timestamp.state_ns"][row])
        rr.log(
            "timing/state_minus_action_ms",
            rr.Scalars((state_ns - int(data["timestamp.action_ns"][row])) / 1e6),
        )
        rr.log(
            "timing/state_minus_wrist_ms",
            rr.Scalars((state_ns - int(data["timestamp.cam_wrist_ns"][row])) / 1e6),
        )
        rr.log(
            "timing/state_minus_third_ms",
            rr.Scalars((state_ns - int(data["timestamp.cam_third_ns"][row])) / 1e6),
        )

    if save_path is None:
        print("Rerun viewer opened. Use the episode_time timeline to play the episode.")
    else:
        # Rerun 0.26 closes and flushes file sinks through disconnect().
        rr.disconnect()
        print(f"Saved Rerun recording: {save_path}")


def main() -> int:
    args = parse_args()
    try:
        root = resolve_dataset_root(args.dataset)
        info = read_json(root / "meta" / "info.json")
        if info.get("codebase_version") != "v3.0":
            raise RuntimeError(
                f"expected LeRobot v3.0, got {info.get('codebase_version')!r}"
            )
        episodes = read_episode_rows(root)
        if args.list:
            list_episodes(episodes)
            return 0
        matches = [
            row for row in episodes if int(row["episode_index"]) == args.episode
        ]
        if not matches:
            available = [int(row["episode_index"]) for row in episodes]
            raise ValueError(
                f"episode {args.episode} does not exist; available={available}"
            )
        episode = matches[0]
        data = load_episode_data(root, info, episode)
        visualize(root, info, episode, data, args.save)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

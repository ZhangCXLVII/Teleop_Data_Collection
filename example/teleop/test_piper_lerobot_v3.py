#!/usr/bin/env python3
"""Hardware-free smoke test for the Piper LeRobot v3 writer."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np

from piper_master_slave_collect import (
    PiperCanonicalKinematics,
    dataset_features,
    relative_eef_action,
    validate_canonical_eef_pair,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    os.environ.setdefault("HF_HOME", "/tmp/hf_piper_lerobot_v3_test")
    fk = PiperCanonicalKinematics()
    zero_pose = fk.pose(np.zeros(6, dtype=np.float32))
    assert zero_pose.shape == (6,)
    zero_action = relative_eef_action(zero_pose, zero_pose, 0.0)
    validate_canonical_eef_pair(np.zeros(6), np.zeros(6), zero_action)
    inconsistent_action = zero_action.copy()
    inconsistent_action[2] = 0.09
    try:
        validate_canonical_eef_pair(
            np.zeros(6), np.zeros(6), inconsistent_action
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("EEF consistency guard accepted a known frame mismatch")

    with tempfile.TemporaryDirectory(prefix="piper_v3_test_", dir="/tmp") as tmp:
        # LeRobot intentionally refuses to create over an existing directory.
        root = Path(tmp) / "dataset"
        dataset = LeRobotDataset.create(
            repo_id="local/piper-v3-test",
            fps=5,
            features=dataset_features(64, 48),
            root=root,
            robot_type="piper_master_slave",
            use_videos=True,
            video_backend="pyav",
            batch_encoding_size=1,
            vcodec="libsvtav1",
            streaming_encoding=True,
            encoder_queue_maxsize=30,
            encoder_threads=1,
        )
        dataset.meta.update_chunk_settings(
            video_files_size_in_mb=100_000, data_files_size_in_mb=100_000
        )
        for episode in range(2):
            for frame in range(5):
                image = np.full((48, 64, 3), episode * 80 + frame, dtype=np.uint8)
                state = np.arange(7, dtype=np.float32) + episode
                pose = np.arange(6, dtype=np.float32) * 0.01
                dataset.add_frame(
                    {
                        "observation.state": state,
                        "observation.eef_pose": pose,
                        "observation.eef_pose_sdk": pose,
                        "observation.leader_state": state,
                        "observation.leader_eef_pose": pose,
                        "action": relative_eef_action(pose, pose, float(state[6])),
                        "action.joint_absolute": state,
                        "timestamp.action_ns": np.asarray([frame], dtype=np.int64),
                        "timestamp.state_ns": np.asarray([frame], dtype=np.int64),
                        "timestamp.cam_wrist_ns": np.asarray([frame], dtype=np.int64),
                        "timestamp.cam_third_ns": np.asarray([frame], dtype=np.int64),
                        "observation.images.wrist": image,
                        "observation.images.third": image,
                        "task": "writer smoke test",
                    }
                )
            dataset.save_episode()
        dataset.finalize()

        reopened = LeRobotDataset(
            "local/piper-v3-test", root=root, video_backend="pyav"
        )
        videos = list((root / "videos").rglob("*.mp4"))
        data_files = list((root / "data").rglob("*.parquet"))
        assert reopened.num_episodes == 2
        assert reopened.num_frames == 10
        assert len(videos) == 2, videos  # one shared MP4 for each of two cameras
        assert len(data_files) == 1, data_files  # both episodes share one Parquet
        print("PASS: 2 episodes -> 1 Parquet + 1 MP4 per camera (10 frames)")


if __name__ == "__main__":
    main()

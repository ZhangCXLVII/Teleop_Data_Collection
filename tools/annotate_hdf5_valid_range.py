#!/usr/bin/env python3
"""Interactively mark the valid frame range of each robot HDF5 episode.

The annotation is written beside the source file as ``*.valid_range.json``.
Source HDF5 files are opened read-only and are never modified by this script.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np


WINDOW_NAME = "Piper valid-range annotator"
CAMERA_PATHS = (
    "observations/images/cam_wrist_color",
    "observations/images/cam_third_color",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="逐条查看双相机视频并保存有效帧范围 JSON（不会修改原始 HDF5）"
    )
    parser.add_argument("dataset_root", type=Path, help="包含各条 HDF5 的数据根目录")
    parser.add_argument("--episode", type=int, default=0, help="从第几条开始，默认 0")
    parser.add_argument(
        "--display-height", type=int, default=480, help="每路相机显示高度，默认 480"
    )
    parser.add_argument(
        "--play-fps", type=float, default=30.0, help="播放速度，默认 30 FPS"
    )
    return parser.parse_args()


def annotation_path(hdf5_path: Path) -> Path:
    return hdf5_path.with_suffix(".valid_range.json")


def discover_episodes(root: Path) -> list[Path]:
    files = sorted({*root.rglob("*.hdf5"), *root.rglob("*.h5")})
    if not files:
        raise RuntimeError(f"在 {root} 中没有找到 .hdf5/.h5 文件")
    return files


def frame_count(h5: h5py.File) -> int:
    if "action" in h5 and h5["action"].ndim >= 1:
        return int(h5["action"].shape[0])
    for path in CAMERA_PATHS:
        if path in h5:
            return int(h5[path].shape[0])
    raise RuntimeError("文件中既没有 action，也没有已知的相机数据集")


def validate_episode(h5: h5py.File, count: int) -> None:
    required = ("action", "observations/qpos")
    for path in required:
        if path not in h5:
            raise RuntimeError(f"缺少数据集 {path}")
        if h5[path].shape[0] != count:
            raise RuntimeError(
                f"{path} 帧数为 {h5[path].shape[0]}，但 action 帧数为 {count}"
            )
    if not any(path in h5 for path in CAMERA_PATHS):
        raise RuntimeError("没有找到 cam_wrist_color 或 cam_third_color")


def load_annotation(path: Path, count: int) -> tuple[int, int]:
    json_path = annotation_path(path)
    if not json_path.exists():
        return 0, count
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        start = int(data["valid_start"])
        end = int(data["valid_end"])
        if data.get("range_semantics") != "[valid_start, valid_end)":
            raise ValueError("range_semantics 不匹配")
        if not 0 <= start < end <= count:
            raise ValueError(f"范围 [{start}, {end}) 超出 0..{count}")
        return start, end
    except Exception as exc:
        raise RuntimeError(f"无法读取标注 {json_path}: {exc}") from exc


def save_annotation(
    hdf5_path: Path,
    root: Path,
    count: int,
    start: int,
    end: int,
) -> Path:
    if not 0 <= start < end <= count:
        raise ValueError(f"无效范围 [{start}, {end})，总帧数为 {count}")
    stat = hdf5_path.stat()
    payload: dict[str, Any] = {
        "annotation_version": 1,
        "source_hdf5": str(hdf5_path.resolve()),
        "source_relative_path": str(hdf5_path.relative_to(root)),
        "source_size_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "total_frames": count,
        "valid_start": start,
        "valid_end": end,
        "range_semantics": "[valid_start, valid_end)",
        "valid_length": end - start,
        "discard_head_frames": start,
        "discard_tail_frames": count - end,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    output = annotation_path(hdf5_path)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output)
    return output


def read_rgb_frame(dataset: h5py.Dataset, index: int) -> np.ndarray:
    frame = np.asarray(dataset[index])
    if frame.ndim == 1:
        decoded = cv2.imdecode(frame.astype(np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError(f"无法解码压缩图像，frame={index}")
        return decoded
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise RuntimeError(f"不支持的图像 shape: {frame.shape}")
    # This dataset was recorded as RealSense rgb8. OpenCV displays BGR.
    code = cv2.COLOR_RGBA2BGR if frame.shape[2] == 4 else cv2.COLOR_RGB2BGR
    return cv2.cvtColor(frame, code)


def placeholder(text: str, height: int, width: int = 640) -> np.ndarray:
    image = np.full((height, width, 3), 30, dtype=np.uint8)
    cv2.putText(
        image,
        text,
        (25, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    return image


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    width = max(1, int(round(image.shape[1] * height / image.shape[0])))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def add_camera_label(image: np.ndarray, label: str) -> None:
    cv2.rectangle(image, (0, 0), (230, 38), (0, 0, 0), -1)
    cv2.putText(
        image,
        label,
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def compose_view(
    h5: h5py.File,
    path: Path,
    episode_index: int,
    episode_total: int,
    index: int,
    count: int,
    start: int,
    end: int,
    height: int,
    playing: bool,
    dirty: bool,
) -> np.ndarray:
    frames: list[np.ndarray] = []
    for dataset_path, label in zip(CAMERA_PATHS, ("wrist / cam_wrist", "third / cam_third")):
        if dataset_path in h5 and index < h5[dataset_path].shape[0]:
            image = resize_to_height(read_rgb_frame(h5[dataset_path], index), height)
        else:
            image = placeholder("camera missing", height)
        add_camera_label(image, label)
        frames.append(image)
    view = cv2.hconcat(frames)

    panel_height = 150
    panel = np.full((panel_height, view.shape[1], 3), 22, dtype=np.uint8)
    marker = " *unsaved" if dirty else ""
    mode = "PLAY" if playing else "PAUSE"
    lines = (
        f"episode {episode_index + 1}/{episode_total}: {path.parent.name}/{path.name}{marker}",
        f"frame {index}/{count - 1}    valid [{start}, {end})    length={end-start}    tail removed={count-end}    {mode}",
        "LEFT/RIGHT: 1   J/L: 10   U/O: 100   SPACE: play/pause",
        "[: set START   ]: set END after current frame   R: reset   S: save   N: save+next   P: previous   Q: quit",
    )
    for row, line in enumerate(lines):
        color = (80, 210, 255) if row == 1 else (230, 230, 230)
        cv2.putText(
            panel,
            line,
            (12, 28 + row * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            1,
            cv2.LINE_AA,
        )

    # Compact timeline: green is retained, red is discarded, white is current frame.
    x0, x1, y0, y1 = 12, view.shape[1] - 12, panel_height - 17, panel_height - 7
    cv2.rectangle(panel, (x0, y0), (x1, y1), (50, 50, 170), -1)
    sx = x0 + int((x1 - x0) * start / count)
    ex = x0 + int((x1 - x0) * end / count)
    cx = x0 + int((x1 - x0) * index / max(1, count - 1))
    cv2.rectangle(panel, (sx, y0), (ex, y1), (60, 180, 60), -1)
    cv2.line(panel, (cx, y0 - 3), (cx, y1 + 3), (255, 255, 255), 2)
    return cv2.vconcat((view, panel))


def main() -> int:
    args = parse_args()
    root = args.dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"数据目录不存在: {root}")
    episodes = discover_episodes(root)
    episode_index = min(max(args.episode, 0), len(episodes) - 1)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, args.display_height + 150)
    trackbar_created = False

    while 0 <= episode_index < len(episodes):
        path = episodes[episode_index]
        with h5py.File(path, "r") as h5:
            count = frame_count(h5)
            validate_episode(h5, count)
            start, end = load_annotation(path, count)
            index = min(max(start, 0), count - 1)
            playing = False
            dirty = False
            if not trackbar_created:
                cv2.createTrackbar("frame", WINDOW_NAME, index, count - 1, lambda _: None)
                trackbar_created = True
            else:
                cv2.setTrackbarMax("frame", WINDOW_NAME, count - 1)
                cv2.setTrackbarPos("frame", WINDOW_NAME, index)
            action = "stay"
            while True:
                seek_position = cv2.getTrackbarPos("frame", WINDOW_NAME)
                if seek_position != index:
                    index = min(max(seek_position, 0), count - 1)
                view = compose_view(
                    h5,
                    path,
                    episode_index,
                    len(episodes),
                    index,
                    count,
                    start,
                    end,
                    args.display_height,
                    playing,
                    dirty,
                )
                cv2.imshow(WINDOW_NAME, view)
                delay_ms = max(1, int(round(1000 / args.play_fps))) if playing else 0
                key = cv2.waitKeyEx(delay_ms)

                if playing and key == -1:
                    if index < count - 1:
                        index += 1
                        cv2.setTrackbarPos("frame", WINDOW_NAME, index)
                    else:
                        playing = False
                    continue

                # Windows and Linux/X11 arrow key codes returned by waitKeyEx.
                if key in (2424832, 65361):
                    index = max(0, index - 1)
                elif key in (2555904, 65363):
                    index = min(count - 1, index + 1)
                elif key in (ord("j"), ord("J")):
                    index = max(0, index - 10)
                elif key in (ord("l"), ord("L")):
                    index = min(count - 1, index + 10)
                elif key in (ord("u"), ord("U")):
                    index = max(0, index - 100)
                elif key in (ord("o"), ord("O")):
                    index = min(count - 1, index + 100)
                elif key == ord(" "):
                    playing = not playing
                elif key == ord("["):
                    if index < end:
                        start = index
                        dirty = True
                    else:
                        print("START 必须小于 END")
                elif key == ord("]"):
                    candidate = index + 1
                    if candidate > start:
                        end = candidate
                        dirty = True
                    else:
                        print("END 必须大于 START")
                elif key in (ord("r"), ord("R")):
                    start, end, dirty = 0, count, True
                elif key in (ord("s"), ord("S")):
                    saved = save_annotation(path, root, count, start, end)
                    dirty = False
                    print(f"Saved: {saved}  valid=[{start}, {end})")
                elif key in (ord("n"), ord("N")):
                    saved = save_annotation(path, root, count, start, end)
                    print(f"Saved: {saved}  valid=[{start}, {end})")
                    action = "next"
                    break
                elif key in (ord("p"), ord("P")):
                    if dirty:
                        print("当前修改未保存；按 S 保存，或再次按 P 放弃并返回上一条")
                        dirty = False
                    else:
                        action = "previous"
                        break
                elif key in (ord("q"), ord("Q"), 27):
                    if dirty:
                        print("当前修改未保存；按 S 保存，或再次按 Q 退出")
                        dirty = False
                    else:
                        action = "quit"
                        break

                cv2.setTrackbarPos("frame", WINDOW_NAME, index)

        if action == "next":
            episode_index += 1
        elif action == "previous":
            episode_index = max(0, episode_index - 1)
        elif action == "quit":
            break

    cv2.destroyAllWindows()
    print("Annotation session finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

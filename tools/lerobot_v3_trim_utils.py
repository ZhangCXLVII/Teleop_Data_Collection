#!/usr/bin/env python3
"""Shared validation helpers for LeRobot v3 valid-range tools."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


ANNOTATION_VERSION = 1
RANGE_SEMANTICS = "[valid_start, valid_end)"


def resolve_dataset_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_file() and path.name == "info.json" and path.parent.name == "meta":
        path = path.parent.parent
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
                "目录中有多个 LeRobot v3 session，请指定其中一个：\n" + shown
            )
    raise FileNotFoundError(f"不是 LeRobot v3 数据集目录: {path}")


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def read_episode_rows(root: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("需要 pyarrow，请激活 control_your_robot 环境") from exc

    paths = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"找不到 episode metadata: {root}")
    tables = [pq.read_table(path) for path in paths]
    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    rows = table.to_pylist()
    rows.sort(key=lambda row: int(row["episode_index"]))
    return rows


def default_annotation_path(root: Path) -> Path:
    return root / "meta" / "valid_ranges.json"


def new_annotation_document(
    root: Path, info: dict[str, Any], episodes: list[dict[str, Any]]
) -> dict[str, Any]:
    info_path = root / "meta" / "info.json"
    stat = info_path.stat()
    return {
        "annotation_version": ANNOTATION_VERSION,
        "range_semantics": RANGE_SEMANTICS,
        "source_dataset": str(root),
        "source_info_size_bytes": stat.st_size,
        "source_info_mtime_ns": stat.st_mtime_ns,
        "source_total_episodes": int(info["total_episodes"]),
        "source_total_frames": int(info["total_frames"]),
        "episodes": {},
        "updated_at": None,
    }


def load_annotation_document(
    path: Path,
    root: Path,
    info: dict[str, Any],
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    if not path.exists():
        return new_annotation_document(root, info, episodes)
    document = read_json(path)
    if int(document.get("annotation_version", -1)) != ANNOTATION_VERSION:
        raise ValueError(f"{path}: 不支持的 annotation_version")
    if document.get("range_semantics") != RANGE_SEMANTICS:
        raise ValueError(f"{path}: range_semantics 必须是 {RANGE_SEMANTICS}")
    if int(document.get("source_total_episodes", -1)) != len(episodes):
        raise ValueError(f"{path}: episode 数量与源数据不一致")
    if int(document.get("source_total_frames", -1)) != int(info["total_frames"]):
        raise ValueError(f"{path}: 总帧数与源数据不一致")
    ranges = document.get("episodes")
    if not isinstance(ranges, dict):
        raise ValueError(f"{path}: episodes 必须是对象")
    for row in episodes:
        key = str(int(row["episode_index"]))
        if key not in ranges:
            continue
        entry = ranges[key]
        total = int(row["length"])
        start = int(entry["valid_start"])
        end = int(entry["valid_end"])
        if int(entry.get("total_frames", -1)) != total:
            raise ValueError(f"{path}: episode {key} 帧数与源数据不一致")
        if not 0 <= start < end <= total:
            raise ValueError(f"{path}: episode {key} 范围 [{start}, {end}) 无效")
    return document


def set_episode_range(
    document: dict[str, Any], episode_index: int, total: int, start: int, end: int
) -> None:
    if not 0 <= start < end <= total:
        raise ValueError(f"无效范围 [{start}, {end}) / {total}")
    document["episodes"][str(episode_index)] = {
        "total_frames": total,
        "valid_start": start,
        "valid_end": end,
        "valid_length": end - start,
        "discard_head_frames": start,
        "discard_tail_frames": total - end,
    }


def atomic_write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)

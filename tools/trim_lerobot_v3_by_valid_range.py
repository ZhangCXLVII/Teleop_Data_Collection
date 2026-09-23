#!/usr/bin/env python3
"""Trim LeRobot v3 data from valid_ranges.json, with safe resume support."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from lerobot_v3_trim_utils import (
    default_annotation_path,
    load_annotation_document,
    read_episode_rows,
    read_json,
    resolve_dataset_root,
)


AUTO_FIELDS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
RESUME_STATE_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 valid_ranges.json 重建裁剪后的 LeRobot v3；不修改源数据"
    )
    parser.add_argument("dataset", type=Path, help="源 LeRobot v3 session 目录")
    parser.add_argument(
        "--annotations", type=Path, default=None,
        help="标注 JSON；默认 <dataset>/meta/valid_ranges.json",
    )
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="输出目录；默认是源目录同级的 <name>_trimmed",
    )
    parser.add_argument(
        "--allow-missing", action="store_true",
        help="只输出已标注 episode；默认要求所有 episode 都已标注",
    )
    parser.add_argument(
        "--min-valid-frames", type=int, default=10,
        help="有效范围最少帧数；默认 10，低于此值时整次转换停止",
    )
    parser.add_argument("--dry-run", action="store_true", help="全量校验但不写入文件")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="删除并重建输出/partial（不用此参数时自动断点续传）",
    )
    parser.add_argument("--video-codec", default="libsvtav1")
    parser.add_argument("--video-crf", type=int, default=18)
    parser.add_argument("--video-gop", type=int, default=2)
    parser.add_argument("--video-preset", type=int, default=12)
    parser.add_argument("--encoder-threads", type=int, default=2)
    parser.add_argument("--encoder-queue-size", type=int, default=120)
    args = parser.parse_args()
    if args.min_valid_frames < 2:
        parser.error("--min-valid-frames 必须至少为 2")
    if not 0 <= args.video_crf <= 63:
        parser.error("--video-crf 必须在 0..63")
    if args.video_gop <= 0 or args.encoder_threads <= 0 or args.encoder_queue_size <= 0:
        parser.error("GOP、线程数和队列长度必须为正数")
    if not 0 <= args.video_preset <= 13:
        parser.error("--video-preset 必须在 0..13")
    return args


def source_features_for_writer(info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        key: {
            "dtype": feature["dtype"],
            "shape": tuple(feature["shape"]),
            "names": feature.get("names"),
        }
        for key, feature in info["features"].items()
        if key not in AUTO_FIELDS
    }


def image_tensor_to_rgb_uint8(value) -> np.ndarray:
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if np.issubdtype(array.dtype, np.floating):
        array = np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"视频帧 shape 必须是 HxWx3，实际为 {array.shape}")
    return np.ascontiguousarray(array)


def value_for_writer(value, feature: dict[str, Any]):
    if feature["dtype"] == "video":
        return image_tensor_to_rgb_uint8(value)
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    shape = tuple(feature["shape"])
    if array.shape == () and shape == (1,):
        array = array.reshape(1)
    if tuple(array.shape) != shape:
        raise ValueError(f"字段 shape {array.shape} 与 schema {shape} 不一致")
    return array


def ensure_safe_output(source: Path, output: Path) -> None:
    if output == source:
        raise ValueError("输出目录不能等于源目录")
    if source in output.parents:
        raise ValueError("输出目录不能放在源数据目录内部")
    if output in source.parents:
        raise ValueError("输出目录不能是源数据目录的父目录")


def remove_output(path: Path) -> None:
    if not path.exists():
        return
    if not path.is_dir() or path.is_symlink():
        raise ValueError(f"拒绝删除非普通目录: {path}")
    shutil.rmtree(path)


def atomic_write_plain_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def range_tuple(document: dict[str, Any], source_episode: int) -> tuple[int, int, int]:
    entry = document["episodes"][str(source_episode)]
    start = int(entry["valid_start"])
    end = int(entry["valid_end"])
    return start, end, end - start


def validate_all_ranges(
    selected: list[dict[str, Any]], document: dict[str, Any], minimum: int
) -> list[str]:
    """Scan all selected episodes and return every problem found."""
    problems: list[str] = []
    for row in selected:
        episode = int(row["episode_index"])
        total = int(row["length"])
        entry = document["episodes"][str(episode)]
        start, end, actual_length = range_tuple(document, episode)
        stored_length = entry.get("valid_length")
        stored_head = entry.get("discard_head_frames")
        stored_tail = entry.get("discard_tail_frames")
        reasons: list[str] = []
        if actual_length < minimum:
            reasons.append(f"实际有效帧 {actual_length} < {minimum}")
        if stored_length is None:
            reasons.append("缺少 valid_length")
        elif int(stored_length) != actual_length:
            reasons.append(
                f"valid_length={stored_length}，但 valid_end-valid_start={actual_length}"
            )
        if stored_length is not None and int(stored_length) < minimum:
            reasons.append(f"记录的 valid_length {stored_length} < {minimum}")
        if stored_head is None or int(stored_head) != start:
            reasons.append(f"discard_head_frames={stored_head}，应为 {start}")
        expected_tail = total - end
        if stored_tail is None or int(stored_tail) != expected_tail:
            reasons.append(f"discard_tail_frames={stored_tail}，应为 {expected_tail}")
        if reasons:
            problems.append(
                f"episode {episode}: range=[{start}, {end}), total={total}; "
                + "; ".join(reasons)
            )
    return problems


def read_committed_episode_rows(root: Path) -> list[dict[str, Any]]:
    if not list((root / "meta" / "episodes").glob("chunk-*/*.parquet")):
        return []
    return read_episode_rows(root)


def video_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "codec": args.video_codec,
        "pixel_format": "yuv420p",
        "crf": args.video_crf,
        "gop": args.video_gop,
        "preset": args.video_preset,
    }


def resume_state_payload(
    root: Path,
    annotation_path: Path,
    selected: list[dict[str, Any]],
    document: dict[str, Any],
    completed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    completed_ranges = []
    for row in selected[:completed]:
        episode = int(row["episode_index"])
        start, end, _ = range_tuple(document, episode)
        completed_ranges.append(
            {"source_episode": episode, "valid_start": start, "valid_end": end}
        )
    return {
        "resume_state_version": RESUME_STATE_VERSION,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_dataset": str(root),
        "source_annotations": str(annotation_path),
        "selected_source_episode_indices": [
            int(row["episode_index"]) for row in selected
        ],
        "completed_output_episodes": completed,
        "completed_source_ranges": completed_ranges,
        "video_encoding": video_config(args),
    }


def validate_existing_resume_state(
    state: dict[str, Any],
    root: Path,
    selected: list[dict[str, Any]],
    document: dict[str, Any],
    committed: int,
    args: argparse.Namespace,
) -> None:
    if int(state.get("resume_state_version", -1)) != RESUME_STATE_VERSION:
        raise RuntimeError("partial 的断点状态版本不受支持；请使用 --overwrite 重建")
    if state.get("source_dataset") != str(root):
        raise RuntimeError("partial 来自另一个源数据集；请换输出目录或使用 --overwrite")
    indices = [int(row["episode_index"]) for row in selected]
    if state.get("selected_source_episode_indices") != indices:
        raise RuntimeError("episode 选择与已有 partial 不一致；请使用 --overwrite 重建")
    if state.get("video_encoding") != video_config(args):
        raise RuntimeError("视频编码参数与已有 partial 不一致；请用原参数续传或 --overwrite")
    state_completed = int(state.get("completed_output_episodes", -1))
    if state_completed < 0 or state_completed > committed:
        raise RuntimeError("partial 的断点状态比已落盘 metadata 更新，无法安全恢复")
    recorded_ranges = state.get("completed_source_ranges", [])
    if len(recorded_ranges) != state_completed:
        raise RuntimeError("partial 的断点范围数量异常")
    for output_episode, recorded in enumerate(recorded_ranges):
        episode = int(selected[output_episode]["episode_index"])
        start, end, _ = range_tuple(document, episode)
        expected = {"source_episode": episode, "valid_start": start, "valid_end": end}
        if recorded != expected:
            raise RuntimeError(
                f"已完成的 source episode {episode} 标注后来被修改；"
                "不能在原 partial 上续传，请使用 --overwrite"
            )


def episode_stats_from_row(row: dict[str, Any]) -> dict[str, Any]:
    from lerobot.datasets.utils import unflatten_dict

    prefix = "stats/"
    flat = {
        key[len(prefix):]: np.asarray(value)
        for key, value in row.items()
        if key.startswith(prefix)
    }
    if not flat:
        raise RuntimeError(
            f"partial episode {row.get('episode_index')} 缺少统计信息，无法安全续传"
        )
    return unflatten_dict(flat)


def prune_uncommitted_data(
    working_root: Path, committed_rows: list[dict[str, Any]]
) -> tuple[int, int]:
    """Drop rows written after the last committed episode metadata row."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    completed = len(committed_rows)
    expected_counts = Counter(
        {int(row["episode_index"]): int(row["length"]) for row in committed_rows}
    )
    paths = sorted((working_root / "data").glob("chunk-*/*.parquet"))
    tables = [(path, pq.read_table(path)) for path in paths]
    observed_counts: Counter[int] = Counter()
    for _, table in tables:
        observed_counts.update(
            int(value)
            for value in table["episode_index"].to_pylist()
            if int(value) < completed
        )
    if observed_counts != expected_counts:
        raise RuntimeError(
            "partial 中已提交 episode 的 data 行数不完整，拒绝自动续传："
            f" expected={dict(expected_counts)}, observed={dict(observed_counts)}"
        )

    removed_rows = 0
    kept_rows = 0
    for path, table in tables:
        filtered = table.filter(pc.less(table["episode_index"], completed))
        removed_rows += len(table) - len(filtered)
        kept_rows += len(filtered)
        if len(filtered) == 0:
            path.unlink()
        elif len(filtered) != len(table):
            temporary = path.with_suffix(path.suffix + ".resume.tmp")
            pq.write_table(filtered, temporary, compression="snappy", use_dictionary=True)
            os.replace(temporary, path)
    return kept_rows, removed_rows


def repair_partial_for_resume(
    working_root: Path,
    root: Path,
    annotation_path: Path,
    selected: list[dict[str, Any]],
    document: dict[str, Any],
    args: argparse.Namespace,
) -> int:
    """Recover an interrupted partial to its durable metadata prefix."""
    committed_rows = read_committed_episode_rows(working_root)
    completed = len(committed_rows)
    if completed == 0:
        print("partial 中没有已提交 episode，将清理空 partial 后从头开始。")
        remove_output(working_root)
        return 0
    if completed > len(selected):
        raise RuntimeError("partial 的 episode 数超过当前转换计划；请使用 --overwrite")
    observed_indices = [int(row["episode_index"]) for row in committed_rows]
    if observed_indices != list(range(completed)):
        raise RuntimeError(
            f"partial metadata 不是连续前缀 0..{completed - 1}: {observed_indices}"
        )

    expected_from = 0
    for output_episode, row in enumerate(committed_rows):
        source_episode = int(selected[output_episode]["episode_index"])
        _, _, expected_length = range_tuple(document, source_episode)
        observed_length = int(row["length"])
        if observed_length != expected_length:
            raise RuntimeError(
                f"已完成 output episode {output_episode} 对应 source episode "
                f"{source_episode}，但标注长度已从 {observed_length} 变为 "
                f"{expected_length}；请恢复标注或使用 --overwrite"
            )
        observed_from = int(row["dataset_from_index"])
        observed_to = int(row["dataset_to_index"])
        if observed_from != expected_from or observed_to != expected_from + observed_length:
            raise RuntimeError(f"partial episode {output_episode} 的 dataset frame 索引不连续")
        expected_from = observed_to

    state_path = working_root / "meta" / "trim_resume.json"
    if state_path.is_file():
        validate_existing_resume_state(
            read_json(state_path), root, selected, document, completed, args
        )
    else:
        print("检测到旧版 partial；将按已落盘 metadata 建立断点状态。")

    kept_rows, removed_rows = prune_uncommitted_data(working_root, committed_rows)
    expected_frames = sum(int(row["length"]) for row in committed_rows)
    if kept_rows != expected_frames:
        raise RuntimeError(f"partial 恢复后 data 帧数异常：{kept_rows} != {expected_frames}")

    partial_info = read_json(working_root / "meta" / "info.json")
    partial_info["total_episodes"] = completed
    partial_info["total_frames"] = expected_frames
    partial_info["splits"] = {"train": f"0:{completed}"}
    atomic_write_plain_json(working_root / "meta" / "info.json", partial_info)

    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import write_stats

    write_stats(
        aggregate_stats([episode_stats_from_row(row) for row in committed_rows]),
        working_root,
    )
    atomic_write_plain_json(
        state_path,
        resume_state_payload(root, annotation_path, selected, document, completed, args),
    )
    print(
        f"RESUME: 已确认 {completed} 个完整 episode、{expected_frames} 帧；"
        f"清理 {removed_rows} 行未提交 data，从 output episode {completed} 继续。"
    )
    if removed_rows:
        print("RESUME: 旧视频尾部不会被引用；续传内容将写入新视频分片。")
    return completed


def configure_encoder(target, args: argparse.Namespace) -> None:
    encoder = getattr(target, "_streaming_encoder", None)
    if encoder is None:
        raise RuntimeError("当前 LeRobot 没有创建 streaming encoder")
    encoder.g = args.video_gop
    encoder.crf = args.video_crf
    encoder.preset = args.video_preset


def main() -> int:
    args = parse_args()
    root = resolve_dataset_root(args.dataset)
    info = read_json(root / "meta" / "info.json")
    if info.get("codebase_version") != "v3.0":
        raise RuntimeError(f"只支持 LeRobot v3.0，实际为 {info.get('codebase_version')}")
    episodes = read_episode_rows(root)
    annotation_path = (
        args.annotations.expanduser().resolve()
        if args.annotations else default_annotation_path(root)
    )
    if not annotation_path.is_file():
        raise FileNotFoundError(f"标注文件不存在: {annotation_path}")
    document = load_annotation_document(annotation_path, root, info, episodes)

    missing = [
        int(row["episode_index"])
        for row in episodes
        if str(int(row["episode_index"])) not in document["episodes"]
    ]
    if missing and not args.allow_missing:
        preview = ", ".join(map(str, missing[:20]))
        raise RuntimeError(
            f"还有 {len(missing)} 条未标注（{preview}）；先完成标注，或使用 --allow-missing"
        )
    selected = [
        row for row in episodes
        if str(int(row["episode_index"])) in document["episodes"]
    ]
    if not selected:
        raise RuntimeError("没有已标注 episode")

    before_frames = sum(int(row["length"]) for row in selected)
    after_frames = sum(
        range_tuple(document, int(row["episode_index"]))[2] for row in selected
    )
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root else root.with_name(root.name + "_trimmed")
    )
    ensure_safe_output(root, output_root)
    working_root = output_root.with_name(output_root.name + ".partial")
    ensure_safe_output(root, working_root)

    print(f"source:      {root}")
    print(f"annotations: {annotation_path}")
    print(f"output:      {output_root}")
    print(f"episodes:    {len(selected)} / {len(episodes)}")
    print(
        f"frames:      {before_frames} -> {after_frames} "
        f"(remove {before_frames-after_frames})"
    )
    print(f"validation:  every valid range >= {args.min_valid_frames} frames")
    print(
        f"video:       {args.video_codec}, yuv420p, CRF {args.video_crf}, "
        f"GOP {args.video_gop}, preset {args.video_preset}"
    )

    problems = validate_all_ranges(selected, document, args.min_valid_frames)
    if problems:
        print(
            f"ERROR: 全量检查发现 {len(problems)} 个异常 episode；"
            "不会跳过，也不会开始/继续转换："
        )
        for problem in problems:
            print(f"  - {problem}")
        print("请重新标注这些 episode 后再次运行同一条命令。")
        return 2

    print(f"Range validation passed: checked all {len(selected)} selected episodes.")
    if args.dry_run:
        if working_root.exists():
            committed = len(read_committed_episode_rows(working_root))
            print(f"DRY RUN: 检测到 partial，正式运行时将从 output episode {committed} 恢复。")
        print("DRY RUN: 未写入任何文件")
        return 0

    if args.overwrite:
        remove_output(output_root)
        remove_output(working_root)
    elif output_root.exists():
        raise FileExistsError(
            f"最终输出已经存在，不会覆盖：{output_root}\n"
            "如需重新转换，请明确使用 --overwrite。"
        )

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    completed = 0
    if working_root.exists():
        completed = repair_partial_for_resume(
            working_root, root, annotation_path, selected, document, args
        )

    features = source_features_for_writer(info)
    source = LeRobotDataset(repo_id=f"local/{root.name}", root=root, video_backend="pyav")
    if working_root.exists():
        target = LeRobotDataset(
            repo_id=f"local/{output_root.name}",
            root=working_root,
            video_backend="pyav",
            batch_encoding_size=1,
            vcodec=args.video_codec,
            streaming_encoding=True,
            encoder_queue_maxsize=args.encoder_queue_size,
            encoder_threads=args.encoder_threads,
        )
        target.meta.metadata_buffer_size = 1
    else:
        target = LeRobotDataset.create(
            repo_id=f"local/{output_root.name}",
            fps=int(info["fps"]),
            features=features,
            root=working_root,
            robot_type=info.get("robot_type"),
            use_videos=True,
            video_backend="pyav",
            batch_encoding_size=1,
            vcodec=args.video_codec,
            metadata_buffer_size=1,
            streaming_encoding=True,
            encoder_queue_maxsize=args.encoder_queue_size,
            encoder_threads=args.encoder_threads,
        )
        atomic_write_plain_json(
            working_root / "meta" / "trim_resume.json",
            resume_state_payload(root, annotation_path, selected, document, completed, args),
        )

    configure_encoder(target, args)
    target.meta.update_chunk_settings(
        video_files_size_in_mb=int(info.get("video_files_size_in_mb", 100_000)),
        data_files_size_in_mb=int(info.get("data_files_size_in_mb", 100_000)),
    )

    try:
        for output_episode in range(completed, len(selected)):
            row = selected[output_episode]
            source_episode = int(row["episode_index"])
            start, end, valid_length = range_tuple(document, source_episode)
            global_start = int(row["dataset_from_index"]) + start
            print(
                f"[{output_episode + 1}/{len(selected)}] source episode "
                f"{source_episode}: [{start}, {end}) -> output episode {output_episode}"
            )
            for global_index in range(global_start, global_start + valid_length):
                source_item = source[global_index]
                frame: dict[str, Any] = {
                    key: value_for_writer(source_item[key], feature)
                    for key, feature in features.items()
                }
                frame["task"] = source_item["task"]
                target.add_frame(frame)
            target.save_episode()
            completed = output_episode + 1
            atomic_write_plain_json(
                working_root / "meta" / "trim_resume.json",
                resume_state_payload(root, annotation_path, selected, document, completed, args),
            )
    except BaseException:
        target.clear_episode_buffer(delete_images=True)
        metadata_buffer = getattr(target.meta, "metadata_buffer", None)
        if metadata_buffer is not None:
            metadata_buffer.clear()
        with contextlib.suppress(Exception):
            target.finalize()
        print(
            f"ERROR: 转换在 output episode {completed} 处停止；没有跳过异常。\n"
            f"已完成部分保留在：{working_root}\n"
            "修复报错原因后重新运行同一条命令即可断点续传。"
        )
        raise
    else:
        target.finalize()

    provenance = {
        "trimmed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_dataset": str(root),
        "source_annotations": str(annotation_path),
        "source_total_episodes": len(episodes),
        "output_total_episodes": completed,
        "selected_source_episode_indices": [int(row["episode_index"]) for row in selected],
        "input_frames_in_selected_episodes": before_frames,
        "output_frames": after_frames,
        "minimum_valid_frames": args.min_valid_frames,
        "video_encoding": video_config(args),
    }
    atomic_write_plain_json(working_root / "meta" / "trim_provenance.json", provenance)
    shutil.copy2(annotation_path, working_root / "meta" / "valid_ranges.source.json")
    os.replace(working_root, output_root)
    print(f"Done. Trimmed LeRobot v3 dataset: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

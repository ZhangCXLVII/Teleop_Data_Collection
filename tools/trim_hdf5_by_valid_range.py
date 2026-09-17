#!/usr/bin/env python3
"""Create trimmed HDF5 copies using ``*.valid_range.json`` annotations."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 valid_range.json 裁剪 HDF5 到新目录；绝不修改源数据"
    )
    parser.add_argument("dataset_root", type=Path, help="原始数据根目录")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="输出目录；默认是原目录同级的 <name>_trimmed",
    )
    parser.add_argument("--dry-run", action="store_true", help="只检查和估算，不写文件")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="跳过没有 JSON 标注的条目；默认要求所有条目都已标注",
    )
    parser.add_argument(
        "--ignore-source-change",
        action="store_true",
        help="忽略 JSON 记录的源文件大小/修改时间不一致（通常不应使用）",
    )
    return parser.parse_args()


def annotation_path(path: Path) -> Path:
    return path.with_suffix(".valid_range.json")


def discover_episodes(root: Path) -> list[Path]:
    return sorted({*root.rglob("*.hdf5"), *root.rglob("*.h5")})


def load_and_validate_annotation(
    source: Path, *, ignore_source_change: bool
) -> dict[str, Any]:
    path = annotation_path(source)
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("total_frames", "valid_start", "valid_end", "range_semantics")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{path}: 缺少字段 {missing}")
    if data["range_semantics"] != "[valid_start, valid_end)":
        raise ValueError(f"{path}: 仅支持 [valid_start, valid_end) 范围")
    total = int(data["total_frames"])
    start = int(data["valid_start"])
    end = int(data["valid_end"])
    if not 0 <= start < end <= total:
        raise ValueError(f"{path}: 无效范围 [{start}, {end}) / {total}")

    stat = source.stat()
    if not ignore_source_change:
        if "source_size_bytes" in data and int(data["source_size_bytes"]) != stat.st_size:
            raise ValueError(f"{path}: 源 HDF5 大小已改变，请重新检查标注")
        if "source_mtime_ns" in data and int(data["source_mtime_ns"]) != stat.st_mtime_ns:
            raise ValueError(f"{path}: 源 HDF5 修改时间已改变，请重新检查标注")
    return data


def copy_attributes(source: h5py.AttributeManager, target: h5py.AttributeManager) -> None:
    for key, value in source.items():
        target[key] = value


def create_trimmed_dataset(
    source: h5py.Dataset,
    target_group: h5py.Group,
    name: str,
    start: int,
    end: int,
) -> h5py.Dataset:
    shape = (end - start, *source.shape[1:])
    kwargs: dict[str, Any] = {}
    if source.chunks is not None:
        chunks = list(source.chunks)
        chunks[0] = min(chunks[0], shape[0])
        kwargs["chunks"] = tuple(chunks)
    if source.compression is not None:
        kwargs["compression"] = source.compression
        if source.compression_opts is not None:
            kwargs["compression_opts"] = source.compression_opts
    if source.shuffle:
        kwargs["shuffle"] = True
    if source.fletcher32:
        kwargs["fletcher32"] = True
    if source.scaleoffset is not None:
        kwargs["scaleoffset"] = source.scaleoffset
    if source.fillvalue is not None:
        kwargs["fillvalue"] = source.fillvalue

    target = target_group.create_dataset(name, shape=shape, dtype=source.dtype, **kwargs)
    copy_attributes(source.attrs, target.attrs)

    # Keep memory bounded even for two uncompressed 640x480 RGB streams.
    frame_bytes = max(1, source.dtype.itemsize)
    for dim in source.shape[1:]:
        frame_bytes *= dim
    block_frames = max(1, min(64, (32 * 1024 * 1024) // frame_bytes))
    for dst_begin in range(0, shape[0], block_frames):
        dst_end = min(shape[0], dst_begin + block_frames)
        src_begin = start + dst_begin
        src_end = start + dst_end
        target[dst_begin:dst_end] = source[src_begin:src_end]
    return target


def copy_group(
    source_group: h5py.Group,
    target_group: h5py.Group,
    total: int,
    start: int,
    end: int,
) -> None:
    copy_attributes(source_group.attrs, target_group.attrs)
    for name, obj in source_group.items():
        if isinstance(obj, h5py.Group):
            child = target_group.create_group(name)
            copy_group(obj, child, total, start, end)
        elif obj.ndim >= 1 and obj.shape[0] == total:
            create_trimmed_dataset(obj, target_group, name, start, end)
        else:
            source_group.copy(obj, target_group, name=name)


def trim_one(source_path: Path, output_path: Path, annotation: dict[str, Any]) -> None:
    total = int(annotation["total_frames"])
    start = int(annotation["valid_start"])
    end = int(annotation["valid_end"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()

    try:
        with h5py.File(source_path, "r") as source, h5py.File(temporary, "w") as target:
            if "action" not in source or source["action"].shape[0] != total:
                raise ValueError(
                    f"{source_path}: JSON total_frames={total} 与 action 不一致"
                )
            copy_group(source, target, total, start, end)
            target.attrs["num_frames"] = end - start
            target.attrs["trimmed"] = True
            target.attrs["trim_source"] = str(source_path.resolve())
            target.attrs["trim_valid_start"] = start
            target.attrs["trim_valid_end_exclusive"] = end
            target.attrs["trimmed_at"] = datetime.now().astimezone().isoformat(
                timespec="seconds"
            )
            target.flush()

        # Reopen before committing the result, catching incomplete/corrupt output early.
        with h5py.File(temporary, "r") as check:
            if check["action"].shape[0] != end - start:
                raise RuntimeError(f"输出校验失败: {temporary}")
        os.replace(temporary, output_path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def main() -> int:
    args = parse_args()
    root = args.dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"数据目录不存在: {root}")
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root
        else root.with_name(root.name + "_trimmed")
    )
    if output_root == root or root in output_root.parents:
        raise SystemExit("输出目录不能是源目录，也不能放在源目录内部")

    files = discover_episodes(root)
    if not files:
        raise SystemExit(f"在 {root} 中没有找到 HDF5")
    missing = [path for path in files if not annotation_path(path).exists()]
    if missing and not args.allow_missing:
        preview = "\n".join(f"  {p}" for p in missing[:10])
        raise SystemExit(
            f"还有 {len(missing)} 条没有 valid_range.json，请先完成标注：\n{preview}"
        )
    selected = [path for path in files if annotation_path(path).exists()]
    annotations: dict[Path, dict[str, Any]] = {}
    estimate = 0
    for source in selected:
        annotation = load_and_validate_annotation(
            source, ignore_source_change=args.ignore_source_change
        )
        annotations[source] = annotation
        ratio = (int(annotation["valid_end"]) - int(annotation["valid_start"])) / int(
            annotation["total_frames"]
        )
        estimate += int(source.stat().st_size * ratio)

    print(f"source: {root}")
    print(f"output: {output_root}")
    print(f"episodes: {len(selected)} / {len(files)}")
    print(f"estimated output: {estimate / (1024**3):.1f} GiB")
    if args.dry_run:
        total_before = sum(int(a["total_frames"]) for a in annotations.values())
        total_after = sum(
            int(a["valid_end"]) - int(a["valid_start"])
            for a in annotations.values()
        )
        print(f"frames: {total_before} -> {total_after} (remove {total_before-total_after})")
        print("DRY RUN: no files were written")
        return 0

    output_root.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output_root.parent).free
    if free < int(estimate * 1.05):
        raise SystemExit(
            f"可用空间约 {free/(1024**3):.1f} GiB，低于估算所需的 "
            f"{estimate*1.05/(1024**3):.1f} GiB；未开始裁剪"
        )

    for number, source in enumerate(selected, 1):
        relative = source.relative_to(root)
        output = output_root / relative
        if output.exists() and not args.overwrite:
            print(f"[{number}/{len(selected)}] skip existing: {relative}")
            continue
        annotation = annotations[source]
        print(
            f"[{number}/{len(selected)}] {relative}: "
            f"[{annotation['valid_start']}, {annotation['valid_end']})"
        )
        trim_one(source, output, annotation)
        shutil.copy2(annotation_path(source), annotation_path(output))

    print(f"Done. Trimmed dataset: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

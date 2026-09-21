#!/usr/bin/env python3
"""Stream raw RGB datasets out of Piper HDF5 files into compact AV1 MP4s.

The source is never modified.  Each output episode contains a small HDF5 file
with all non-RGB datasets plus one external MP4 for every RGB stream.  A JSON
manifest stored on ``observations/images`` lets ``visual_hdf5_rerun.py`` open
the converted episode with the same command used for legacy HDF5 files.

Example:
    conda activate control_your_robot
    python scripts/convert_hdf5_rgb_to_av1.py \
      save/pick_and_place_rope \
      --output save/pick_and_place_rope_av1
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time

import av
import h5py
import numpy as np
from tqdm import tqdm


MANIFEST_ATTRIBUTE = "external_video_manifest_json"
FORMAT_NAME = "piper_hdf5_external_av1_v1"


def copy_attributes(source, destination) -> None:
    for key, value in source.attrs.items():
        destination.attrs[key] = value


def discover_rgb_datasets(source: h5py.File) -> dict[str, h5py.Dataset]:
    """Find HWC uint8 RGB frame datasets without treating depth as video."""
    found: dict[str, h5py.Dataset] = {}

    def visitor(name: str, obj) -> None:
        if not isinstance(obj, h5py.Dataset) or obj.ndim != 4:
            return
        if obj.shape[-1] not in (3, 4) or obj.dtype != np.uint8:
            return
        if not name.startswith("observations/images/"):
            return
        found[name] = obj

    source.visititems(visitor)
    return found


def copy_without_datasets(
    source_group: h5py.Group,
    destination_group: h5py.Group,
    excluded_paths: set[str],
    prefix: str = "",
) -> None:
    """Copy an HDF5 tree while omitting the raw RGB datasets."""
    copy_attributes(source_group, destination_group)
    for name, item in source_group.items():
        full_path = f"{prefix}/{name}" if prefix else name
        if full_path in excluded_paths:
            continue
        if isinstance(item, h5py.Group):
            child = destination_group.create_group(name)
            copy_without_datasets(item, child, excluded_paths, full_path)
        else:
            source_group.copy(item, destination_group, name=name)


def codec_options(crf: int, preset: int, gop: int, threads: int) -> dict[str, str]:
    options = {
        "crf": str(crf),
        "preset": str(preset),
        "g": str(gop),
    }
    if threads > 0:
        options["svtav1-params"] = f"lp={threads}"
    return options


def encode_dataset(
    dataset: h5py.Dataset,
    output_path: Path,
    fps: int,
    crf: int,
    preset: int,
    gop: int,
    threads: int,
    progress_label: str,
) -> dict:
    """Encode one HDF5 dataset frame-by-frame without materializing it."""
    frame_count, height, width, channels = dataset.shape
    if channels not in (3, 4):
        raise ValueError(f"unsupported RGB shape {dataset.shape} at {dataset.name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(output_path.stem + ".partial.mp4")
    if partial_path.exists():
        partial_path.unlink()

    av.logging.set_level(av.logging.ERROR)
    try:
        with av.open(str(partial_path), mode="w", format="mp4") as container:
            stream = container.add_stream(
                "libsvtav1",
                rate=fps,
                options=codec_options(crf, preset, gop, threads),
            )
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"

            for index in tqdm(
                range(frame_count), desc=progress_label, unit="frame", leave=False
            ):
                image = np.asarray(dataset[index])
                if channels == 4:
                    image = image[:, :, :3]
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise
    finally:
        av.logging.restore_default_callback()

    decoded_frames = count_video_frames(partial_path)
    if decoded_frames != frame_count:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"AV1 validation failed for {dataset.name}: "
            f"encoded={decoded_frames}, expected={frame_count}"
        )
    os.replace(partial_path, output_path)
    return {
        "path": output_path.as_posix(),
        "codec": "av1",
        "encoder": "libsvtav1",
        "pixel_format": "yuv420p",
        "fps": fps,
        "frame_count": frame_count,
        "height": height,
        "width": width,
        "crf": crf,
        "preset": preset,
        "gop": gop,
    }


def count_video_frames(path: Path) -> int:
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        return sum(1 for _ in container.decode(stream))


def validate_converted_episode(hdf5_path: Path) -> None:
    with h5py.File(hdf5_path, "r") as converted:
        if "observations/images" not in converted:
            raise RuntimeError(f"missing observations/images in {hdf5_path}")
        image_group = converted["observations/images"]
        if MANIFEST_ATTRIBUTE not in image_group.attrs:
            raise RuntimeError(f"missing video manifest in {hdf5_path}")
        manifest = json.loads(image_group.attrs[MANIFEST_ATTRIBUTE])
        for stream_name, info in manifest["streams"].items():
            video_path = hdf5_path.parent / info["path"]
            if not video_path.is_file() or video_path.stat().st_size == 0:
                raise RuntimeError(f"missing AV1 stream {stream_name}: {video_path}")
            actual_frames = count_video_frames(video_path)
            if actual_frames != int(info["frame_count"]):
                raise RuntimeError(
                    f"frame count mismatch for {video_path}: "
                    f"{actual_frames} != {info['frame_count']}"
                )


def convert_episode(
    source_path: Path,
    output_path: Path,
    source_root: Path,
    fps: int,
    crf: int,
    preset: int,
    gop: int,
    threads: int,
    overwrite: bool,
) -> tuple[int, int]:
    if output_path.exists() and not overwrite:
        try:
            validate_converted_episode(output_path)
            print(f"SKIP verified: {output_path}")
            return source_path.stat().st_size, directory_size(output_path.parent)
        except Exception as exc:
            raise RuntimeError(
                f"output exists but is not a valid conversion: {output_path}: {exc}. "
                "Use --overwrite to replace it."
            ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_hdf5 = output_path.with_name(output_path.name + ".partial")
    temporary_hdf5.unlink(missing_ok=True)

    with h5py.File(source_path, "r") as source:
        rgb_datasets = discover_rgb_datasets(source)
        if not rgb_datasets:
            raise RuntimeError(f"no raw RGB datasets found in {source_path}")

        manifest_streams = {}
        created_videos: list[Path] = []
        try:
            for dataset_path, dataset in sorted(rgb_datasets.items()):
                stream_name = dataset_path.rsplit("/", 1)[-1]
                video_relative = Path("videos") / f"{stream_name}.mp4"
                video_output = output_path.parent / video_relative
                info = encode_dataset(
                    dataset,
                    video_output,
                    fps=fps,
                    crf=crf,
                    preset=preset,
                    gop=gop,
                    threads=threads,
                    progress_label=f"{source_path.parent.name}/{stream_name}",
                )
                info["path"] = video_relative.as_posix()
                info["source_dataset"] = dataset_path
                manifest_streams[stream_name] = info
                created_videos.append(video_output)

            with h5py.File(temporary_hdf5, "w") as destination:
                copy_without_datasets(
                    source, destination, excluded_paths=set(rgb_datasets)
                )
                destination.attrs["external_video_format"] = FORMAT_NAME
                destination.attrs["external_video_codec"] = "av1"
                destination.attrs["external_video_pixel_format"] = "yuv420p"
                destination.attrs["converted_at"] = datetime.now().isoformat()
                destination.attrs["converted_from"] = str(
                    source_path.relative_to(source_root)
                )
                image_group = destination.require_group("observations/images")
                image_group.attrs[MANIFEST_ATTRIBUTE] = json.dumps(
                    {
                        "format": FORMAT_NAME,
                        "streams": manifest_streams,
                    },
                    ensure_ascii=False,
                )
                destination.flush()
            os.replace(temporary_hdf5, output_path)
            validate_converted_episode(output_path)
        except Exception:
            temporary_hdf5.unlink(missing_ok=True)
            for video in created_videos:
                video.unlink(missing_ok=True)
            raise

    # Preserve valid-range annotations and other small episode sidecars.
    for sidecar in source_path.parent.iterdir():
        if sidecar.is_file() and sidecar != source_path:
            target = output_path.parent / sidecar.name
            if not target.exists() or overwrite:
                shutil.copy2(sidecar, target)

    source_bytes = directory_size(source_path.parent)
    output_bytes = directory_size(output_path.parent)
    ratio = output_bytes / source_bytes if source_bytes else 0.0
    print(
        f"OK {source_path.parent.name}: {human_size(source_bytes)} -> "
        f"{human_size(output_bytes)} ({ratio:.1%})"
    )
    return source_bytes, output_bytes


def directory_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError


def collect_inputs(path: Path) -> tuple[Path, list[Path]]:
    path = path.expanduser().resolve()
    if path.is_file():
        if path.suffix not in (".hdf5", ".h5"):
            raise ValueError(f"not an HDF5 file: {path}")
        return path.parent, [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(path.rglob("*.hdf5")) + sorted(path.rglob("*.h5"))
    files = sorted(set(files))
    if not files:
        raise RuntimeError(f"no HDF5 files found under {path}")
    return path, files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream Piper HDF5 RGB frames into external AV1/YUV420 MP4 files"
    )
    parser.add_argument("input", type=Path, help="source HDF5 file or dataset directory")
    parser.add_argument(
        "--output", type=Path, default=None,
        help="output directory; default is <input>_av1",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--crf", type=int, default=35,
        help="AV1 quality (0=lossless, larger=smaller/lower quality; default 35)",
    )
    parser.add_argument(
        "--preset", type=int, default=10,
        help="SVT-AV1 speed preset (0 slowest/best, 13 fastest; default 10)",
    )
    parser.add_argument("--gop", type=int, default=30, help="keyframe interval")
    parser.add_argument(
        "--threads", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2))
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--max-episodes", type=int, default=None,
        help="convert only the first N episodes (useful for validation)",
    )
    args = parser.parse_args()
    if args.fps <= 0 or args.gop <= 0 or args.threads <= 0:
        parser.error("--fps, --gop and --threads must be positive")
    if not 0 <= args.crf <= 63:
        parser.error("--crf must be between 0 and 63")
    if not 0 <= args.preset <= 13:
        parser.error("--preset must be between 0 and 13")
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    return args


def main() -> int:
    args = parse_args()
    source_root, inputs = collect_inputs(args.input)
    if args.max_episodes is not None:
        inputs = inputs[: args.max_episodes]

    if args.output is None:
        if args.input.is_file():
            output_root = args.input.resolve().parent / (
                args.input.resolve().stem + "_av1"
            )
        else:
            resolved = args.input.expanduser().resolve()
            output_root = resolved.with_name(resolved.name + "_av1")
    else:
        output_root = args.output.expanduser().resolve()
    if output_root == source_root:
        raise RuntimeError("output must differ from the source; in-place conversion is disabled")

    print(f"Source: {source_root}")
    print(f"Output: {output_root}")
    print(
        f"Episodes: {len(inputs)}, encoder=libsvtav1, pix_fmt=yuv420p, "
        f"fps={args.fps}, crf={args.crf}, preset={args.preset}, threads={args.threads}"
    )
    started = time.monotonic()
    source_total = 0
    output_total = 0
    for index, source_path in enumerate(inputs, 1):
        relative = source_path.relative_to(source_root)
        output_path = output_root / relative
        print(f"[{index}/{len(inputs)}] {relative}")
        source_bytes, output_bytes = convert_episode(
            source_path=source_path,
            output_path=output_path,
            source_root=source_root,
            fps=args.fps,
            crf=args.crf,
            preset=args.preset,
            gop=args.gop,
            threads=args.threads,
            overwrite=args.overwrite,
        )
        source_total += source_bytes
        output_total += output_bytes

    elapsed = time.monotonic() - started
    ratio = output_total / source_total if source_total else 0.0
    print(
        f"DONE: {len(inputs)} episodes, {human_size(source_total)} -> "
        f"{human_size(output_total)} ({ratio:.1%}), elapsed={elapsed / 60:.1f} min"
    )
    print("The source dataset was not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; source files remain unchanged.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

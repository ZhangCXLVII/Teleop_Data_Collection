#!/usr/bin/env python3
"""Show two RealSense RGB streams side by side without recording anything."""

from __future__ import annotations

import argparse
import time
import tkinter as tk

import cv2
import numpy as np
import pyrealsense2 as rs
from PIL import Image, ImageTk


def available_serials() -> list[str]:
    context = rs.context()
    return [
        device.get_info(rs.camera_info.serial_number)
        for device in context.query_devices()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live preview of two D455 RGB cameras")
    parser.add_argument(
        "--left-serial",
        help="camera serial initially shown on the left (default: first detected)",
    )
    parser.add_argument(
        "--right-serial",
        help="camera serial initially shown on the right (default: second detected)",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        parser.error("width, height, and fps must be positive")
    return args


def select_serials(args: argparse.Namespace) -> list[str]:
    detected = available_serials()
    if len(detected) < 2:
        raise RuntimeError(
            f"two RealSense cameras are required, but found {len(detected)}: {detected}"
        )

    left = args.left_serial or detected[0]
    if left not in detected:
        raise RuntimeError(f"left camera {left!r} not found; detected={detected}")

    remaining = [serial for serial in detected if serial != left]
    right = args.right_serial or remaining[0]
    if right not in detected:
        raise RuntimeError(f"right camera {right!r} not found; detected={detected}")
    if left == right:
        raise RuntimeError("left and right camera serials must be different")

    print(f"Detected RealSense cameras: {detected}")
    print(f"LEFT={left}, RIGHT={right}")
    return [left, right]


def start_rgb_pipeline(serial: str, width: int, height: int, fps: int) -> rs.pipeline:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline.start(config)
    return pipeline


def get_color_frame(pipeline: rs.pipeline, timeout_ms: int = 2000) -> np.ndarray:
    frames = pipeline.wait_for_frames(timeout_ms)
    color = frames.get_color_frame()
    if not color:
        raise RuntimeError("RealSense frameset did not contain an RGB frame")
    return np.asanyarray(color.get_data())


def annotate(image: np.ndarray, side: str, serial: str, fps: float) -> np.ndarray:
    output = image.copy()
    text = f"{side}  D455 {serial}  {fps:.1f} FPS"
    cv2.rectangle(output, (0, 0), (output.shape[1], 42), (0, 0, 0), -1)
    cv2.putText(
        output,
        text,
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (80, 255, 80),
        2,
        cv2.LINE_AA,
    )
    return output


def main() -> int:
    args = parse_args()
    serials = select_serials(args)
    pipelines: dict[str, rs.pipeline] = {}
    window = "Dual D455 live preview | S: swap | Q/Esc: quit"
    root: tk.Tk | None = None

    try:
        for serial in serials:
            pipelines[serial] = start_rgb_pipeline(
                serial, args.width, args.height, args.fps
            )

        # Let auto-exposure settle before showing the positioning view.
        for _ in range(15):
            for serial in serials:
                get_color_frame(pipelines[serial])

        # This environment uses a headless OpenCV build (GUI: NONE). Tk/Pillow
        # supplies the window; OpenCV is only used for lightweight annotation.
        root = tk.Tk()
        root.title(window)
        panel = tk.Label(root, borderwidth=0)
        panel.pack()
        running = True

        def stop_preview(_event=None) -> None:
            nonlocal running
            running = False

        def swap_views(_event=None) -> None:
            serials.reverse()
            print(f"Swapped: LEFT={serials[0]}, RIGHT={serials[1]}")

        root.protocol("WM_DELETE_WINDOW", stop_preview)
        root.bind("<Escape>", stop_preview)
        root.bind("q", stop_preview)
        root.bind("Q", stop_preview)
        root.bind("s", swap_views)
        root.bind("S", swap_views)
        print("Live preview ready. Press S to swap views; press Q or Esc to quit.")

        displayed_frames = 0
        fps_value = 0.0
        fps_started = time.monotonic()
        while running:
            root.update_idletasks()
            root.update()
            images = [get_color_frame(pipelines[serial]) for serial in serials]
            displayed_frames += 1
            now = time.monotonic()
            elapsed = now - fps_started
            if elapsed >= 0.5:
                fps_value = displayed_frames / elapsed
                displayed_frames = 0
                fps_started = now

            left = annotate(images[0], "LEFT", serials[0], fps_value)
            right = annotate(images[1], "RIGHT", serials[1], fps_value)
            combined_bgr = np.hstack((left, right))
            combined_rgb = np.ascontiguousarray(combined_bgr[:, :, ::-1])
            photo = ImageTk.PhotoImage(Image.fromarray(combined_rgb))
            panel.configure(image=photo)
            panel.image = photo
    except KeyboardInterrupt:
        pass
    except tk.TclError as exc:
        # Closing the window may invalidate it between two Tk update calls.
        if root is None or "application has been destroyed" not in str(exc):
            raise
    finally:
        for pipeline in pipelines.values():
            try:
                pipeline.stop()
            except RuntimeError:
                pass
        if root is not None:
            try:
                root.destroy()
            except tk.TclError:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

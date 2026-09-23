#!/usr/bin/env python3
"""Interactively mark the valid head/tail range of every LeRobot v3 episode."""

from __future__ import annotations

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from lerobot_v3_trim_utils import (
    atomic_write_json,
    default_annotation_path,
    load_annotation_document,
    read_episode_rows,
    read_json,
    resolve_dataset_root,
    set_episode_range,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="逐条查看 LeRobot v3 双相机视频并标注有效帧范围（不修改源数据）"
    )
    parser.add_argument("dataset", type=Path, help="LeRobot v3 session 目录")
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="从指定零基 episode 开始；默认自动跳到第一条未标注 episode",
    )
    parser.add_argument("--display-height", type=int, default=400)
    parser.add_argument("--play-fps", type=float, default=30.0)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="标注 JSON；默认 <dataset>/meta/valid_ranges.json",
    )
    args = parser.parse_args()
    if args.display_height <= 0 or args.play_fps <= 0:
        parser.error("--display-height 和 --play-fps 必须为正数")
    return args


def tensor_to_pil(value, display_height: int) -> Image.Image:
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if np.issubdtype(array.dtype, np.floating):
        array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    image = Image.fromarray(array)
    width = max(1, round(image.width * display_height / image.height))
    return image.resize((width, display_height), Image.Resampling.LANCZOS)


def add_label(image: Image.Image, text: str) -> Image.Image:
    image = image.copy()
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, min(image.width, 330), 38), fill=(0, 0, 0))
    draw.text((10, 10), text, fill=(255, 255, 255), font=ImageFont.load_default())
    return image


class ValidRangeAnnotator:
    def __init__(
        self,
        root: Path,
        info: dict,
        episodes: list[dict],
        document: dict,
        annotation_path: Path,
        start_episode: int,
        display_height: int,
        play_fps: float,
    ) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.root_path = root
        self.info = info
        self.episodes = episodes
        self.document = document
        self.annotation_path = annotation_path
        self.display_height = display_height
        self.play_delay_ms = max(1, round(1000 / play_fps))
        self.dataset = LeRobotDataset(
            repo_id=f"local/{root.name}", root=root, video_backend="pyav"
        )

        matching_positions = [
            pos
            for pos, row in enumerate(episodes)
            if int(row["episode_index"]) == start_episode
        ]
        if not matching_positions:
            available = [int(row["episode_index"]) for row in episodes]
            raise ValueError(f"episode {start_episode} 不存在，可用={available}")
        self.episode_position = matching_positions[0]
        self.frame = 0
        self.valid_start = 0
        self.valid_end = 1
        self.playing = False
        self.dirty = False
        self.closed = False
        self._setting_scale = False

        self.window = tk.Tk()
        self.window.title("Piper LeRobot v3 valid-range annotator")
        self.image_label = tk.Label(self.window, borderwidth=0)
        self.image_label.pack(padx=8, pady=(8, 2))
        self.photo = None

        self.timeline = tk.Canvas(self.window, height=22, background="#222222")
        self.timeline.pack(fill=tk.X, padx=10, pady=2)
        self.status = tk.StringVar()
        tk.Label(
            self.window,
            textvariable=self.status,
            font=("TkFixedFont", 11),
            justify=tk.LEFT,
        ).pack(fill=tk.X, padx=10)

        self.scale = tk.Scale(
            self.window,
            from_=0,
            to=1,
            orient=tk.HORIZONTAL,
            showvalue=False,
            resolution=1,
            command=self.on_scale,
        )
        self.scale.pack(fill=tk.X, padx=10)

        controls = tk.Frame(self.window)
        controls.pack(pady=5)
        buttons = (
            ("⏮ -100 (U)", lambda: self.seek(-100)),
            ("-10 (J)", lambda: self.seek(-10)),
            ("-1 (←)", lambda: self.seek(-1)),
            ("播放/暂停 (Space)", self.toggle_play),
            ("+1 (→)", lambda: self.seek(1)),
            ("+10 (L)", lambda: self.seek(10)),
            ("+100 (O) ⏭", lambda: self.seek(100)),
        )
        for text, command in buttons:
            tk.Button(controls, text=text, command=command).pack(side=tk.LEFT, padx=2)

        actions = tk.Frame(self.window)
        actions.pack(pady=5)
        for text, command in (
            ("设为开头 [", self.set_start),
            ("设为结尾 ]", self.set_end),
            ("重置范围 R", self.reset_range),
            ("保存 S", self.save_current),
            ("上一条 P", self.previous_episode),
            ("保存并下一条 N", self.save_and_next),
            ("退出 Q", self.request_close),
        ):
            tk.Button(actions, text=text, command=command).pack(side=tk.LEFT, padx=3)

        tk.Label(
            self.window,
            text=(
                "有效范围采用 [start, end)：[ 保留当前帧作为第一帧；] 保留当前帧作为最后一帧。"
            ),
            foreground="#444444",
        ).pack(pady=(0, 7))

        self.bind_keys()
        self.window.protocol("WM_DELETE_WINDOW", self.request_close)
        self.load_episode(self.episode_position)
        self.window.after(self.play_delay_ms, self.play_tick)

    @property
    def episode(self) -> dict:
        return self.episodes[self.episode_position]

    @property
    def episode_index(self) -> int:
        return int(self.episode["episode_index"])

    @property
    def frame_count(self) -> int:
        return int(self.episode["length"])

    def bind_keys(self) -> None:
        bindings = {
            "<Left>": lambda _: self.seek(-1),
            "<Right>": lambda _: self.seek(1),
            "j": lambda _: self.seek(-10),
            "J": lambda _: self.seek(-10),
            "l": lambda _: self.seek(10),
            "L": lambda _: self.seek(10),
            "u": lambda _: self.seek(-100),
            "U": lambda _: self.seek(-100),
            "o": lambda _: self.seek(100),
            "O": lambda _: self.seek(100),
            "<space>": lambda _: self.toggle_play(),
            "<bracketleft>": lambda _: self.set_start(),
            "<bracketright>": lambda _: self.set_end(),
            "r": lambda _: self.reset_range(),
            "R": lambda _: self.reset_range(),
            "s": lambda _: self.save_current(),
            "S": lambda _: self.save_current(),
            "n": lambda _: self.save_and_next(),
            "N": lambda _: self.save_and_next(),
            "p": lambda _: self.previous_episode(),
            "P": lambda _: self.previous_episode(),
            "q": lambda _: self.request_close(),
            "Q": lambda _: self.request_close(),
            "<Escape>": lambda _: self.request_close(),
        }
        for key, callback in bindings.items():
            self.window.bind(key, callback)

    def load_episode(self, position: int) -> None:
        self.episode_position = min(max(position, 0), len(self.episodes) - 1)
        total = self.frame_count
        saved = self.document["episodes"].get(str(self.episode_index))
        self.valid_start = int(saved["valid_start"]) if saved else 0
        self.valid_end = int(saved["valid_end"]) if saved else total
        self.frame = min(self.valid_start, total - 1)
        self.playing = False
        self.dirty = False
        self.scale.configure(to=total - 1)
        self.set_scale(self.frame)
        self.render()

    def global_index(self) -> int:
        return int(self.episode["dataset_from_index"]) + self.frame

    def on_scale(self, value: str) -> None:
        if self._setting_scale:
            return
        self.frame = min(max(int(float(value)), 0), self.frame_count - 1)
        self.playing = False
        self.render()

    def set_scale(self, value: int) -> None:
        self._setting_scale = True
        self.scale.set(value)
        self._setting_scale = False

    def seek(self, delta: int) -> None:
        self.frame = min(max(self.frame + delta, 0), self.frame_count - 1)
        self.set_scale(self.frame)
        self.render()

    def toggle_play(self) -> None:
        self.playing = not self.playing
        self.update_status()

    def play_tick(self) -> None:
        if self.closed:
            return
        if self.playing:
            if self.frame < self.frame_count - 1:
                self.frame += 1
                self.set_scale(self.frame)
                self.render()
            else:
                self.playing = False
                self.update_status()
        self.window.after(self.play_delay_ms, self.play_tick)

    def set_start(self) -> None:
        if self.frame >= self.valid_end:
            messagebox.showerror("范围无效", "START 必须小于 END")
            return
        self.valid_start = self.frame
        self.dirty = True
        self.update_status()

    def set_end(self) -> None:
        candidate = self.frame + 1
        if candidate <= self.valid_start:
            messagebox.showerror("范围无效", "END 必须大于 START")
            return
        self.valid_end = candidate
        self.dirty = True
        self.update_status()

    def reset_range(self) -> None:
        self.valid_start, self.valid_end = 0, self.frame_count
        self.dirty = True
        self.update_status()

    def save_current(self) -> None:
        set_episode_range(
            self.document,
            self.episode_index,
            self.frame_count,
            self.valid_start,
            self.valid_end,
        )
        atomic_write_json(self.annotation_path, self.document)
        self.dirty = False
        self.update_status()
        print(
            f"Saved episode {self.episode_index}: "
            f"[{self.valid_start}, {self.valid_end}) -> {self.annotation_path}"
        )

    def save_and_next(self) -> None:
        self.save_current()
        if self.episode_position + 1 >= len(self.episodes):
            messagebox.showinfo("完成", "所有 episode 已经标注完成。")
            return
        self.load_episode(self.episode_position + 1)

    def previous_episode(self) -> None:
        if self.dirty and not messagebox.askyesno("未保存", "放弃当前未保存修改？"):
            return
        if self.episode_position > 0:
            self.load_episode(self.episode_position - 1)

    def request_close(self) -> None:
        if self.dirty and not messagebox.askyesno("未保存", "放弃当前未保存修改并退出？"):
            return
        self.closed = True
        self.window.destroy()

    def render(self) -> None:
        item = self.dataset[self.global_index()]
        keys = ("observation.images.wrist", "observation.images.third")
        labels = ("wrist D455", "third-person D455")
        images = [
            add_label(tensor_to_pil(item[key], self.display_height), label)
            for key, label in zip(keys, labels, strict=True)
        ]
        width = sum(image.width for image in images)
        combined = Image.new("RGB", (width, self.display_height))
        offset = 0
        for image in images:
            combined.paste(image, (offset, 0))
            offset += image.width
        self.photo = ImageTk.PhotoImage(combined)
        self.image_label.configure(image=self.photo)
        self.timeline.configure(width=width)
        self.update_status()

    def update_status(self) -> None:
        annotated = len(self.document["episodes"])
        marker = "  *未保存" if self.dirty else ""
        mode = "PLAY" if self.playing else "PAUSE"
        self.status.set(
            f"episode {self.episode_index}  ({self.episode_position + 1}/{len(self.episodes)})"
            f"{marker}\nframe {self.frame}/{self.frame_count - 1}    "
            f"valid [{self.valid_start}, {self.valid_end})    "
            f"length={self.valid_end-self.valid_start}    "
            f"remove head={self.valid_start}, tail={self.frame_count-self.valid_end}    "
            f"{mode}    saved={annotated}/{len(self.episodes)}"
        )
        self.draw_timeline()

    def draw_timeline(self) -> None:
        self.timeline.delete("all")
        width = max(1, self.timeline.winfo_width())
        total = self.frame_count
        start_x = width * self.valid_start / total
        end_x = width * self.valid_end / total
        frame_x = width * self.frame / max(1, total - 1)
        self.timeline.create_rectangle(0, 4, width, 18, fill="#8b3030", outline="")
        self.timeline.create_rectangle(
            start_x, 4, end_x, 18, fill="#35a853", outline=""
        )
        self.timeline.create_line(frame_x, 1, frame_x, 21, fill="white", width=2)

    def run(self) -> None:
        self.window.mainloop()


def main() -> int:
    args = parse_args()
    root = resolve_dataset_root(args.dataset)
    info = read_json(root / "meta" / "info.json")
    if info.get("codebase_version") != "v3.0":
        raise RuntimeError(f"只支持 LeRobot v3.0，实际为 {info.get('codebase_version')}")
    episodes = read_episode_rows(root)
    annotation_path = (
        args.annotations.expanduser().resolve()
        if args.annotations
        else default_annotation_path(root)
    )
    document = load_annotation_document(annotation_path, root, info, episodes)
    if args.episode is None:
        unannotated = [
            int(row["episode_index"])
            for row in episodes
            if str(int(row["episode_index"])) not in document["episodes"]
        ]
        start_episode = unannotated[0] if unannotated else int(episodes[-1]["episode_index"])
    else:
        start_episode = args.episode
    app = ValidRangeAnnotator(
        root,
        info,
        episodes,
        document,
        annotation_path,
        start_episode,
        args.display_height,
        args.play_fps,
    )
    app.run()
    print(f"Annotation session finished: {annotation_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

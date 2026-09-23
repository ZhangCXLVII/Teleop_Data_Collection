# Piper 双臂 LeRobot v3 采集

采集入口：

```bash
conda activate control_your_robot
cd /home/qikang/Data_Collection/control_your_robot
python example/teleop/piper_master_slave_collect.py
```

默认流程是 100 个 episode，每个录制 60 秒，随后留 60 秒复位环境。只在程序启动时按一次回车；之后会自动语音播报录制开始和停止。复位期间主从遥操作保持工作，但不写入数据。按 `Ctrl-C` 时会丢弃正在录制的半条 episode，已完成的 episode 会正常封口保存。

进入自动循环前，程序先播报 `Task: <任务名>`，用于确认系统扬声器和
`spd-say` 正常。随后每条数据开始时播报 `Start recording episode N`，结束时
播报 `End recording episode N. Now reset environment`。加 `--no-voice` 可关闭播报。

## 录制过程键盘控制

开始自动循环后，在运行采集程序的同一个终端中使用方向键：

- 录制阶段按 `←`：丢弃当前 attempt 的数值缓存和两路临时视频，立即进入
  reset。成功 episode 编号不会增加；例如丢弃 episode 31，reset 后仍会播报
  `Start recording episode 31`。
- 录制阶段按 `→`：把目前已经录到的帧保存为成功 episode，立即结束录制并
  进入 reset，因此允许每条 episode 长度不同。
- reset 阶段按 `→`：跳过剩余 reset 时间，立即开始下一条。
- reset 阶段按 `←`：忽略。
- 最后一条录制时按 `→`：保存当前帧，播报
  `End recording episode N. Collection complete` 后直接退出，不再等待 reset。
- `Ctrl-C`：丢弃正在录制的半条，封口已成功保存的数据并退出。

方向键使用终端 cbreak 模式，不依赖桌面环境。程序会抑制按键自动连发，避免
一次 `→` 同时结束录制并跳过 reset。请轻按一次，不要长按。

常用参数示例：

```bash
python example/teleop/piper_master_slave_collect.py \
  --num-episodes 100 \
  --episode-seconds 60 \
  --reset-seconds 60 \
  --fps 30 \
  --task "Pick up and place the black block"
```

视频默认保持 LeRobot v3 的随机访问设置：AV1、`yuv420p`、CRF 30、GOP 2、
SVT-AV1 preset 12。GOP 和 preset 可配置，例如使用更高压缩率、但随机解码
稍慢的旧数据设置：

```bash
python example/teleop/piper_master_slave_collect.py \
  --video-gop 30 \
  --video-preset 10
```

启动后终端会打印最终生效的完整编码配置；同样的信息也会写入
`meta/piper_capture.json` 的 `video_encoding` 字段。

调试时先采 2 条、每条 10 秒：

```bash
python example/teleop/piper_master_slave_collect.py \
  --num-episodes 2 \
  --episode-seconds 10 \
  --reset-seconds 10
```

输出目录默认为：

```text
save/pick_and_place_rope_lerobot_v3/
└── pick_and_place_rope_YYYYMMDD-HH-MM-SS/
    ├── data/chunk-000/file-000.parquet
    ├── videos/observation.images.wrist/chunk-000/file-000.mp4
    ├── videos/observation.images.third/chunk-000/file-000.mp4
    └── meta/...
```

默认的 100000 MB 分片上限会让 100 条 episode 共用一个 Parquet，并让每路相机各自共用一个长 MP4。LeRobot 的 episode 元数据保存每条轨迹在长视频中的起止位置。两路相机必须各有一个视频文件，不会把两个视角混成同一画面文件。

主要字段：

- `observation.state`：从臂 6 关节角和夹爪宽度。
- `observation.eef_pose`：从臂关节通过 pyAgxArm 中与官方当前 DH 参数一致的
  Piper MDH FK 得到的末端绝对位姿，`xyz+rpy`；这是训练使用的统一坐标系。
- `observation.eef_pose_sdk`：从臂控制器原始 flange pose，只用于诊断，
  不参与 `action` 计算。
- `observation.leader_state`：主臂原始 6 关节目标和夹爪宽度。
- `observation.leader_eef_pose`：主臂关节通过与从臂完全相同的 pyAgxArm
  Piper MDH FK 得到的绝对末端位姿。
- `action`：从臂当前 EEF 到主臂目标 EEF 的 `delta xyz + delta rotvec + 主臂夹爪宽度`。
- `action.joint_absolute`：未经变换的主臂绝对关节 action，便于以后重新定义训练 action。

本采集格式不保存深度。视频用 AV1 编码，文件大小会远小于把逐帧 RGB 数组直接塞进 HDF5；最终体积仍会随画面运动量、帧率和分辨率变化。

采集器还会做 EEF 一致性保护：若主从六个关节最大差值不超过 `0.05 rad`，
但统一 FK 算出的平移差超过 `0.08 m` 或旋转差超过 `0.50 rad`，则立即停止，
不会保存这条坐标系明显不一致的数据。这个检查不会裁剪或重写 action。

无硬件写盘测试：

```bash
HF_HOME=/tmp/hf_piper_lerobot_v3_test \
python example/teleop/test_piper_lerobot_v3.py
```

## 手动裁剪每条 episode 的头尾

第一步只做标注，不修改原数据。窗口同时显示腕部和第三视角相机，并自动把进度
保存到源 session 的 `meta/valid_ranges.json`：

```bash
python tools/annotate_lerobot_v3_valid_range.py \
  save/pick_and_place_the_black_block_lerobot_v3/SESSION_NAME
```

操作方法：

- 滑条或 `←/→`：定位，`J/L`：前后 10 帧，`U/O`：前后 100 帧。
- `Space`：播放/暂停。
- `[`：把当前帧设为保留的第一帧。
- `]`：把当前帧设为保留的最后一帧；JSON 中保存的 end 是下一帧索引。
- `S`：保存当前范围；`N`：保存并进入下一条；`P`：上一条；`R`：重置。
- 可以随时退出，之后用同一命令继续；程序会自动跳到第一条未标注 episode，
  也可用 `--episode N` 指定起点。

第二步先检查所有条目是否完成、统计会删除多少帧：

```bash
python tools/trim_lerobot_v3_by_valid_range.py \
  save/pick_and_place_the_black_block_lerobot_v3/SESSION_NAME \
  --dry-run
```

`--dry-run` 会扫描全部 episode。默认有效范围少于 10 帧，或者 JSON 中的
`valid_length`、`discard_head_frames`、`discard_tail_frames` 与 `[start, end)`
不一致时，会一次列出所有异常并返回非零状态，不会跳过异常条目。

确认后去掉 `--dry-run`，脚本会在源 session 同级生成 `SESSION_NAME_trimmed`。
源目录不修改；新数据重新连续编号，并同步裁剪数值字段和两路 RGB。输出视频仍为
AV1/yuv420p/GOP 2，默认使用 CRF 18，以降低从已有 AV1 解码后再次编码带来的画质损失。
转换中断时，完整 episode 会保留在 `SESSION_NAME_trimmed.partial`；修复报错后重新运行
完全相同的命令，会从最后一个已提交 episode 继续。程序不会跳过导致报错的 episode。
episode metadata 每条都会落盘，避免错误积累到 10 条之后才暴露。只有显式传入
`--overwrite` 时才会删除现有输出并从头重建。

## Rerun 可视化

新数据是 LeRobot v3 目录，不再把每条 episode 保存成 HDF5。先列出数据集中的 episode：

```bash
python scripts/visual_lerobot_v3_rerun.py \
  save/pick_and_place_rope_lerobot_v3/pick_and_place_rope_YYYYMMDD-HH-MM-SS \
  --list
```

可视化指定 episode（索引从 0 开始）：

```bash
python scripts/visual_lerobot_v3_rerun.py \
  save/pick_and_place_rope_lerobot_v3/pick_and_place_rope_YYYYMMDD-HH-MM-SS \
  --episode 0
```

脚本根据 LeRobot episode 元数据，从两路共享的长 MP4 中自动选择该 episode
的时间段，并显示两路 RGB、主从关节、主从 EEF、EEF delta action、原始关节
action、EEF 三维轨迹和传感器时间差。也可以加
`--save save/episode_000000.rrd` 保存成独立的 Rerun 文件。

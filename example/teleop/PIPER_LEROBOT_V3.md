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
- `observation.eef_pose`：从臂末端绝对位姿，`xyz+rpy`。
- `observation.leader_state`：主臂原始 6 关节目标和夹爪宽度。
- `observation.leader_eef_pose`：由主臂关节和 URDF 正运动学得到的绝对末端位姿。
- `action`：从臂当前 EEF 到主臂目标 EEF 的 `delta xyz + delta rotvec + 主臂夹爪宽度`。
- `action.joint_absolute`：未经变换的主臂绝对关节 action，便于以后重新定义训练 action。

本采集格式不保存深度。视频用 AV1 编码，文件大小会远小于把逐帧 RGB 数组直接塞进 HDF5；最终体积仍会随画面运动量、帧率和分辨率变化。

无硬件写盘测试：

```bash
HF_HOME=/tmp/hf_piper_lerobot_v3_test \
python example/teleop/test_piper_lerobot_v3.py
```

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

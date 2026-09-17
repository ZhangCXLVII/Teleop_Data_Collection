import time
import numpy as np
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, PiperFW

def make_arm(can_name):
    cfg = create_agx_arm_config(
        robot=ArmModel.PIPER,
        firmeware_version=PiperFW.V183,
        interface="socketcan",
        channel=can_name,
    )
    arm = AgxArmFactory.create_arm(cfg)
    arm.connect()
    while not arm.enable():
        time.sleep(0.1)
    return arm

print("1111111111111111111111111111")

master = make_arm("can_master")
slave = make_arm("can_slave")

# 主臂：官方零力拖动模式
master.set_leader_mode()
time.sleep(0.5)
master.restore_leader_drag_mode()

# 从臂：普通关节位置控制模式
slave.set_follower_mode()
slave.set_motion_mode("j")

time.sleep(0.5)
leader_msg = master.get_leader_joint_angles()
slave_msg = slave.get_joint_angles()
if leader_msg is None or slave_msg is None:
    raise RuntimeError("未收到主臂或从臂关节反馈")

q_master = np.asarray(leader_msg.msg, dtype=float)
q_slave = np.asarray(slave_msg.msg, dtype=float)
print("master:", np.round(q_master, 3))
print("slave: ", np.round(q_slave, 3))
print("max initial difference:", np.max(np.abs(q_master - q_slave)))

if np.max(np.abs(q_master - q_slave)) > 0.15:
    raise RuntimeError(
        "两臂初始姿态差距过大。请手动拖动主臂，使其姿态接近从臂，再重新运行。"
    )

input("确认左侧从臂工作空间清空；按 Enter 开始低速关节跟随。Ctrl-C 停止： ")

target = q_slave.copy()
rate_hz = 30.0
max_step = 0.03  # rad / cycle，限制从臂速度
try:
    while True:
        started = time.monotonic()
        msg = master.get_leader_joint_angles()
        if msg is None:
            continue
        q_master = np.asarray(msg.msg, dtype=float)
        if q_master.shape != (6,) or not np.all(np.isfinite(q_master)):
            continue

        target += np.clip(q_master - target, -max_step, max_step)
        slave.move_j(target.tolist())

        remain = 1 / rate_hz - (time.monotonic() - started)
        if remain > 0:
            time.sleep(remain)
except KeyboardInterrupt:
    print("\n已停止发送从臂命令。")

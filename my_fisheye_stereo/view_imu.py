#!/usr/bin/env python3
"""
打印 rosbag 里的 IMU 数据。
用法:
    python3 view_imu.py <bag_path> [--topic /imu_data_raw] [--head N] [--tail N]
"""
import argparse
import sys
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


def fmt_imu(t_ns, msg):
    a = msg.linear_acceleration  # type: ignore[attr-defined]
    w = msg.angular_velocity     # type: ignore[attr-defined]
    return (f"t={t_ns*1e-9:.6f}  "
            f"acc=[{a.x:+8.4f}, {a.y:+8.4f}, {a.z:+8.4f}]  "
            f"gyr=[{w.x:+8.4f}, {w.y:+8.4f}, {w.z:+8.4f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", help="rosbag (.bag) path")
    ap.add_argument("--topic", default="/imu_data_raw", help="IMU topic")
    ap.add_argument("--head", type=int, default=10, help="show first N msgs")
    ap.add_argument("--tail", type=int, default=10, help="show last N msgs")
    args = ap.parse_args()

    typestore = get_typestore(Stores.ROS1_NOETIC)

    accs, gyrs, ts = [], [], []
    head_lines, tail_lines = [], []

    with Reader(args.bag) as reader:
        conns = [c for c in reader.connections if c.topic == args.topic]
        if not conns:
            print(f"[ERR] topic {args.topic} not in bag. Available:")
            for c in reader.connections:
                print(f"  - {c.topic} ({c.msgtype})")
            sys.exit(1)

        msgtype = conns[0].msgtype
        print(f"=== Bag : {args.bag}")
        print(f"=== Topic: {args.topic}  ({msgtype})  msgs={conns[0].msgcount}")
        print(f"=== Duration: {(reader.end_time-reader.start_time)/1e9:.2f}s")
        print()

        n = conns[0].msgcount
        for i, (conn, t, raw) in enumerate(reader.messages(connections=conns)):
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            a = msg.linear_acceleration  # type: ignore[attr-defined]
            w = msg.angular_velocity     # type: ignore[attr-defined]
            accs.append([a.x, a.y, a.z])
            gyrs.append([w.x, w.y, w.z])
            ts.append(t)

            if i < args.head:
                head_lines.append(fmt_imu(t, msg))
            if i >= n - args.tail:
                tail_lines.append(fmt_imu(t, msg))

    accs = np.array(accs); gyrs = np.array(gyrs); ts = np.array(ts)

    print(f"--- 前 {args.head} 条 ---")
    for s in head_lines:
        print(s)
    print(f"\n--- 后 {args.tail} 条 ---")
    for s in tail_lines:
        print(s)

    # ---------- 统计 ----------
    dt = np.diff(ts) * 1e-9
    print("\n=== 频率 ===")
    print(f"  平均 dt = {dt.mean()*1000:.3f} ms  ->  {1.0/dt.mean():.2f} Hz")
    print(f"  dt min/max = {dt.min()*1000:.3f} / {dt.max()*1000:.3f} ms")

    print("\n=== 加速度 (m/s^2) 统计 ===")
    for i, ax in enumerate("xyz"):
        col = accs[:, i]
        print(f"  acc_{ax}: mean={col.mean():+8.4f}  std={col.std():.4f}  "
              f"min={col.min():+8.4f}  max={col.max():+8.4f}")
    norms = np.linalg.norm(accs, axis=1)
    print(f"  |acc|  : mean={norms.mean():.4f}  std={norms.std():.4f}  "
          f"min={norms.min():.4f}  max={norms.max():.4f}")

    print("\n=== 角速度 (rad/s) 统计 ===")
    for i, ax in enumerate("xyz"):
        col = gyrs[:, i]
        print(f"  gyr_{ax}: mean={col.mean():+8.4f}  std={col.std():.4f}  "
              f"min={col.min():+8.4f}  max={col.max():+8.4f}")

    # ---------- Z 轴方向诊断 ----------
    print("\n=== Z 轴朝向诊断 (假定开始/结束时近似静止) ===")
    az_head = accs[:min(200, len(accs)), 2].mean()
    az_tail = accs[-min(200, len(accs)):, 2].mean()
    print(f"  开头200帧 acc_z 均值 = {az_head:+.4f}")
    print(f"  结尾200帧 acc_z 均值 = {az_tail:+.4f}")
    if az_head > 8.5:
        print("  -> Z 轴朝上 (acc_z ≈ +9.81),符合 VINS-Fusion 要求 ✅")
    elif az_head < -8.5:
        print("  -> Z 轴朝下 (acc_z ≈ -9.81),与 VINS-Fusion 要求相反 ❌")
    else:
        print("  -> 重力可能不在 Z 轴方向(IMU 不水平),"
              "请单独把 IMU 平放静止再录一段确认。")


if __name__ == "__main__":
    main()

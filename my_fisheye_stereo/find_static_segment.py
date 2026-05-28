#!/usr/bin/env python3
"""
扫描 bag 文件,找出 IMU 静止段(acc/gyro 方差最小的窗口)。
建议拿这个时间戳作为 rosbag play -s 的起点。

用法:
    python3 find_static_segment.py /data/Calibration/xxx_vins.bag
"""
import rosbag
import numpy as np
import sys

def find_static(bag_path, imu_topic='/imu_data_raw',
                window_sec=1.0, slide_sec=0.2):
    times, accs, gyrs = [], [], []
    with rosbag.Bag(bag_path, 'r') as bag:
        for topic, msg, t in bag.read_messages(topics=[imu_topic]):
            times.append(msg.header.stamp.to_sec())
            accs.append([msg.linear_acceleration.x,
                         msg.linear_acceleration.y,
                         msg.linear_acceleration.z])
            gyrs.append([msg.angular_velocity.x,
                         msg.angular_velocity.y,
                         msg.angular_velocity.z])
    if not times:
        print(f"ERROR: no IMU on {imu_topic}")
        return
    times = np.array(times)
    accs  = np.array(accs)
    gyrs  = np.array(gyrs)

    t0 = times[0]
    rel = times - t0
    print(f"Bag: {bag_path}")
    print(f"IMU msgs: {len(times)}, duration: {rel[-1]:.2f}s\n")
    print(f"{'t_start':>8} {'t_end':>8} {'|gyro|std':>10} {'|acc|std':>10} {'mean|g|':>8}")
    print("-" * 50)

    best_score, best = float('inf'), None
    win = window_sec
    slide = slide_sec
    t_cur = 0.0
    while t_cur + win <= rel[-1]:
        mask = (rel >= t_cur) & (rel < t_cur + win)
        if mask.sum() < 50:
            t_cur += slide
            continue
        a = accs[mask]; g = gyrs[mask]
        gyro_std = np.linalg.norm(g.std(axis=0))
        acc_std  = np.linalg.norm(a.std(axis=0))
        acc_mag  = np.linalg.norm(a.mean(axis=0))
        # score: prefer low gyro/acc std
        score = gyro_std * 100 + acc_std
        marker = " ★" if score < best_score else ""
        print(f"{t_cur:8.2f} {t_cur+win:8.2f} {gyro_std:10.4f} {acc_std:10.4f} {acc_mag:8.3f}{marker}")
        if score < best_score:
            best_score = score
            best = (t_cur, gyro_std, acc_std, acc_mag)
        t_cur += slide

    if best:
        t_static, gs, as_, am = best
        print()
        print(f"=== 推荐静止段起点: t = {t_static:.2f}s ===")
        print(f"   |gyro|_std = {gs:.4f} rad/s  (应 < 0.005)")
        print(f"   |acc|_std  = {as_:.4f} m/s²  (应 < 0.05)")
        print(f"   |acc|_mean = {am:.3f}  (应 ≈ 9.81)")
        print()
        print(f"运行命令:")
        print(f"  rosbag play {bag_path} -s {t_static:.2f}")

    # 额外:报告整体 t=0-10s 的 IMU 均值(这就是真实零偏)
    early_mask = (rel >= 0.0) & (rel < 10.0)
    if early_mask.sum() > 100:
        print()
        print("=== 静止段 0-10s 的 IMU 真实零偏(均值)===")
        gyro_mean = gyrs[early_mask].mean(axis=0)
        acc_mean  = accs[early_mask].mean(axis=0)
        print(f"  gyro mean = [{gyro_mean[0]:+.5f}, {gyro_mean[1]:+.5f}, {gyro_mean[2]:+.5f}]  rad/s")
        print(f"           |bg| = {np.linalg.norm(gyro_mean):.5f}  (这就是真实陀螺零偏)")
        print(f"  acc mean  = [{acc_mean[0]:+.4f}, {acc_mean[1]:+.4f}, {acc_mean[2]:+.4f}]  m/s²")
        print(f"           |g| = {np.linalg.norm(acc_mean):.4f}  (减去重力后的剩余 = acc_bias)")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: find_static_segment.py <bag>")
        sys.exit(1)
    find_static(sys.argv[1])

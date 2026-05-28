#!/usr/bin/env python3
"""
preprocess_bag_0_5.py

Preprocess rosbag with 0.5x downsampling (1920x1200 -> 960x600):
  - Decompress CompressedImage -> raw grayscale Image
  - Downscale image by DOWNSCALE (default 2x, INTER_AREA)
  - Remap topic names to VINS-Fusion convention
  - (Optional) Rotate IMU axes from physical (X=down, Y=right, Z=back)
    to BRU (X=back, Y=right, Z=up), so that gravity is on -Z (acc_z ≈ +g).
    See APPLY_IMU_ROTATION below.

Input:  /fisheye/left/image_raw/compressed  (CompressedImage)
        /fisheye/right/image_raw/compressed (CompressedImage)
        /imu_data_raw                       (Imu)

Output: /cam0/image_raw  (mono8 Image, 960x600)
        /cam1/image_raw  (mono8 Image, 960x600)
        /imu_data_raw    (Imu, axis-rotated if APPLY_IMU_ROTATION=True)

NOTE: Camera intrinsics in cam0_mei_0_5.yaml/cam1_mei_0_5.yaml MUST be halved
      from the 1920x1200 calibration. Use get_vins_config_0_5.py to generate them.

================================================================
WARNING: APPLY_IMU_ROTATION changes the body coordinate frame!
================================================================
If you set APPLY_IMU_ROTATION=True, the IMU data in the output bag is
expressed in a NEW body frame (BRU instead of DRB). VINS-Fusion's
body_T_cam extrinsics in your YAML must reflect the SAME body frame,
otherwise camera-IMU geometry breaks by 90 deg and the optimizer will
silently absorb the error into the accelerometer bias.

You have two options to keep things consistent:

  (A) Re-run kalibr on the rotated bag.  kalibr will derive new
      T_cam_imu values that already match the BLD body frame.
      Then re-run get_vins_config_0_5.py to regenerate the YAML.
      ** Cleanest path, no manual matrix surgery. **

  (B) Keep the existing kalibr files and left-multiply the existing
      body_T_cam0/1 matrices in fisheye_stereo_imu_config_0_5.yaml by
      the SAME R_IMU defined below (4x4 form, translation = 0).
      This is mathematically equivalent to (A) but error-prone.

If you do NEITHER, you have a 90 deg extrinsic mismatch.  You have
been warned.
================================================================
"""

import rosbag
import cv2
import numpy as np
from cv_bridge import CvBridge
import sys
import os

# Downsample factor (1920x1200 -> 960x600)
DOWNSCALE = 2

# Skip the first N seconds of the bag (set via --skip-seconds CLI flag).
# Set in __main__ before process_bag() is called.
SKIP_SECONDS = 0.0

# Skip the first N seconds of the bag (set via --skip-seconds CLI flag).
# Set in __main__ before process_bag() is called.
SKIP_SECONDS = 0.0

# ============================================================
# IMU axis rotation (DRB -> BRU, i.e., Z-up)
# ============================================================
# Physical IMU mounting:        X=down,  Y=right, Z=back   (DRB)
# Desired output convention:    X=back,  Y=right, Z=up     (BRU, Z-up)
#
# Rotation matrix maps a vector v_old (in DRB) to v_new (in BRU):
#   v_new = R_IMU @ v_old
#
# Row interpretation:
#   new_x =  old_z   (back stays back)
#   new_y =  old_y   (right stays right)
#   new_z = -old_x   (down -> -up = up)
#
# Sanity check on user's static averAcc:
#   v_old = [-9.65, +0.21, -1.47]   (DRB: X-down dominant)
#   v_new = R_IMU @ v_old = [-1.47, +0.21, +9.65]   (Z-up:
#         gravity along -Z_new -> acc_z reads +9.65 ≈ +g.  OK)
#
# Determinant = +1 (proper rotation, NOT a reflection).
#
# !!! IMPORTANT !!!
# Whatever R_IMU you set here, get_vins_config_0_5.py MUST set the SAME
# rotation in R_NEW_OLD with APPLY_IMU_BODY_ROTATION = True.  Otherwise
# IMU body-frame and camera extrinsics are inconsistent.
APPLY_IMU_ROTATION = True
R_IMU = np.array([[0,  0,  1],
                  [0,  1,  0],
                  [-1, 0,  0]], dtype=float)


def rotate_imu_message(msg, R):
    """Rotate linear_acceleration, angular_velocity, and their covariances
    by 3x3 rotation R (in-place modification of msg)."""
    a = np.array([msg.linear_acceleration.x,
                  msg.linear_acceleration.y,
                  msg.linear_acceleration.z])
    w = np.array([msg.angular_velocity.x,
                  msg.angular_velocity.y,
                  msg.angular_velocity.z])
    a_new = R @ a
    w_new = R @ w
    msg.linear_acceleration.x = float(a_new[0])
    msg.linear_acceleration.y = float(a_new[1])
    msg.linear_acceleration.z = float(a_new[2])
    msg.angular_velocity.x = float(w_new[0])
    msg.angular_velocity.y = float(w_new[1])
    msg.angular_velocity.z = float(w_new[2])

    # Rotate 3x3 covariance matrices: Cov_new = R * Cov_old * R^T
    cov_a = np.array(msg.linear_acceleration_covariance, dtype=float).reshape(3, 3)
    if not np.allclose(cov_a, 0):
        cov_a_new = R @ cov_a @ R.T
        msg.linear_acceleration_covariance = list(cov_a_new.flatten())

    cov_w = np.array(msg.angular_velocity_covariance, dtype=float).reshape(3, 3)
    if not np.allclose(cov_w, 0):
        cov_w_new = R @ cov_w @ R.T
        msg.angular_velocity_covariance = list(cov_w_new.flatten())

    # NOTE: msg.orientation is typically unused by VINS-Fusion (it does its
    # own integration). We leave it as-is. If your downstream consumer DOES
    # use it, you should rotate the quaternion: q_new = q_R * q_old.
    return msg


def process_bag(input_bag_path, output_bag_path):
    bridge = CvBridge()

    # Topic mapping: input_compressed_topic -> output_raw_topic
    topic_map = {
        '/fisheye/left/image_raw/compressed': '/cam0/image_raw',
        '/fisheye/right/image_raw/compressed': '/cam1/image_raw',
    }

    # IMU topic (pass-through, no modification)
    imu_topic = '/imu_data_raw'

    # Topics to extract
    topics_to_read = list(topic_map.keys()) + [imu_topic]

    print(f"Input:  {input_bag_path}")
    print(f"Output: {output_bag_path}")
    print(f"Downsample: {DOWNSCALE}x  (1920x1200 -> {1920 // DOWNSCALE}x{1200 // DOWNSCALE})")
    print(f"\nTopic mapping:")
    for src, dst in topic_map.items():
        print(f"  {src}")
        print(f"    -> {dst} (decompress + grayscale + 0.5x resize)")
    if APPLY_IMU_ROTATION:
        print(f"  {imu_topic} -> {imu_topic}  (axis-rotated DRB -> BLD)")
        print(f"     R_IMU =")
        for row in R_IMU:
            print(f"       [{row[0]:+.0f}, {row[1]:+.0f}, {row[2]:+.0f}]")
        print(f"  *** REMINDER: body_T_cam in fisheye_stereo_imu_config_0_5.yaml")
        print(f"      MUST also be rotated, OR re-run kalibr on the output bag.")
        print(f"      Otherwise extrinsic mismatch is 90 deg. ***")
    else:
        print(f"  {imu_topic} -> {imu_topic} (pass-through)")
    print()

    # Get total message count for progress
    with rosbag.Bag(input_bag_path, 'r') as inbag:
        info = inbag.get_type_and_topic_info()
        total_msgs = sum(
            info.topics[t].message_count
            for t in topics_to_read
            if t in info.topics
        )

    processed = 0
    img_count = 0
    imu_count = 0
    skipped = 0

    with rosbag.Bag(input_bag_path, 'r') as inbag, \
         rosbag.Bag(output_bag_path, 'w') as outbag:

        # Determine bag start time so we can skip the first SKIP_SECONDS
        bag_start_t = None

        for topic, msg, t in inbag.read_messages(topics=topics_to_read):
            if bag_start_t is None:
                bag_start_t = t
            if SKIP_SECONDS > 0 and (t - bag_start_t).to_sec() < SKIP_SECONDS:
                skipped += 1
                continue

            # IMU: optionally rotate axes, then write
            if topic == imu_topic:
                if APPLY_IMU_ROTATION:
                    msg = rotate_imu_message(msg, R_IMU)
                outbag.write(imu_topic, msg, t)
                imu_count += 1

            # Compressed Image: decompress + grayscale + downsample
            elif topic in topic_map:
                try:
                    # Decompress
                    np_arr = np.frombuffer(msg.data, np.uint8)
                    cv_img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)

                    if cv_img is None:
                        print(f"  [WARN] Failed to decode image at t={t.to_sec():.3f}")
                        continue

                    # Convert to grayscale if needed
                    if len(cv_img.shape) == 3:
                        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                    else:
                        gray = cv_img

                    # Downscale by DOWNSCALE for better feature tracking with low-fps cameras.
                    # 1920x1200 -> 960x600
                    # Camera intrinsics in cam0_mei_0_5.yaml / cam1_mei_0_5.yaml are halved
                    # accordingly (gamma1, gamma2, u0, v0 all *= 0.5).
                    if DOWNSCALE > 1:
                        h, w = gray.shape[:2]
                        gray = cv2.resize(
                            gray,
                            (w // DOWNSCALE, h // DOWNSCALE),
                            interpolation=cv2.INTER_AREA,
                        )

                    # Create raw Image message
                    img_msg = bridge.cv2_to_imgmsg(gray, encoding="mono8")
                    img_msg.header = msg.header

                    # Write to output bag with remapped topic
                    out_topic = topic_map[topic]
                    outbag.write(out_topic, img_msg, t)
                    img_count += 1

                except Exception as e:
                    print(f"  [ERROR] {topic} at t={t.to_sec():.3f}: {e}")
                    continue

            processed += 1
            if processed % 500 == 0:
                pct = 100.0 * processed / total_msgs
                print(f"  Progress: {processed}/{total_msgs} ({pct:.1f}%) "
                      f"[img: {img_count}, imu: {imu_count}]")

    print(f"\nDone!")
    print(f"  Images converted: {img_count}  (downsampled {DOWNSCALE}x)")
    print(f"  IMU messages:     {imu_count}")
    if SKIP_SECONDS > 0:
        print(f"  Skipped first {SKIP_SECONDS:.2f}s : {skipped} msgs dropped")
    print(f"  Output size:      {os.path.getsize(output_bag_path) / 1e9:.2f} GB")
    print(f"  Output file:      {output_bag_path}")


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('input', nargs='?', default='/data/Calibration/20260528-115041.bag',
                    help='input bag path')
    ap.add_argument('output', nargs='?', default=None,
                    help='output bag path (default: <input>_vins_0_5.bag)')
    ap.add_argument('--skip-seconds', '-s', type=float, default=0.0,
                    help='Drop the first N seconds (useful when bag starts with '
                         'a long stationary segment that breaks VINS-Fusion SfM '
                         'initialization).  Default 0.')
    args = ap.parse_args()

    input_path = args.input
    if args.output:
        output_path = args.output
    else:
        base, ext = os.path.splitext(input_path)
        output_path = base + '_vins_0_5' + ext

    if not os.path.exists(input_path):
        print(f"ERROR: Input bag not found: {input_path}")
        sys.exit(1)

    SKIP_SECONDS = args.skip_seconds
    if SKIP_SECONDS > 0:
        print(f"\n*** SKIP_SECONDS = {SKIP_SECONDS:.2f} s "
              f"(dropping early stationary segment) ***\n")

    process_bag(input_path, output_path)

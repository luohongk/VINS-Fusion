#!/usr/bin/env python3
"""
Preprocess rosbag: decompress CompressedImage -> raw grayscale Image.
Also remap topic names to VINS-Fusion convention.

Input:  /fisheye/left/image_raw/compressed  (CompressedImage)
        /fisheye/right/image_raw/compressed (CompressedImage)
        /imu_data_raw                       (Imu)

Output: /cam0/image_raw  (mono8 Image)
        /cam1/image_raw  (mono8 Image)
        /imu_data_raw    (Imu, pass-through)
"""

import rosbag
import cv2
import numpy as np
from cv_bridge import CvBridge
import sys
import os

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
    print(f"\nTopic mapping:")
    for src, dst in topic_map.items():
        print(f"  {src}")
        print(f"    -> {dst} (decompress + grayscale)")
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

    with rosbag.Bag(input_bag_path, 'r') as inbag, \
         rosbag.Bag(output_bag_path, 'w') as outbag:

        for topic, msg, t in inbag.read_messages(topics=topics_to_read):
            # IMU: pass-through
            if topic == imu_topic:
                outbag.write(imu_topic, msg, t)
                imu_count += 1

            # Compressed Image: decompress + grayscale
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

                    # Keep original resolution 1920x1200 (no downsampling)
                    # Camera intrinsics in cam0_mei.yaml/cam1_mei.yaml are at 1920x1200.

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
    print(f"  Images converted: {img_count}")
    print(f"  IMU messages:     {imu_count}")
    print(f"  Output size:      {os.path.getsize(output_bag_path) / 1e9:.2f} GB")
    print(f"  Output file:      {output_bag_path}")


if __name__ == '__main__':
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
    elif len(sys.argv) == 2:
        input_path = sys.argv[1]
        base, ext = os.path.splitext(input_path)
        output_path = base + '_vins' + ext
    else:
        # Default paths
        input_path = '/data/Calibration/20260527-185910.bag'
        base, ext = os.path.splitext(input_path)
        output_path = base + '_vins' + ext

    if not os.path.exists(input_path):
        print(f"ERROR: Input bag not found: {input_path}")
        sys.exit(1)

    process_bag(input_path, output_path)

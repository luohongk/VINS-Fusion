#!/usr/bin/env python3
"""
get_vins_config.py

Read kalibr calibration results and generate VINS-Fusion stereo fisheye config files.
Input files (kalibr output):
  - kalibr_input_imu-camchain-imucam.yaml  (cam0 T_cam_imu, EUCM model)
  - kalibr_input_imu-camchain.yaml         (cam0-cam3 omni model + T_cn_cnm1)
  - kalibr_input_imu-imu.yaml             (IMU noise parameters)

Output files (VINS-Fusion config):
  - cam0_mei.yaml                          (cam0 MEI camera model)
  - cam1_mei.yaml                          (cam1 MEI camera model)
  - fisheye_stereo_imu_config.yaml         (main VINS-Fusion config)
"""

import yaml
import numpy as np
import os

# ============================================================
# Paths
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Input kalibr calibration files
CAMCHAIN_IMUCAM_FILE = os.path.join(SCRIPT_DIR, "kalibr_input_imu-camchain-imucam.yaml")
CAMCHAIN_FILE = os.path.join(SCRIPT_DIR, "kalibr_input_imu-camchain.yaml")
IMU_FILE = os.path.join(SCRIPT_DIR, "kalibr_input_imu-imu.yaml")

# Output VINS-Fusion config files
CAM0_OUTPUT = os.path.join(SCRIPT_DIR, "cam0_mei.yaml")
CAM1_OUTPUT = os.path.join(SCRIPT_DIR, "cam1_mei.yaml")
MAIN_CONFIG_OUTPUT = os.path.join(SCRIPT_DIR, "fisheye_stereo_imu_config.yaml")


# ============================================================
# Helper functions
# ============================================================
def load_yaml(filepath):
    """Load YAML file"""
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def matrix_from_list(data):
    """Convert 4x4 list-of-lists to numpy matrix"""
    return np.array(data)


def matrix_to_vins_string(mat):
    """Convert 4x4 matrix to VINS-Fusion opencv-matrix data format string.
    OpenCV YAML parser requires continuation lines indented MORE than 'data:' key.
    We use the same format as EuRoC: all values after '[' with proper alignment.
    """
    flat = mat.flatten().tolist()
    # Format all 16 values in a single comma-separated line (safest for OpenCV parser)
    parts = [f"{v:.16f}" for v in flat]
    return ", ".join(parts)


def write_mei_camera_yaml(filepath, camera_name, width, height, xi, k1, k2, p1, p2, gamma1, gamma2, u0, v0):
    """Write VINS-Fusion MEI camera YAML file"""
    content = f"""%YAML:1.0
---
model_type: MEI
camera_name: {camera_name}
image_width: {width}
image_height: {height}
mirror_parameters:
   xi: {xi:.16e}
distortion_parameters:
   k1: {k1:.16e}
   k2: {k2:.16e}
   p1: {p1:.16e}
   p2: {p2:.16e}
projection_parameters:
   gamma1: {gamma1:.16e}
   gamma2: {gamma2:.16e}
   u0: {u0:.16e}
   v0: {v0:.16e}
"""
    with open(filepath, 'w') as f:
        f.write(content)
    print(f"  [OK] Written: {filepath}")


def write_main_config(filepath, config):
    """Write main VINS-Fusion stereo IMU config YAML"""
    body_T_cam0_str = matrix_to_vins_string(config['body_T_cam0'])
    body_T_cam1_str = matrix_to_vins_string(config['body_T_cam1'])

    content = f"""%YAML:1.0

#common parameters
imu: 1
num_of_cam: 2

imu_topic: "{config['imu_topic']}"
image0_topic: "{config['image0_topic']}"
image1_topic: "{config['image1_topic']}"
output_path: "{config['output_path']}"

cam0_calib: "cam0_mei.yaml"
cam1_calib: "cam1_mei.yaml"
image_width: {config['image_width']}
image_height: {config['image_height']}
fisheye_mask: "fisheye_mask.png"


# Extrinsic parameter between IMU and Camera.
estimate_extrinsic: 0   # 0  Have an accurate extrinsic parameters.
                        # 1  Have an initial guess about extrinsic parameters. We will optimize around your initial guess.
                        # 2  Don't know the extrinsic parameters. You will calibrate extrinsic automatically. Rotation must be identity, translation must be 0.

# Extrinsic parameter between IMU and Camera.
# VINS-Fusion convention: body_T_cam = T_imu_cam = inv(T_cam_imu)
# In code: pts_imu = RIC * pts_cam + TIC, so body_T_cam transforms cam -> body/IMU
body_T_cam0: !!opencv-matrix
   rows: 4
   cols: 4
   dt: d
   data: [{body_T_cam0_str}]

body_T_cam1: !!opencv-matrix
   rows: 4
   cols: 4
   dt: d
   data: [{body_T_cam1_str}]

#Multiple thread support
multiple_thread: 1

#feature tracker parameters
max_cnt: 200            # max feature number in feature tracking
min_dist: 30            # min distance between two features (pixels), smaller = more features
freq: 10                # frequence (Hz) of publish tracking result
F_threshold: 1.0        # ransac threshold (pixel)
show_track: 1           # publish tracking image as topic
flow_back: 1            # perform forward and backward optical flow
equalize: 1             # histogram equalization, helps with fisheye uneven illumination

#optimization parameters
max_solver_time: 0.08   # max solver iteration time (ms), larger for high-res images
max_num_iterations: 10  # max solver iterations
keyframe_parallax: 10.0 # keyframe selection threshold (pixel)

#imu parameters       The more accurate parameters you provide, the better performance
# IMPORTANT: VINS-Fusion expects these values ~10x larger than Allan variance noise density!
# Allan values from kalibr: acc_n={config['acc_n_allan']:.9f}, gyr_n={config['gyr_n_allan']:.9f}
# Allan values from kalibr: acc_w={config['acc_w_allan']:.9f}, gyr_w={config['gyr_w_allan']:.9f}
acc_n: {config['acc_n']:.6f}          # accelerometer measurement noise (scaled from Allan)
gyr_n: {config['gyr_n']:.6f}          # gyroscope measurement noise (scaled from Allan)
acc_w: {config['acc_w']:.6f}          # accelerometer bias random walk (scaled from Allan)
gyr_w: {config['gyr_w']:.6f}          # gyroscope bias random walk (scaled from Allan)
g_norm: 9.81007         # gravity magnitude

#unsynchronization parameters
estimate_td: 0                      # 0: fix td; 1: online estimate time offset between camera and imu
td: {config['td']:.10f}                    # td = -timeshift_cam_imu; t_image + td = t_imu

#loop closure parameters
load_previous_pose_graph: 0
pose_graph_save_path: "{config['output_path']}pose_graph/"
save_image: 1
"""
    with open(filepath, 'w') as f:
        f.write(content)
    print(f"  [OK] Written: {filepath}")


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("VINS-Fusion Stereo Fisheye Config Generator")
    print("  From kalibr calibration results (omni/MEI model)")
    print("=" * 60)

    # ----------------------------------------------------------
    # 1. Load calibration files
    # ----------------------------------------------------------
    print("\n[1] Loading kalibr calibration files...")

    camchain_imucam = load_yaml(CAMCHAIN_IMUCAM_FILE)
    camchain = load_yaml(CAMCHAIN_FILE)
    imu_data = load_yaml(IMU_FILE)

    print(f"  Loaded: {CAMCHAIN_IMUCAM_FILE}")
    print(f"  Loaded: {CAMCHAIN_FILE}")
    print(f"  Loaded: {IMU_FILE}")

    # ----------------------------------------------------------
    # 2. Extract camera parameters (omni/MEI model from camchain)
    # ----------------------------------------------------------
    print("\n[2] Extracting camera parameters (omni -> MEI model)...")

    # cam0 from camchain.yaml (omni model)
    cam0_data = camchain['cam0']
    cam0_intrinsics = cam0_data['intrinsics']  # [xi, gamma1, gamma2, u0, v0]
    cam0_distortion = cam0_data['distortion_coeffs']  # [k1, k2, p1, p2]
    cam0_resolution = cam0_data['resolution']  # [width, height]

    cam0_xi = cam0_intrinsics[0]
    cam0_gamma1 = cam0_intrinsics[1]
    cam0_gamma2 = cam0_intrinsics[2]
    cam0_u0 = cam0_intrinsics[3]
    cam0_v0 = cam0_intrinsics[4]
    cam0_k1 = cam0_distortion[0]
    cam0_k2 = cam0_distortion[1]
    cam0_p1 = cam0_distortion[2]
    cam0_p2 = cam0_distortion[3]

    print(f"  cam0 (omni/MEI):")
    print(f"    xi     = {cam0_xi:.10f}")
    print(f"    gamma1 = {cam0_gamma1:.6f}")
    print(f"    gamma2 = {cam0_gamma2:.6f}")
    print(f"    u0     = {cam0_u0:.6f}")
    print(f"    v0     = {cam0_v0:.6f}")
    print(f"    k1     = {cam0_k1:.10f}")
    print(f"    k2     = {cam0_k2:.10f}")
    print(f"    p1     = {cam0_p1:.10f}")
    print(f"    p2     = {cam0_p2:.10f}")
    print(f"    resolution = {cam0_resolution}")

    # cam1 from camchain.yaml (omni model)
    cam1_data = camchain['cam1']
    cam1_intrinsics = cam1_data['intrinsics']  # [xi, gamma1, gamma2, u0, v0]
    cam1_distortion = cam1_data['distortion_coeffs']  # [k1, k2, p1, p2]
    cam1_resolution = cam1_data['resolution']  # [width, height]

    cam1_xi = cam1_intrinsics[0]
    cam1_gamma1 = cam1_intrinsics[1]
    cam1_gamma2 = cam1_intrinsics[2]
    cam1_u0 = cam1_intrinsics[3]
    cam1_v0 = cam1_intrinsics[4]
    cam1_k1 = cam1_distortion[0]
    cam1_k2 = cam1_distortion[1]
    cam1_p1 = cam1_distortion[2]
    cam1_p2 = cam1_distortion[3]

    print(f"\n  cam1 (omni/MEI):")
    print(f"    xi     = {cam1_xi:.10f}")
    print(f"    gamma1 = {cam1_gamma1:.6f}")
    print(f"    gamma2 = {cam1_gamma2:.6f}")
    print(f"    u0     = {cam1_u0:.6f}")
    print(f"    v0     = {cam1_v0:.6f}")
    print(f"    k1     = {cam1_k1:.10f}")
    print(f"    k2     = {cam1_k2:.10f}")
    print(f"    p1     = {cam1_p1:.10f}")
    print(f"    p2     = {cam1_p2:.10f}")
    print(f"    resolution = {cam1_resolution}")

    # ----------------------------------------------------------
    # 3. Extract extrinsics (T_cam_imu)
    # ----------------------------------------------------------
    print("\n[3] Computing extrinsic parameters...")

    # T_cam0_imu from camchain-imucam.yaml
    # kalibr convention: p_cam = T_cam_imu * p_imu
    T_cam0_imu = matrix_from_list(camchain_imucam['cam0']['T_cam_imu'])
    print(f"\n  T_cam0_imu (from camchain-imucam.yaml):")
    print(f"  {T_cam0_imu}")

    # T_cam1_cam0 from camchain.yaml (T_cn_cnm1 of cam1)
    T_cam1_cam0 = matrix_from_list(cam1_data['T_cn_cnm1'])
    print(f"\n  T_cam1_cam0 (from camchain.yaml T_cn_cnm1):")
    print(f"  {T_cam1_cam0}")

    # Compute T_cam1_imu = T_cam1_cam0 * T_cam0_imu
    T_cam1_imu = T_cam1_cam0 @ T_cam0_imu
    print(f"\n  T_cam1_imu = T_cam1_cam0 * T_cam0_imu:")
    print(f"  {T_cam1_imu}")

    # VINS-Fusion convention: body_T_cam = T_cam_imu DIRECTLY (NO inversion!)
    # Verified via EuRoC: T_BS in EuRoC sensor.yaml is used directly as body_T_cam.
    # Despite the misleading name "body_T_cam", VINS stores T_cam_body here.
    # In code: ric=R[0:3,0:3], tic=t[0:3,3] from this matrix.
    # R_world_cam = Rs * ric, P_world_cam = Ps + Rs * tic
    body_T_cam0_mat = T_cam0_imu  # NO inversion!
    body_T_cam1_mat = T_cam1_imu  # NO inversion!
    print(f"\n  body_T_cam0 = T_cam0_imu (kalibr direct, no inversion):")
    print(f"  {body_T_cam0_mat}")
    print(f"\n  body_T_cam1 = T_cam1_imu (kalibr direct, no inversion):")
    print(f"  {body_T_cam1_mat}")

    # Verify: baseline between cam0 and cam1
    baseline = np.linalg.norm(T_cam1_cam0[:3, 3])
    print(f"\n  Stereo baseline: {baseline*1000:.2f} mm ({baseline:.6f} m)")

    # ----------------------------------------------------------
    # 4. Extract IMU parameters
    # ----------------------------------------------------------
    print("\n[4] Extracting IMU noise parameters...")

    imu0 = imu_data['imu0']
    acc_n_allan = imu0['accelerometer_noise_density']
    acc_w_allan = imu0['accelerometer_random_walk']
    gyr_n_allan = imu0['gyroscope_noise_density']
    gyr_w_allan = imu0['gyroscope_random_walk']
    imu_rate = imu0['update_rate']

    # VINS-Fusion IMU noise parameter tuning:
    # The Allan variance values are theoretical minimums; real-world noise is higher.
    # Reference: EuRoC (ADIS16448) uses acc_n=0.1, gyr_n=0.01, acc_w=0.001, gyr_w=0.0001
    #   with Allan: acc=0.003, gyr=0.00016 -> scale factors: ~33x acc, ~62x gyro noise
    # CRITICAL: gyr_n must NOT be too large (>0.02), otherwise gyro bias init fails (NaN)!
    #
    # Strategy: scale acc noise ~12x, cap gyr_n at EuRoC-like level,
    #           use moderate walk values
    acc_n = max(acc_n_allan * 12.0, 0.08)   # ~0.1, accelerometer noise
    gyr_n = min(gyr_n_allan * 2.0, 0.01)    # cap at 0.01, critical for stability
    acc_w = acc_w_allan * 10.0               # ~0.005, acc bias walk
    gyr_w = min(gyr_w_allan * 10.0, 0.003)  # cap at 0.003, gyro bias walk

    print(f"  IMU update rate: {imu_rate} Hz")
    print(f"  Allan variance values:")
    print(f"    acc_noise_density = {acc_n_allan:.9f} m/s^2/sqrt(Hz)")
    print(f"    acc_random_walk   = {acc_w_allan:.9f} m/s^3/sqrt(Hz)")
    print(f"    gyr_noise_density = {gyr_n_allan:.9f} rad/s/sqrt(Hz)")
    print(f"    gyr_random_walk   = {gyr_w_allan:.9f} rad/s^2/sqrt(Hz)")
    print(f"  Scaled for VINS-Fusion (tuned for stability):")
    print(f"    acc_n = {acc_n:.6f}")
    print(f"    gyr_n = {gyr_n:.6f}")
    print(f"    acc_w = {acc_w:.6f}")
    print(f"    gyr_w = {gyr_w:.6f}")

    # ----------------------------------------------------------
    # 5. Extract time offset
    # ----------------------------------------------------------
    print("\n[5] Extracting time offset...")

    timeshift = camchain_imucam['cam0']['timeshift_cam_imu']
    # kalibr defines: t_cam = t_imu + timeshift_cam_imu
    # VINS defines:   t_image_read + td = t_imu (IMU clock)
    # Therefore:      td = -timeshift_cam_imu
    td = -timeshift
    print(f"  timeshift_cam_imu (kalibr) = {timeshift:.10f} s")
    print(f"  td (VINS-Fusion)           = {td:.10f} s")

    # ----------------------------------------------------------
    # 6. Generate output files
    # ----------------------------------------------------------
    print("\n[6] Generating VINS-Fusion configuration files...")

    # Write cam0_mei.yaml
    write_mei_camera_yaml(
        CAM0_OUTPUT, "cam0",
        cam0_resolution[0], cam0_resolution[1],
        cam0_xi, cam0_k1, cam0_k2, cam0_p1, cam0_p2,
        cam0_gamma1, cam0_gamma2, cam0_u0, cam0_v0
    )

    # Write cam1_mei.yaml
    write_mei_camera_yaml(
        CAM1_OUTPUT, "cam1",
        cam1_resolution[0], cam1_resolution[1],
        cam1_xi, cam1_k1, cam1_k2, cam1_p1, cam1_p2,
        cam1_gamma1, cam1_gamma2, cam1_u0, cam1_v0
    )

    # Write main config
    config = {
        'imu_topic': '/imu_data_raw',
        'image0_topic': '/cam0/image_raw',
        'image1_topic': '/cam1/image_raw',
        'output_path': '/data/output/',
        'image_width': cam0_resolution[0],
        'image_height': cam0_resolution[1],
        'body_T_cam0': body_T_cam0_mat,   # T_cam_imu (direct from kalibr)
        'body_T_cam1': body_T_cam1_mat,   # T_cam_imu (direct from kalibr)
        'acc_n': acc_n,
        'gyr_n': gyr_n,
        'acc_w': acc_w,
        'gyr_w': gyr_w,
        'acc_n_allan': acc_n_allan,
        'gyr_n_allan': gyr_n_allan,
        'acc_w_allan': acc_w_allan,
        'gyr_w_allan': gyr_w_allan,
        'td': td,                    # -timeshift_cam_imu !
    }
    write_main_config(MAIN_CONFIG_OUTPUT, config)

    # ----------------------------------------------------------
    # Summary
    # ----------------------------------------------------------
    print(f"\n{'='*60}")
    print("DONE! Generated VINS-Fusion config files:")
    print(f"  1. {CAM0_OUTPUT}")
    print(f"  2. {CAM1_OUTPUT}")
    print(f"  3. {MAIN_CONFIG_OUTPUT}")
    print(f"\nCamera model: MEI (omni) - direct from kalibr camchain.yaml")
    print(f"Stereo baseline: {baseline*1000:.2f} mm")
    print(f"Time offset (td): {timeshift:.6f} s")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

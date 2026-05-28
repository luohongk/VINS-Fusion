#!/usr/bin/env python3
"""
get_vins_config_0_5.py

Read kalibr calibration results (calibrated at 1920x1200) and generate
VINS-Fusion stereo fisheye config files for 0.5x DOWNSAMPLED images
(960x600), to match preprocess_bag_0_5.py output.

Scaling rules for MEI (Mei / omni) camera model under uniform image scale s:
  - image_width, image_height : multiplied by s
  - gamma1, gamma2            : multiplied by s   (focal length in pixels)
  - u0, v0                    : multiplied by s   (principal point in pixels)
  - xi                        : UNCHANGED         (dimensionless mirror param)
  - k1, k2, p1, p2            : UNCHANGED         (distortion coeffs are
                                                   functions of normalized
                                                   sphere coords, dimensionless)
  - body_T_cam (extrinsics)   : UNCHANGED         (metric units, not pixels)
  - IMU noise                 : UNCHANGED         (independent of image scale)
  - timeshift / td            : UNCHANGED

Input files (kalibr output, calibrated on 1920x1200 images):
  - kalibr_input_imu-camchain-imucam.yaml
  - kalibr_input_imu-camchain.yaml
  - kalibr_input_imu-imu.yaml

Output files (VINS-Fusion config, intrinsics scaled to 960x600):
  - cam0_mei_0_5.yaml
  - cam1_mei_0_5.yaml
  - fisheye_stereo_imu_config_0_5.yaml
"""

import yaml
import numpy as np
import os

# ============================================================
# Scale factor (must match preprocess_bag_0_5.py DOWNSCALE)
# ============================================================
# DOWNSCALE = 2 in preprocess_bag_0_5.py  ->  scale = 1 / DOWNSCALE = 0.5
SCALE = 0.5


# ============================================================
# IMU body-frame rotation (PATCH: X-down -> Z-up)
# ============================================================
# Physical IMU is mounted with its X axis pointing along gravity.
# We rotate the IMU body frame so that the new Z axis points UP
# (gravity along -Z), matching VINS-Fusion's "world Z up" assumption.
#
# This rotation is applied:
#   (a) inside preprocess_bag_0_5.py: acc_new = R_NEW_OLD * acc_old
#   (b) here, to body_T_cam:          M_new   = R_NEW_OLD * M_old (left-mul)
# Both halves MUST be consistent or extrinsics will be off by 90 deg.
#
# !!! THIS R_NEW_OLD MUST EQUAL R_IMU IN preprocess_bag_0_5.py !!!
#
# Choice: Ry(+90 deg).  Maps:
#   old_x (down)  -> -new_z (up)
#   old_y (right) ->  new_y
#   old_z (back)  ->  new_x
#
# Sanity: v_old=[-9.65, 0.21, -1.47]  ->  v_new=[-1.47, 0.21, +9.65]  (Z-up OK)
APPLY_IMU_BODY_ROTATION = True   # MUST be True if APPLY_IMU_ROTATION=True in preprocess
R_NEW_OLD = np.array([[0,  0,  1],
                      [0,  1,  0],
                      [-1, 0,  0]], dtype=float)


# ============================================================
# Paths
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Input kalibr calibration files
CAMCHAIN_IMUCAM_FILE = os.path.join(SCRIPT_DIR, "kalibr_input_imu-camchain-imucam.yaml")
CAMCHAIN_FILE = os.path.join(SCRIPT_DIR, "kalibr_input_imu-camchain.yaml")
IMU_FILE = os.path.join(SCRIPT_DIR, "kalibr_input_imu-imu.yaml")

# Output VINS-Fusion config files (0.5x scaled)
CAM0_OUTPUT = os.path.join(SCRIPT_DIR, "cam0_mei_0_5.yaml")
CAM1_OUTPUT = os.path.join(SCRIPT_DIR, "cam1_mei_0_5.yaml")
MAIN_CONFIG_OUTPUT = os.path.join(SCRIPT_DIR, "fisheye_stereo_imu_config_0_5.yaml")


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
    """Convert 4x4 matrix to VINS-Fusion opencv-matrix data format string."""
    flat = mat.flatten().tolist()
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

cam0_calib: "cam0_mei_0_5.yaml"
cam1_calib: "cam1_mei_0_5.yaml"
image_width: {config['image_width']}
image_height: {config['image_height']}
fisheye_mask: "fisheye_mask.png"


# Extrinsic parameter between IMU and Camera.
estimate_extrinsic: 0   # 0  Have an accurate extrinsic parameters.
                        # 1  Have an initial guess about extrinsic parameters. We will optimize around your initial guess.
                        # 2  Don't know the extrinsic parameters. You will calibrate extrinsic automatically. Rotation must be identity, translation must be 0.

# Extrinsic parameter between IMU and Camera.
# VINS-Fusion convention: body_T_cam transforms a point from CAMERA frame to
# IMU/body frame:   p_imu = body_T_cam * p_cam
# (verified in vins_estimator/src/factor/projection_factor.cpp:46).
# This is the INVERSE of kalibr's T_cam_imu, so the python script does
# np.linalg.inv(T_cam_imu) before writing here.
# Translation is metric (meters), so it is NOT affected by image downsampling.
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
# Image is downsampled 0.5x (960x600), so pixel-based thresholds are halved
# relative to the 1920x1200 config.
max_cnt: 200            # max feature number in feature tracking
min_dist: 15            # min distance between two features (pixels), halved for 960x600
freq: 10                # frequence (Hz) of publish tracking result
F_threshold: 1.0        # ransac threshold (pixel)
show_track: 1           # publish tracking image as topic
flow_back: 1            # perform forward and backward optical flow
equalize: 1             # histogram equalization, helps with fisheye uneven illumination

#optimization parameters
max_solver_time: 0.04   # max solver iteration time (s), smaller is OK at lower res
max_num_iterations: 10  # max solver iterations
keyframe_parallax: 5.0  # keyframe selection threshold (pixel), halved for 960x600

#imu parameters       The more accurate parameters you provide, the better performance
# IMU noise is independent of image scale.
# Allan values from kalibr: acc_n={config['acc_n_allan']:.9f}, gyr_n={config['gyr_n_allan']:.9f}
# Allan values from kalibr: acc_w={config['acc_w_allan']:.9f}, gyr_w={config['gyr_w_allan']:.9f}
acc_n: {config['acc_n']:.6f}          # accelerometer measurement noise (scaled from Allan)
gyr_n: {config['gyr_n']:.6f}          # gyroscope measurement noise (scaled from Allan)
acc_w: {config['acc_w']:.6f}          # accelerometer bias random walk (scaled from Allan)
gyr_w: {config['gyr_w']:.6f}          # gyroscope bias random walk (scaled from Allan)
g_norm: 9.81007         # gravity magnitude

#unsynchronization parameters
estimate_td: 0                      # 0: fix td; 1: online estimate time offset between camera and imu
td: {config['td']:.10f}                    # t_image + td = t_imu (= +kalibr.timeshift_cam_imu)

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
    print("VINS-Fusion Stereo Fisheye Config Generator (0.5x)")
    print(f"  Scaling intrinsics by SCALE = {SCALE}  (1920x1200 -> 960x600)")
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

    # ---- cam0 ----
    cam0_data = camchain['cam0']
    cam0_intrinsics = cam0_data['intrinsics']         # [xi, gamma1, gamma2, u0, v0]
    cam0_distortion = cam0_data['distortion_coeffs']  # [k1, k2, p1, p2]
    cam0_resolution = cam0_data['resolution']         # [width, height]

    # Original (1920x1200) intrinsics
    cam0_xi_orig     = cam0_intrinsics[0]
    cam0_gamma1_orig = cam0_intrinsics[1]
    cam0_gamma2_orig = cam0_intrinsics[2]
    cam0_u0_orig     = cam0_intrinsics[3]
    cam0_v0_orig     = cam0_intrinsics[4]
    cam0_k1 = cam0_distortion[0]
    cam0_k2 = cam0_distortion[1]
    cam0_p1 = cam0_distortion[2]
    cam0_p2 = cam0_distortion[3]

    # Scaled (960x600) intrinsics
    cam0_xi     = cam0_xi_orig                  # unchanged (dimensionless)
    cam0_gamma1 = cam0_gamma1_orig * SCALE
    cam0_gamma2 = cam0_gamma2_orig * SCALE
    cam0_u0     = cam0_u0_orig     * SCALE
    cam0_v0     = cam0_v0_orig     * SCALE
    cam0_w_scaled = int(round(cam0_resolution[0] * SCALE))
    cam0_h_scaled = int(round(cam0_resolution[1] * SCALE))

    print(f"  cam0 (omni/MEI) original 1920x1200:")
    print(f"    xi={cam0_xi_orig:.10f}  gamma1={cam0_gamma1_orig:.4f}  "
          f"gamma2={cam0_gamma2_orig:.4f}  u0={cam0_u0_orig:.4f}  v0={cam0_v0_orig:.4f}")
    print(f"    k1={cam0_k1:.6e}  k2={cam0_k2:.6e}  p1={cam0_p1:.6e}  p2={cam0_p2:.6e}")
    print(f"    resolution={cam0_resolution}")
    print(f"  cam0 scaled to {cam0_w_scaled}x{cam0_h_scaled} (SCALE={SCALE}):")
    print(f"    xi={cam0_xi:.10f}  gamma1={cam0_gamma1:.4f}  "
          f"gamma2={cam0_gamma2:.4f}  u0={cam0_u0:.4f}  v0={cam0_v0:.4f}")

    # ---- cam1 ----
    cam1_data = camchain['cam1']
    cam1_intrinsics = cam1_data['intrinsics']
    cam1_distortion = cam1_data['distortion_coeffs']
    cam1_resolution = cam1_data['resolution']

    cam1_xi_orig     = cam1_intrinsics[0]
    cam1_gamma1_orig = cam1_intrinsics[1]
    cam1_gamma2_orig = cam1_intrinsics[2]
    cam1_u0_orig     = cam1_intrinsics[3]
    cam1_v0_orig     = cam1_intrinsics[4]
    cam1_k1 = cam1_distortion[0]
    cam1_k2 = cam1_distortion[1]
    cam1_p1 = cam1_distortion[2]
    cam1_p2 = cam1_distortion[3]

    cam1_xi     = cam1_xi_orig
    cam1_gamma1 = cam1_gamma1_orig * SCALE
    cam1_gamma2 = cam1_gamma2_orig * SCALE
    cam1_u0     = cam1_u0_orig     * SCALE
    cam1_v0     = cam1_v0_orig     * SCALE
    cam1_w_scaled = int(round(cam1_resolution[0] * SCALE))
    cam1_h_scaled = int(round(cam1_resolution[1] * SCALE))

    print(f"\n  cam1 (omni/MEI) original 1920x1200:")
    print(f"    xi={cam1_xi_orig:.10f}  gamma1={cam1_gamma1_orig:.4f}  "
          f"gamma2={cam1_gamma2_orig:.4f}  u0={cam1_u0_orig:.4f}  v0={cam1_v0_orig:.4f}")
    print(f"    k1={cam1_k1:.6e}  k2={cam1_k2:.6e}  p1={cam1_p1:.6e}  p2={cam1_p2:.6e}")
    print(f"    resolution={cam1_resolution}")
    print(f"  cam1 scaled to {cam1_w_scaled}x{cam1_h_scaled} (SCALE={SCALE}):")
    print(f"    xi={cam1_xi:.10f}  gamma1={cam1_gamma1:.4f}  "
          f"gamma2={cam1_gamma2:.4f}  u0={cam1_u0:.4f}  v0={cam1_v0:.4f}")

    # ----------------------------------------------------------
    # 3. Extract extrinsics (T_cam_imu)  -- NOT scaled (metric units)
    # ----------------------------------------------------------
    print("\n[3] Computing extrinsic parameters (NOT scaled, metric units)...")

    T_cam0_imu = matrix_from_list(camchain_imucam['cam0']['T_cam_imu'])
    print(f"\n  T_cam0_imu (from camchain-imucam.yaml):")
    print(f"  {T_cam0_imu}")

    T_cam1_cam0 = matrix_from_list(cam1_data['T_cn_cnm1'])
    print(f"\n  T_cam1_cam0 (from camchain.yaml T_cn_cnm1):")
    print(f"  {T_cam1_cam0}")

    T_cam1_imu = T_cam1_cam0 @ T_cam0_imu
    print(f"\n  T_cam1_imu = T_cam1_cam0 * T_cam0_imu:")
    print(f"  {T_cam1_imu}")

    # VINS-Fusion convention (verified from source code
    # vins_estimator/src/factor/projection_factor.cpp line 46:
    #     pts_imu = qic * pts_camera + tic
    # ): body_T_cam transforms a point from the camera frame to the body/IMU
    # frame, i.e.  p_imu = body_T_cam * p_cam.
    # kalibr's T_cam_imu is the OPPOSITE direction (p_cam = T_cam_imu * p_imu),
    # so we MUST invert it.
    body_T_cam0_mat = np.linalg.inv(T_cam0_imu)
    body_T_cam1_mat = np.linalg.inv(T_cam1_imu)

    # === [PATCH] Rotate body frame to match Estimator::inputIMU() ===
    # If we pre-rotate the IMU readings by R_NEW_OLD inside inputIMU(),
    # the camera extrinsics must be left-multiplied by the same rotation
    # (in 4x4 form, with translation = 0) to keep body<->cam geometry intact.
    if APPLY_IMU_BODY_ROTATION:
        R4 = np.eye(4)
        R4[:3, :3] = R_NEW_OLD
        body_T_cam0_mat = R4 @ body_T_cam0_mat
        body_T_cam1_mat = R4 @ body_T_cam1_mat
        print(f"\n  [PATCH] APPLY_IMU_BODY_ROTATION = True")
        print(f"  R_NEW_OLD =\n{R_NEW_OLD}")
        print(f"\n  body_T_cam0 (rotated):\n{body_T_cam0_mat}")
        print(f"\n  body_T_cam1 (rotated):\n{body_T_cam1_mat}")
    # ================================================================

    baseline = np.linalg.norm(T_cam1_cam0[:3, 3])
    print(f"\n  Stereo baseline: {baseline*1000:.2f} mm ({baseline:.6f} m)")

    # ----------------------------------------------------------
    # 4. Extract IMU parameters  -- independent of image scale
    # ----------------------------------------------------------
    print("\n[4] Extracting IMU noise parameters (independent of image scale)...")

    imu0 = imu_data['imu0']
    acc_n_allan = imu0['accelerometer_noise_density']
    acc_w_allan = imu0['accelerometer_random_walk']
    gyr_n_allan = imu0['gyroscope_noise_density']
    gyr_w_allan = imu0['gyroscope_random_walk']
    imu_rate = imu0['update_rate']

    # Same tuning strategy as get_vins_config.py
    acc_n = max(acc_n_allan * 12.0, 0.08)
    gyr_n = min(gyr_n_allan * 2.0, 0.01)
    acc_w = acc_w_allan * 10.0
    gyr_w = min(gyr_w_allan * 10.0, 0.003)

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
    # VINS-Fusion convention (verified: estimator.cpp:1710 + euroc YAML L66):
    #   t_imu = t_cam + td             ("readed image clock + td = IMU clock")
    # kalibr convention:
    #   t_imu = t_cam + timeshift_cam_imu
    # => td = +timeshift_cam_imu  (SAME sign, NOT negated).
    td = timeshift
    print(f"  timeshift_cam_imu (kalibr) = {timeshift:.10f} s")
    print(f"  td (VINS-Fusion)           = {td:.10f} s")

    # ----------------------------------------------------------
    # 6. Generate output files
    # ----------------------------------------------------------
    print("\n[6] Generating VINS-Fusion configuration files (0.5x)...")

    # ---- 6a. Fisheye mask: ensure size matches downsampled images ----
    # VINS-Fusion's feature_tracker does cv::bitwise_and(image, mask) WITHOUT
    # auto-resize.  If the mask is the original 1920x1200 but images are
    # downsampled to 960x600, the AND triggers undefined behavior and feature
    # tracking silently dies (typical symptom: ~0 long_track features,
    # massive outliers_removed, runaway bias estimate).
    mask_path = os.path.join(SCRIPT_DIR, "fisheye_mask.png")
    if os.path.exists(mask_path):
        try:
            import cv2
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"  [WARN] Could not read {mask_path}; skipping mask check.")
            elif mask.shape != (cam0_h_scaled, cam0_w_scaled):
                bak = mask_path + f".{mask.shape[1]}x{mask.shape[0]}.bak"
                if not os.path.exists(bak):
                    import shutil
                    shutil.copy(mask_path, bak)
                    print(f"  [MASK] backup -> {bak}")
                mask_new = cv2.resize(
                    mask,
                    (cam0_w_scaled, cam0_h_scaled),
                    interpolation=cv2.INTER_NEAREST,
                )
                mask_new = (mask_new > 127).astype("uint8") * 255
                cv2.imwrite(mask_path, mask_new)
                print(f"  [MASK] resized {mask.shape} -> "
                      f"{mask_new.shape} (matches image {cam0_w_scaled}x{cam0_h_scaled})")
            else:
                print(f"  [MASK] OK, size already matches "
                      f"{cam0_w_scaled}x{cam0_h_scaled}")
        except ImportError:
            print(f"  [WARN] cv2 not available; cannot check fisheye_mask size.")
    else:
        print(f"  [WARN] {mask_path} not found; VINS will run without mask.")

    # cam0_mei_0_5.yaml
    write_mei_camera_yaml(
        CAM0_OUTPUT, "cam0",
        cam0_w_scaled, cam0_h_scaled,
        cam0_xi, cam0_k1, cam0_k2, cam0_p1, cam0_p2,
        cam0_gamma1, cam0_gamma2, cam0_u0, cam0_v0,
    )

    # cam1_mei_0_5.yaml
    write_mei_camera_yaml(
        CAM1_OUTPUT, "cam1",
        cam1_w_scaled, cam1_h_scaled,
        cam1_xi, cam1_k1, cam1_k2, cam1_p1, cam1_p2,
        cam1_gamma1, cam1_gamma2, cam1_u0, cam1_v0,
    )

    # Main config (image_width/height also scaled)
    config = {
        'imu_topic':    '/imu_data_raw',
        'image0_topic': '/cam0/image_raw',
        'image1_topic': '/cam1/image_raw',
        'output_path':  '/data/output/',
        'image_width':  cam0_w_scaled,
        'image_height': cam0_h_scaled,
        'body_T_cam0':  body_T_cam0_mat,
        'body_T_cam1':  body_T_cam1_mat,
        'acc_n': acc_n,
        'gyr_n': gyr_n,
        'acc_w': acc_w,
        'gyr_w': gyr_w,
        'acc_n_allan': acc_n_allan,
        'gyr_n_allan': gyr_n_allan,
        'acc_w_allan': acc_w_allan,
        'gyr_w_allan': gyr_w_allan,
        'td': td,
    }
    write_main_config(MAIN_CONFIG_OUTPUT, config)

    # ----------------------------------------------------------
    # Summary
    # ----------------------------------------------------------
    print(f"\n{'='*60}")
    print("DONE! Generated VINS-Fusion config files (0.5x scale):")
    print(f"  1. {CAM0_OUTPUT}")
    print(f"  2. {CAM1_OUTPUT}")
    print(f"  3. {MAIN_CONFIG_OUTPUT}")
    print(f"\nCamera model: MEI (omni)")
    print(f"Image size:        {cam0_w_scaled} x {cam0_h_scaled}  (scaled by {SCALE} from "
          f"{cam0_resolution[0]}x{cam0_resolution[1]})")
    print(f"Stereo baseline:   {baseline*1000:.2f} mm  (unchanged)")
    print(f"Time offset (td):  {td:.6f} s  (unchanged)")
    print(f"\nUse with: preprocess_bag_0_5.py  (DOWNSCALE = {int(round(1.0 / SCALE))})")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

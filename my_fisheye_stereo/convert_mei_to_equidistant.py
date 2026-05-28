#!/usr/bin/env python3
"""
convert_mei_to_equidistant.py

从 kalibr 输出的 camchain.yaml (omni/MEI 模型) 转换为 VINS-Fusion 的 KANNALA_BRANDT (equidistant) 模型。

原理:
  1. 在图像上均匀采样像素点
  2. 用 MEI 模型 liftProjective 将像素反投影为 3D 射线
  3. 用 equidistant 模型投影公式将 3D 射线投影回像素
  4. 最小二乘拟合 equidistant 参数，使投影结果与原始像素误差最小

输入: kalibr_input_imu-camchain.yaml (omni + radtan)
输出: cam0_equidistant.yaml, cam1_equidistant.yaml (KANNALA_BRANDT)
"""

import yaml
import numpy as np
from scipy.optimize import least_squares
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CAMCHAIN_FILE = os.path.join(SCRIPT_DIR, "kalibr_input_imu-camchain.yaml")


# ============================================================
# MEI (omni) model: liftProjective (pixel -> 3D ray)
# ============================================================
def mei_unproject(u, v, xi, gamma1, gamma2, u0, v0, k1, k2, p1, p2):
    """
    MEI/omni 模型反投影: 像素 -> 3D 单位射线
    对应 VINS-Fusion CataCamera::liftProjective()
    """
    # Step 1: 去焦距和主点
    mx_d = (u - u0) / gamma1
    my_d = (v - v0) / gamma2

    # Step 2: 迭代去畸变 (radtan, 8次迭代)
    mx_u, my_u = mx_d, my_d
    for _ in range(8):
        r2 = mx_u * mx_u + my_u * my_u
        r4 = r2 * r2
        radDist = k1 * r2 + k2 * r4
        dx = mx_u * radDist + 2 * p1 * mx_u * my_u + p2 * (r2 + 2 * mx_u * mx_u)
        dy = my_u * radDist + p1 * (r2 + 2 * my_u * my_u) + 2 * p2 * mx_u * my_u
        mx_u = mx_d - dx
        my_u = my_d - dy

    # Step 3: 反镜像投影 -> 3D射线
    rho2 = mx_u * mx_u + my_u * my_u
    inner = 1.0 + (1.0 - xi * xi) * rho2
    if inner < 0:
        return None  # 超出有效范围，会产生 NaN

    denom = xi + np.sqrt(inner)
    pz = 1.0 - xi * (rho2 + 1.0) / denom

    # 归一化为单位向量
    norm = np.sqrt(mx_u * mx_u + my_u * my_u + pz * pz)
    if norm < 1e-10:
        return None
    return np.array([mx_u / norm, my_u / norm, pz / norm])


# ============================================================
# Equidistant (Kannala-Brandt) model: 投影 (3D ray -> pixel)
# ============================================================
def equidistant_project(point_3d, k2, k3, k4, k5, mu, mv, u0, v0):
    """
    Equidistant/Kannala-Brandt 投影: 3D单位射线 -> 像素
    对应 VINS-Fusion EquidistantCamera::spaceToPlane()
    """
    x, y, z = point_3d
    r = np.sqrt(x ** 2 + y ** 2)

    if r < 1e-10:
        return np.array([u0, v0])

    theta = np.arctan2(r, z)
    theta2 = theta * theta
    # r(theta) = theta * (1 + k2*θ² + k3*θ⁴ + k4*θ⁶ + k5*θ⁸)
    theta_d = theta * (1 + k2 * theta2 + k3 * theta2 ** 2 + k4 * theta2 ** 3 + k5 * theta2 ** 4)

    u = mu * theta_d * x / r + u0
    v = mv * theta_d * y / r + v0
    return np.array([u, v])


# ============================================================
# 转换: MEI -> Equidistant
# ============================================================
def convert_mei_to_equidistant(xi, gamma1, gamma2, u0, v0, k1, k2, p1, p2, width, height, cam_name, step=15):
    """
    采样图像像素，用 MEI 反投影得到 3D 射线，然后拟合 equidistant 模型参数。
    """
    print(f"\n  [{cam_name}] MEI -> Equidistant 转换")
    print(f"    MEI params: xi={xi:.6f}, gamma1={gamma1:.2f}, gamma2={gamma2:.2f}")
    print(f"    distortion: k1={k1:.6f}, k2={k2:.6f}, p1={p1:.8f}, p2={p2:.8f}")
    print(f"    resolution: {width}x{height}, sample step={step}")

    # Step 1: 采样并反投影
    points_3d = []
    pixels = []

    for u in range(step, width - step + 1, step):
        for v in range(step, height - step + 1, step):
            ray = mei_unproject(u, v, xi, gamma1, gamma2, u0, v0, k1, k2, p1, p2)
            if ray is not None:
                points_3d.append(ray)
                pixels.append([u, v])

    points_3d = np.array(points_3d)
    pixels = np.array(pixels, dtype=float)

    total_possible = ((width - 2 * step) // step + 1) * ((height - 2 * step) // step + 1)
    print(f"    有效采样点: {len(points_3d)}/{total_possible} ({100.0 * len(points_3d) / total_possible:.1f}%)")

    # 计算 FOV 范围
    thetas = np.degrees(np.arctan2(np.sqrt(points_3d[:, 0] ** 2 + points_3d[:, 1] ** 2), points_3d[:, 2]))
    print(f"    FOV range: {thetas.min():.1f}° ~ {thetas.max():.1f}°")

    # Step 2: 最小二乘拟合 equidistant 参数
    # 初始猜测: k2~k5=0, mu/mv≈gamma/3 (MEI焦距和equidistant焦距的大致比例), u0/v0不变
    x0 = [0.0, 0.0, 0.0, 0.0, gamma1 * 0.33, gamma2 * 0.33, u0, v0]

    def residuals(params):
        k2_, k3_, k4_, k5_, mu_, mv_, u0_, v0_ = params
        res = []
        for i, pt in enumerate(points_3d):
            px_eq = equidistant_project(pt, k2_, k3_, k4_, k5_, mu_, mv_, u0_, v0_)
            res.append(px_eq[0] - pixels[i, 0])
            res.append(px_eq[1] - pixels[i, 1])
        return np.array(res)

    result = least_squares(residuals, x0, method='lm', ftol=1e-15, xtol=1e-15, max_nfev=20000)

    k2_f, k3_f, k4_f, k5_f, mu_f, mv_f, u0_f, v0_f = result.x

    # 计算拟合误差
    res = result.fun.reshape(-1, 2)
    errors = np.sqrt(np.sum(res ** 2, axis=1))
    print(f"    拟合结果:")
    print(f"      k2={k2_f:.12f}, k3={k3_f:.12f}")
    print(f"      k4={k4_f:.12f}, k5={k5_f:.12f}")
    print(f"      mu={mu_f:.6f}, mv={mv_f:.6f}")
    print(f"      u0={u0_f:.6f}, v0={v0_f:.6f}")
    print(f"    拟合精度: mean={errors.mean():.4f}px, max={errors.max():.4f}px, std={errors.std():.4f}px")

    return result.x, errors


def write_equidistant_yaml(filepath, cam_name, width, height, params):
    """写入 VINS-Fusion KANNALA_BRANDT 格式的相机配置文件"""
    k2, k3, k4, k5, mu, mv, u0, v0 = params
    content = f"""%YAML:1.0
---
model_type: KANNALA_BRANDT
camera_name: {cam_name}
image_width: {width}
image_height: {height}
projection_parameters:
   k2: {k2:.16e}
   k3: {k3:.16e}
   k4: {k4:.16e}
   k5: {k5:.16e}
   mu: {mu:.16e}
   mv: {mv:.16e}
   u0: {u0:.16e}
   v0: {v0:.16e}
"""
    with open(filepath, 'w') as f:
        f.write(content)
    print(f"    写入: {filepath}")


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("MEI (omni) -> Equidistant (KANNALA_BRANDT) 转换工具")
    print(f"输入: {CAMCHAIN_FILE}")
    print("=" * 60)

    # 加载 kalibr camchain
    with open(CAMCHAIN_FILE, 'r') as f:
        camchain = yaml.safe_load(f)

    # 转换 cam0 和 cam1
    for cam_name in ['cam0', 'cam1']:
        cam_data = camchain[cam_name]

        # 检查模型类型
        if cam_data['camera_model'] != 'omni':
            print(f"  [SKIP] {cam_name}: camera_model={cam_data['camera_model']} (不是 omni)")
            continue

        # 提取参数
        intrinsics = cam_data['intrinsics']  # [xi, gamma1, gamma2, u0, v0]
        distortion = cam_data['distortion_coeffs']  # [k1, k2, p1, p2]
        resolution = cam_data['resolution']  # [width, height]

        xi = intrinsics[0]
        gamma1 = intrinsics[1]
        gamma2 = intrinsics[2]
        u0 = intrinsics[3]
        v0 = intrinsics[4]
        k1 = distortion[0]
        k2 = distortion[1]
        p1 = distortion[2]
        p2 = distortion[3]
        width, height = resolution[0], resolution[1]

        # 执行转换
        params, errors = convert_mei_to_equidistant(
            xi, gamma1, gamma2, u0, v0, k1, k2, p1, p2,
            width, height, cam_name
        )

        # 写入文件
        output_path = os.path.join(SCRIPT_DIR, f"{cam_name}_equidistant.yaml")
        write_equidistant_yaml(output_path, cam_name, width, height, params)

    print(f"\n{'=' * 60}")
    print("完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()

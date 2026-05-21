#!/usr/bin/env python3
"""
DS (Double Sphere) model -> Equidistant (Kannala-Brandt) model converter.
V2: Samples in PIXEL SPACE across entire image to ensure full FOV coverage.

DS model params: [alpha, xi, fx, fy, cx, cy]
Equidistant model params: [k2, k3, k4, k5, mu(fx), mv(fy), u0(cx), v0(cy)]
"""

import numpy as np
from scipy.optimize import least_squares
import os
import sys


# ============================================================
# DS Model: unproject pixel -> 3D ray
# ============================================================
def ds_unproject(u, v, alpha, xi, fx, fy, cx, cy):
    """Double Sphere unprojection: pixel -> 3D unit ray"""
    mx = (u - cx) / fx
    my = (v - cy) / fy
    r2 = mx**2 + my**2

    beta1 = 1 - (2*alpha - 1) * r2
    if beta1 < 0:
        return None

    mz = (1 - alpha**2 * r2) / (alpha * np.sqrt(beta1) + 1 - alpha)

    mz2_r2 = mz**2 + r2
    inner = mz**2 + (1 - xi**2) * r2
    if inner < 0:
        return None

    lam = (mz * xi + np.sqrt(inner)) / mz2_r2

    px = lam * mx
    py = lam * my
    pz = lam * mz - xi

    norm = np.sqrt(px**2 + py**2 + pz**2)
    if norm < 1e-10:
        return None
    return np.array([px/norm, py/norm, pz/norm])


# ============================================================
# DS Model: project 3D point -> pixel
# ============================================================
def ds_project(point_3d, alpha, xi, fx, fy, cx, cy):
    """Double Sphere projection: 3D -> 2D"""
    x, y, z = point_3d
    d1 = np.sqrt(x**2 + y**2 + z**2)
    d2 = np.sqrt(x**2 + y**2 + (xi * d1 + z)**2)
    denom = alpha * d2 + (1 - alpha) * (xi * d1 + z)
    if denom <= 0:
        return None
    u = fx * x / denom + cx
    v = fy * y / denom + cy
    return np.array([u, v])


# ============================================================
# Equidistant (Kannala-Brandt) Model: project 3D point -> pixel
# ============================================================
def equidistant_project(point_3d, k2, k3, k4, k5, mu, mv, u0, v0):
    """Equidistant (Kannala-Brandt) projection: 3D -> 2D"""
    x, y, z = point_3d
    r = np.sqrt(x**2 + y**2)

    if r < 1e-10:
        return np.array([u0, v0])

    theta = np.arctan2(r, z)
    theta2 = theta * theta
    # r(theta) = theta + k2*theta^3 + k3*theta^5 + k4*theta^7 + k5*theta^9
    theta_d = theta * (1 + k2*theta2 + k3*theta2**2 + k4*theta2**3 + k5*theta2**4)

    u = mu * theta_d * x / r + u0
    v = mv * theta_d * y / r + v0
    return np.array([u, v])


# ============================================================
# Generate sample points by sampling PIXELS across entire image
# ============================================================
def generate_samples_from_pixels(alpha, xi, fx, fy, cx, cy, width, height, step=20):
    """
    Sample pixels uniformly across the image, unproject via DS model.
    Returns (3D_rays, pixel_coordinates) pairs.
    """
    points_3d = []
    pixels = []

    for u in range(0, width + 1, step):
        for v in range(0, height + 1, step):
            ray = ds_unproject(u, v, alpha, xi, fx, fy, cx, cy)
            if ray is not None:
                points_3d.append(ray)
                pixels.append([u, v])

    return np.array(points_3d), np.array(pixels, dtype=float)


# ============================================================
# Fitting: minimize reprojection error
# ============================================================
def fitting_residuals(params, points_3d, pixels_target):
    """Residuals between equidistant projection and target pixels"""
    k2, k3, k4, k5, mu, mv, u0, v0 = params

    residuals = []
    for i, pt in enumerate(points_3d):
        px_eq = equidistant_project(pt, k2, k3, k4, k5, mu, mv, u0, v0)
        residuals.append(px_eq[0] - pixels_target[i, 0])
        residuals.append(px_eq[1] - pixels_target[i, 1])

    return np.array(residuals)


def convert_ds_to_equidistant(alpha, xi, fx, fy, cx, cy, width, height):
    """
    Convert DS model parameters to Equidistant model parameters.
    Samples across the FULL image to ensure complete FOV coverage.
    """
    print(f"\n{'='*60}")
    print(f"DS params: alpha={alpha:.6f}, xi={xi:.6f}")
    print(f"           fx={fx:.4f}, fy={fy:.4f}, cx={cx:.4f}, cy={cy:.4f}")
    print(f"           resolution: {width}x{height}")
    print(f"{'='*60}")

    # Sample across entire image (pixel grid with step=15 for dense coverage)
    points_3d, pixels_ds = generate_samples_from_pixels(
        alpha, xi, fx, fy, cx, cy, width, height, step=15
    )

    print(f"Sample points (full image coverage): {len(points_3d)}")

    # Compute max theta to show FOV coverage
    thetas = np.array([np.degrees(np.arctan2(np.sqrt(p[0]**2+p[1]**2), p[2])) for p in points_3d])
    print(f"Theta range: {thetas.min():.1f} - {thetas.max():.1f} degrees")

    # Initial guess
    x0 = [0.0, 0.0, 0.0, 0.0, fx * 0.6, fy * 0.6, cx, cy]

    # Optimize
    result = least_squares(
        fitting_residuals, x0,
        args=(points_3d, pixels_ds),
        method='lm',
        ftol=1e-15,
        xtol=1e-15,
        max_nfev=20000
    )

    k2, k3, k4, k5, mu, mv, u0, v0 = result.x

    # Compute reprojection error statistics
    residuals = result.fun.reshape(-1, 2)
    errors = np.sqrt(np.sum(residuals**2, axis=1))

    # Error by region
    center_mask = thetas < 60
    mid_mask = (thetas >= 60) & (thetas < 80)
    edge_mask = thetas >= 80

    print(f"\nFitting results:")
    print(f"  k2 = {k2:.12f}")
    print(f"  k3 = {k3:.12f}")
    print(f"  k4 = {k4:.12f}")
    print(f"  k5 = {k5:.12f}")
    print(f"  mu (fx) = {mu:.6f}")
    print(f"  mv (fy) = {mv:.6f}")
    print(f"  u0 (cx) = {u0:.6f}")
    print(f"  v0 (cy) = {v0:.6f}")
    print(f"\nReprojection error (full image):")
    print(f"  Mean:   {errors.mean():.4f} px")
    print(f"  Max:    {errors.max():.4f} px")
    print(f"  Std:    {errors.std():.4f} px")
    print(f"\n  By region:")
    print(f"    Center (0-60°):  mean={errors[center_mask].mean():.4f}, max={errors[center_mask].max():.4f} px")
    if mid_mask.any():
        print(f"    Mid (60-80°):    mean={errors[mid_mask].mean():.4f}, max={errors[mid_mask].max():.4f} px")
    if edge_mask.any():
        print(f"    Edge (80°+):     mean={errors[edge_mask].mean():.4f}, max={errors[edge_mask].max():.4f} px")

    return (k2, k3, k4, k5, mu, mv, u0, v0), {
        'mean': errors.mean(),
        'max': errors.max(),
        'std': errors.std()
    }


def write_vins_yaml(filename, camera_name, width, height, k2, k3, k4, k5, mu, mv, u0, v0):
    """Write VINS-Fusion compatible camera YAML file"""
    content = f"""%YAML:1.0
---
model_type: KANNALA_BRANDT
camera_name: {camera_name}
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
    with open(filename, 'w') as f:
        f.write(content)
    print(f"  Written: {filename}")


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    cameras = {
        'cam0': {
            'alpha': -0.23364497358594552,
            'xi': 0.6035872601775801,
            'fx': 476.38309093541045,
            'fy': 476.2207829993349,
            'cx': 959.6829946757995,
            'cy': 597.4571318099408,
            'width': 1920,
            'height': 1200,
        },
        'cam1': {
            'alpha': -0.23846742235230067,
            'xi': 0.6022693275063251,
            'fx': 475.251629757826,
            'fy': 474.8473221921194,
            'cx': 962.7073375235475,
            'cy': 602.8668531662987,
            'width': 1920,
            'height': 1200,
        },
    }

    output_dir = '/home/lhk/workspace/VINS-Fusion/my_fisheye_stereo'

    print("=" * 60)
    print("DS -> Equidistant (Kannala-Brandt) Conversion V2")
    print("Full-image pixel sampling for complete FOV coverage")
    print("=" * 60)

    for cam_name, params in cameras.items():
        eq_params, errors = convert_ds_to_equidistant(
            params['alpha'], params['xi'],
            params['fx'], params['fy'],
            params['cx'], params['cy'],
            params['width'], params['height']
        )

        k2, k3, k4, k5, mu, mv, u0, v0 = eq_params

        output_file = os.path.join(output_dir, f'{cam_name}_equidistant.yaml')
        write_vins_yaml(
            output_file, cam_name,
            params['width'], params['height'],
            k2, k3, k4, k5, mu, mv, u0, v0
        )

    print(f"\n{'='*60}")
    print("Done! Updated camera config files.")
    print(f"{'='*60}")

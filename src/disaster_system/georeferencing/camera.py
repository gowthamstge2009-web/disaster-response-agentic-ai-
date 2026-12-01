"""Pinhole camera intrinsics, Brown-Conrady undistortion, and ray construction."""

from __future__ import annotations

import numpy as np

from disaster_system.models import CameraIntrinsics


def _unpack_distortion(coeffs: list[float]) -> tuple[float, float, float, float, float]:
    k1 = float(coeffs[0]) if len(coeffs) > 0 else 0.0
    k2 = float(coeffs[1]) if len(coeffs) > 1 else 0.0
    p1 = float(coeffs[2]) if len(coeffs) > 2 else 0.0
    p2 = float(coeffs[3]) if len(coeffs) > 3 else 0.0
    k3 = float(coeffs[4]) if len(coeffs) > 4 else 0.0
    return k1, k2, p1, p2, k3


def undistort_pixel(
    u: float,
    v: float,
    camera: CameraIntrinsics,
    iterations: int = 8,
) -> tuple[float, float]:
    """Undistort image pixel (u, v) to normalized camera coordinates (x_u, y_u).

    Why iterative fixed-point inversion instead of calling cv2.undistortPoints per box:
    It avoids OpenCV matrix allocation overhead per detection and keeps the math
    transparent, pure-Python/NumPy, and verifiable against forward distortion.
    """
    x_d = (u - camera.cx) / camera.fx
    y_d = (v - camera.cy) / camera.fy
    k1, k2, p1, p2, k3 = _unpack_distortion(camera.distortion_coeffs)

    if k1 == 0.0 and k2 == 0.0 and p1 == 0.0 and p2 == 0.0 and k3 == 0.0:
        return x_d, y_d

    x = x_d
    y = y_d
    for _ in range(iterations):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        if abs(radial) < 1e-8:
            break
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (x_d - dx) / radial
        y = (y_d - dy) / radial
    return float(x), float(y)


def distort_normalized(
    x_u: float,
    y_u: float,
    camera: CameraIntrinsics,
) -> tuple[float, float]:
    """Apply forward Brown-Conrady distortion and return pixel (u, v)."""
    k1, k2, p1, p2, k3 = _unpack_distortion(camera.distortion_coeffs)
    r2 = x_u * x_u + y_u * y_u
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    x_d = x_u * radial + 2.0 * p1 * x_u * y_u + p2 * (r2 + 2.0 * x_u * x_u)
    y_d = y_u * radial + p1 * (r2 + 2.0 * y_u * y_u) + 2.0 * p2 * x_u * y_u
    u = camera.fx * x_d + camera.cx
    v = camera.fy * y_d + camera.cy
    return float(u), float(v)


def pixel_to_camera_ray(u: float, v: float, camera: CameraIntrinsics) -> np.ndarray:
    """Convert pixel (u, v) to a unit ray in OpenCV camera frame (+x right, +y down, +z fwd)."""
    x_u, y_u = undistort_pixel(u, v, camera)
    ray = np.array([x_u, y_u, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(ray))
    return ray / norm


def world_ray_to_pixel(ray_cam: np.ndarray, camera: CameraIntrinsics) -> tuple[float, float] | None:
    """Project a 3D camera-frame direction/point back into pixel coordinates (u, v)."""
    z = float(ray_cam[2])
    if z <= 1e-6:
        return None
    x_u = float(ray_cam[0]) / z
    y_u = float(ray_cam[1]) / z
    return distort_normalized(x_u, y_u, camera)

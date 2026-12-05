# SPDX-License-Identifier: Apache-2.0
"""Camera conventions of the released MIKU conditioning images."""

import math

import numpy as np


def view_matrix(elevation, azimuth, distance, center=None):
    # Float32 trig is deliberate: its sign at the poles fixes the camera roll.
    radians = np.float32(np.pi / 180.0)
    e, a = np.float32(elevation) * radians, np.float32(azimuth) * radians
    outward = np.array(
        [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], dtype=np.float32
    )
    target = (
        np.zeros(3, dtype=np.float32)
        if center is None
        else np.asarray(center, dtype=np.float32)
    )
    eye = target + np.float32(distance) * outward
    forward = -outward / np.linalg.norm(outward)
    right = np.cross(forward, np.array([0, 0, 1], dtype=np.float32))
    if np.linalg.norm(right) < 1e-12:
        raise ValueError("Camera has no defined horizontal axis")
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    basis = np.stack((right, up, -forward))
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3], matrix[:3, 3] = basis, -(basis @ eye)
    return matrix


def perspective(fov=30, aspect=1, near=0.01, far=100):
    tangent = math.tan(math.radians(fov) / 2.0)
    return np.array(
        [
            [1 / (tangent * aspect), 0, 0, 0],
            [0, 1 / tangent, 0, 0],
            [0, 0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
            [0, 0, -1, 0],
        ],
        dtype=np.float32,
    )


def orthographic(scale=1.2):
    left, right, bottom, top, near, far = (
        -scale * 0.5,
        scale * 0.5,
        -scale * 0.5,
        scale * 0.5,
        0.1,
        100,
    )
    matrix = np.eye(4, dtype=np.float32)
    matrix[0, 0], matrix[1, 1], matrix[2, 2] = (
        2 / (right - left),
        2 / (top - bottom),
        -2 / (far - near),
    )
    matrix[2, 3] = -(far + near) / (far - near)
    return matrix

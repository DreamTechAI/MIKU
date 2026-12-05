# SPDX-License-Identifier: Apache-2.0
"""Ordered vertex diffusion followed by OpenCV texture-hole filling.

The directed edge ordering, float32 accumulation and texel rounding are part
of the release compatibility contract. No compiled MaterialMVP module is used.
"""

import math

import cv2
import numpy as np
from numba import njit


@njit(cache=True)
def _vertex_fill(image, mask, positions, uv, faces, uv_faces):
    height, width, channels = image.shape
    count = len(positions)
    corners = faces.ravel()
    uv_corners = uv_faces.ravel()
    texels = np.empty((len(uv), 2), dtype=np.int64)
    for i in range(len(uv)):
        # C++ round uses half-away-from-zero, including the float32 U product.
        u = np.float64(np.float32(uv[i, 0] * np.float32(width - 1)))
        v = (1.0 - np.float64(uv[i, 1])) * (height - 1)
        texels[i, 0] = int(math.floor(v + 0.5))
        texels[i, 1] = int(math.floor(u + 0.5))

    degree = np.zeros(count, dtype=np.int64)
    for vertex in corners:
        degree[vertex] += 1
    offsets = np.zeros(count + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(degree)
    cursor = offsets[:-1].copy()
    neighbors = np.empty(len(corners), dtype=np.int64)
    edge_weights = np.empty(len(corners), dtype=np.float32)
    for face in faces:
        for k in range(3):
            src, dst = face[k], face[(k + 1) % 3]
            edge = cursor[src]
            neighbors[edge] = dst
            delta = positions[src] - positions[dst]
            dx, dy, dz = (
                np.float64(delta[0]),
                np.float64(delta[1]),
                np.float64(delta[2]),
            )
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            inverse = np.float32(1.0 / max(distance, 1e-4))
            edge_weights[edge] = np.float32(inverse * inverse)
            cursor[src] += 1

    colors = np.zeros((count, channels), dtype=np.float32)
    known = np.zeros(count, dtype=np.bool_)
    pending = np.empty(len(corners), dtype=np.int64)
    pending_count = 0
    for k in range(len(corners)):
        vertex = corners[k]
        row, col = texels[uv_corners[k]]
        if mask[row, col] > 0:
            known[vertex] = True
            colors[vertex] = image[row, col]
        else:
            pending[pending_count] = vertex
            pending_count += 1

    # Revisit in face-corner order, retaining duplicates. Updates are in-place.
    remaining_passes, previous_missing = 2, 0
    while remaining_passes > 0:
        missing = 0
        for j in range(pending_count):
            vertex = pending[j]
            total = np.float32(0)
            summed = np.zeros(channels, dtype=np.float32)
            for edge in range(offsets[vertex], offsets[vertex + 1]):
                neighbor = neighbors[edge]
                if known[neighbor]:
                    weight = edge_weights[edge]
                    for channel in range(channels):
                        product = np.float32(colors[neighbor, channel] * weight)
                        summed[channel] = np.float32(summed[channel] + product)
                    total = np.float32(total + weight)
            if total > 0:
                for channel in range(channels):
                    colors[vertex, channel] = np.float32(summed[channel] / total)
                known[vertex] = True
            else:
                missing += 1
        remaining_passes += -1 if missing == previous_missing else 1
        previous_missing = missing

    result, filled = image.copy(), mask.copy()
    for k in range(len(corners)):
        vertex = corners[k]
        if known[vertex]:
            row, col = texels[uv_corners[k]]
            result[row, col] = colors[vertex]
            filled[row, col] = 255
    return result, filled


def vertex_fill(texture, mask, positions, uv, faces, uv_faces):
    """Return new arrays; never mutate the caller's texture or coverage mask."""
    texture = np.ascontiguousarray(texture, dtype=np.float32)
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    # The released native reader ignored ndarray strides. Reproduce its
    # physical storage order explicitly, without an unsafe raw-pointer read.
    positions = np.asarray(positions, dtype=np.float32)
    positions = np.ascontiguousarray(
        positions.ravel(order="K").reshape(positions.shape)
    )
    uv = np.ascontiguousarray(uv, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    uv_faces = np.ascontiguousarray(uv_faces, dtype=np.int32)
    if texture.ndim != 3 or mask.shape != texture.shape[:2]:
        raise ValueError("Texture and coverage dimensions do not match")
    if not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv > 1):
        raise ValueError("UV coordinates must be finite and in [0, 1]")
    if faces.shape != uv_faces.shape or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Vertex and UV triangle arrays must have equal [F, 3] shapes")
    if faces.size and (
        faces.min() < 0
        or faces.max() >= len(positions)
        or uv_faces.min() < 0
        or uv_faces.max() >= len(uv)
    ):
        raise ValueError("Triangle index outside mesh arrays")
    return _vertex_fill(texture, mask, positions, uv, faces, uv_faces)


def fill_texture(texture, mask, mesh=None):
    if mesh is not None:
        positions, faces, uv, uv_faces = mesh
        texture, mask = vertex_fill(texture, mask, positions, uv, faces, uv_faces)
    return cv2.inpaint((texture * 255).astype(np.uint8), 255 - mask, 3, cv2.INPAINT_NS)

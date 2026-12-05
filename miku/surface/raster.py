# SPDX-License-Identifier: Apache-2.0
"""Lazy loading for the MIKU visibility kernel; no model downloads."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def native_module():
    from torch.utils.cpp_extension import load

    native = Path(__file__).with_name("native")
    return load(
        "miku_surface_visibility",
        sources=[str(native / name) for name in ("bindings.cpp", "visibility.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
    )


def rasterize(clip, triangles, size):
    clip = clip.reshape(-1, 4).to(dtype=torch.float32).contiguous()
    triangles = triangles.to(dtype=torch.int32).contiguous()
    return native_module().render(clip, triangles, int(size[0]), int(size[1]))


def interpolate(attributes, face_ids, weights, triangles):
    attributes = attributes.reshape(-1, attributes.shape[-1])
    rows = face_ids.long() - 1
    rows = rows.clamp_min(0)
    if not len(triangles):
        return attributes.new_zeros((*face_ids.shape, attributes.shape[-1]))
    corners = attributes[triangles.long()[rows]]
    return (weights[..., None] * corners).sum(dim=-2)

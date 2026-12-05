# SPDX-License-Identifier: Apache-2.0
"""Reusable image-to-atlas sampling plans and ordered view compositing."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh


@dataclass
class SamplingPlan:
    shape: tuple
    texels: torch.Tensor
    corners: tuple
    fraction_x: torch.Tensor
    fraction_y: torch.Tensor
    confidence: torch.Tensor
    boundary: torch.Tensor

    def sample(self, image):
        if not isinstance(image, torch.Tensor):
            from PIL import Image

            image = (
                np.asarray(image) / 255.0
                if isinstance(image, Image.Image)
                else np.asarray(image)
            )
            image = torch.tensor(image)
        if image.ndim == 2:
            image = image[..., None]
        image = image.float().to(self.texels.device)
        channels = image.shape[-1]
        pixels = image.reshape(-1, channels)
        ul, ur, ll, lr = (pixels[index] for index in self.corners)
        x, y = self.fraction_x, self.fraction_y
        values = (ul * (1 - x) + ur * x) * (1 - y) + (ll * (1 - x) + lr * x) * y
        output = torch.zeros((*self.shape, channels), device=image.device).reshape(
            -1, channels
        )
        output[self.texels] = values
        return output.reshape(*self.shape, channels), self.confidence, self.boundary


def projection_plan(
    renderer, elevation, azimuth, resolution, distance=None, center=None
):
    """Compute geometry once; albedo and MR use exactly the same samples."""
    device = renderer.device
    world_to_camera = renderer.get_view_matrix(elevation, azimuth, distance, center)
    matrix = torch.from_numpy(world_to_camera).to(device)
    vertices = renderer.vtx_pos
    homogeneous = torch.cat(
        (vertices, torch.ones((len(vertices), 1), device=device)), dim=1
    )
    camera4 = homogeneous @ matrix.T
    projection = torch.from_numpy(renderer.camera_proj_mat).to(device)
    clip = (camera4 @ projection.T)[None]
    camera3 = camera4[:, :3] / camera4[:, 3:4]
    raster, _ = renderer.raster_rasterize(clip, renderer.pos_idx, resolution)
    silhouette = torch.clamp(raster[..., -1:], 0, 1)[0]
    tri = camera3[renderer.pos_idx.long()]
    face_normal = F.normalize(
        torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1
    )
    normal = trimesh.geometry.mean_vertex_normals(
        len(vertices), renderer.pos_idx.cpu(), face_normal.cpu()
    )
    normal = torch.from_numpy(normal).float().to(device).contiguous()
    normals = renderer.raster_interpolate(normal[None], raster, renderer.pos_idx)[0][0]
    depth = renderer.raster_interpolate(
        camera3[:, 2].reshape(1, -1, 1).contiguous(), raster, renderer.pos_idx
    )[0][0]
    if not torch.any(silhouette > 0):
        # Empty views contribute no texels; avoid max/min on empty tensors.
        empty = torch.empty(0, device=device, dtype=torch.long)
        blank = torch.zeros((*renderer.texture_size, 1), device=device)
        return SamplingPlan(
            renderer.texture_size,
            empty,
            (empty,) * 4,
            blank.reshape(-1, 1)[:0],
            blank.reshape(-1, 1)[:0],
            blank,
            blank.reshape(-1),
        )
    near = depth[silhouette > 0].min()
    far = depth[silhouette > 0].max()
    normalized = (depth - near) / (far - near).clamp_min(1e-8)
    depth_bytes = ((normalized * silhouette).cpu().numpy() * 255).astype(np.uint8)
    edges = torch.from_numpy(cv2.Canny(depth_bytes, 30, 80)).to(device).float() / 255.0
    edges = edges[..., None]
    camera_pixels = renderer.raster_interpolate(
        camera3[None], raster, renderer.pos_idx
    )[0]
    confidence = F.cosine_similarity(
        -camera_pixels.reshape(-1, 3), normals.reshape(-1, 3)
    ).reshape(*resolution, 1)
    confidence[confidence < np.cos(renderer.bake_angle_thres / 180 * np.pi)] = 0
    radius = renderer.bake_unreliable_kernel_size
    if radius > 0:
        kernel = torch.ones(
            (1, 1, 2 * radius + 1, 2 * radius + 1), dtype=torch.float32, device=device
        )
        hidden = F.conv2d(
            1.0 - silhouette.permute(2, 0, 1)[None].float(), kernel, padding=radius
        )
        silhouette = (1.0 - (hidden > 0).float())[0].permute(1, 2, 0)
        edges = (
            (F.conv2d(edges.permute(2, 0, 1)[None], kernel, padding=radius) > 0)
            .float()[0]
            .permute(1, 2, 0)
        )
        silhouette = silhouette * (edges < 0.5)
    confidence[silhouette == 0] = 0

    atlas_camera = renderer.tex_position @ matrix.to(renderer.tex_position).T
    atlas_clip = atlas_camera @ projection.to(atlas_camera).T
    ndc = atlas_clip[:, :2] / atlas_clip[:, 3:4].clamp_min(1e-8)
    height, width = resolution
    x = (ndc[:, 0].clamp(-1, 1) * 0.5 + 0.5) * (width - 1)
    y = (ndc[:, 1].clamp(-1, 1) * 0.5 + 0.5) * (height - 1)
    ix, iy = x.long().clamp(0, width - 1), y.long().clamp(0, height - 1)
    pixels = iy * width + ix
    weights = confidence.reshape(-1)[pixels]
    usable = (
        (torch.abs(atlas_camera[:, 2] - depth.reshape(-1)[pixels]) < 3e-3)
        & (silhouette.reshape(-1)[pixels] * weights > 0)
        & (ndc[:, 0] <= 1)
        & (ndc[:, 0] >= -1)
        & (ndc[:, 1] <= 1)
        & (ndc[:, 1] >= -1)
    )
    valid = torch.where(usable)[0]
    x_fraction, y_fraction = (x - ix)[valid, None], (y - iy)[valid, None]
    ix, iy = ix[valid], iy[valid]
    right, bottom = (ix + 1).clamp(0, width - 1), (iy + 1).clamp(0, height - 1)
    locations = (
        renderer.tex_grid[valid, 0] * renderer.texture_size[1]
        + renderer.tex_grid[valid, 1]
    )
    atlas_weights = torch.zeros((*renderer.texture_size, 1), device=device)
    atlas_weights.reshape(-1)[locations] = weights[valid]
    atlas_edges = torch.zeros(renderer.texture_size, device=device).reshape(-1)
    atlas_edges[locations] = edges.reshape(-1)[pixels[valid]]
    return SamplingPlan(
        renderer.texture_size,
        locations,
        (
            pixels[valid],
            iy * width + right,
            bottom * width + ix,
            bottom * width + right,
        ),
        x_fraction,
        y_fraction,
        atlas_weights,
        atlas_edges,
    )


def compose_views(textures, confidence):
    """Preserve view order and the release's 99% redundant-view rule."""
    if not textures or len(textures) != len(confidence):
        raise ValueError("Need equal nonempty texture and confidence lists")
    total = torch.zeros_like(textures[0])
    weight_sum = torch.zeros_like(confidence[0])
    for image, weight in zip(textures, confidence):
        covered = weight > 0
        visible = covered.sum()
        overlap = (covered * (weight_sum > 0)).sum()
        if overlap / visible > 0.99:
            continue
        total += image * weight
        weight_sum += weight
    return total / weight_sum.clamp_min(1e-8), weight_sum > 1e-8

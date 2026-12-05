# SPDX-License-Identifier: Apache-2.0
"""MIKU conditioning renderer and texture projection state.

No imports from DifferentiableRenderer or custom_rasterizer are used here.
Mesh state is rebuilt per asset; projection plans are shared by albedo and MR.
"""

from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from PIL import Image

from . import camera, raster
from .baking import compose_views, projection_plan
from .export import save_mesh
from .inpaint import fill_texture


def dimensions(value):
    return (int(value), int(value)) if isinstance(value, (int, float)) else tuple(value)


class SurfaceRenderer:
    def __init__(
        self,
        *,
        camera_distance=4.5,
        camera_type="perspective",
        default_resolution=1024,
        texture_size=2048,
        bake_mode="back_sample",
        raster_mode="cr",
        device="cuda",
        coordinate_system="miku",
        shader_type="vertex",
        **unused,
    ):
        if coordinate_system != "miku":
            raise ValueError("SurfaceRenderer implements MIKU coordinates")
        if raster_mode not in ("cr", "miku"):
            raise ValueError("SurfaceRenderer requires the MIKU visibility kernel")
        self.device, self.coordinate_system = device, coordinate_system
        self.camera_distance, self.camera_type = camera_distance, camera_type
        self.default_resolution, self.texture_size = (
            dimensions(default_resolution),
            dimensions(texture_size),
        )
        self.bake_mode, self.bake_angle_thres = bake_mode, 75
        self.set_boundary_unreliable_scale(2)
        self._plans = {}
        if camera_type == "perspective":
            self.camera_proj_mat = camera.perspective(
                aspect=self.default_resolution[1] / self.default_resolution[0]
            )
            self.camera_proj_mat[1, 1] *= -1
        elif camera_type == "orth":
            self.camera_proj_mat = camera.orthographic()
        else:
            raise ValueError(f"Unknown camera type: {camera_type}")

    def get_view_matrix(self, elev, azim, camera_distance=None, center=None):
        return camera.view_matrix(
            elev,
            azim,
            self.camera_distance if camera_distance is None else camera_distance,
            center,
        )

    def _create_view_state(self, config):
        matrix = self.get_view_matrix(
            config.elev,
            config.azim,
            getattr(config, "camera_distance", None),
            getattr(config, "center", None),
        )
        homogeneous = torch.cat(
            (self.vtx_pos, torch.ones((len(self.vtx_pos), 1), device=self.device)),
            dim=1,
        )
        camera_points = homogeneous @ torch.from_numpy(matrix).to(self.device).T
        clip = (
            camera_points @ torch.from_numpy(self.camera_proj_mat).to(self.device).T
        )[None]
        size = getattr(config, "resolution", None)
        return SimpleNamespace(
            pos_camera=camera_points,
            pos_clip=clip,
            resolution=self.default_resolution if size is None else dimensions(size),
        )

    def raster_rasterize(self, pos, tri, resolution):
        ids, weights = raster.rasterize(pos, tri, resolution)
        return torch.cat((weights, ids[..., None]), dim=-1)[None], None

    def raster_interpolate(self, attributes, visibility, indices):
        result = raster.interpolate(
            attributes, visibility[0, ..., -1], visibility[0, ..., :3], indices
        )
        return result[None], None

    def load_mesh(self, mesh, scale_factor=1.15, auto_center=True):
        self.set_mesh(
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.int32),
            np.asarray(mesh.visual.uv, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.int32),
            scale_factor=scale_factor,
            auto_center=auto_center,
        )
        self.miku_source_normals = torch.from_numpy(
            np.asarray(mesh.vertex_normals, dtype=np.float32).copy()
        ).to(self.device)

    def set_mesh(
        self,
        vtx_pos,
        pos_idx,
        vtx_uv=None,
        uv_idx=None,
        scale_factor=1.15,
        auto_center=True,
    ):
        self._plans = {}
        for name in ("tex", "tex_mr", "tex_normalMap"):
            self.__dict__.pop(name, None)
        source = trimesh.Trimesh(
            vertices=np.asarray(vtx_pos), faces=np.asarray(pos_idx), process=False
        )
        self.miku_source_normals = torch.from_numpy(
            np.asarray(source.vertex_normals, dtype=np.float32).copy()
        ).to(self.device)
        vertices = torch.tensor(
            np.array(vtx_pos, copy=True), dtype=torch.float32, device=self.device
        )
        vertices = vertices[:, [0, 2, 1]].clone()
        vertices[:, 1] *= -1
        if auto_center:
            high, low = (vertices - 0).max(0)[0], (vertices - 0).min(0)[0]
            center = (high + low) / 2
            extent = (high - low).max()
            if float(extent) <= 0:
                raise ValueError("Cannot normalize a zero-extent mesh")
            self.mesh_normalize_scale_factor = 2.0 / float(extent)
            self.mesh_normalize_scale_center = center[None].cpu().numpy()
            vertices = (vertices - center) * self.mesh_normalize_scale_factor
            self.scale_factor = 2.0
        else:
            self.mesh_normalize_scale_factor = self.scale_factor = 1.0
            self.mesh_normalize_scale_center = np.array([[0, 0, 0]])
        self.vtx_pos = vertices
        self.pos_idx = torch.as_tensor(pos_idx, dtype=torch.int32, device=self.device)
        self.vtx_uv = self.uv_idx = None
        if vtx_uv is not None and uv_idx is not None:
            self.vtx_uv = torch.tensor(
                np.array(vtx_uv, copy=True), dtype=torch.float32, device=self.device
            )
            self.vtx_uv[:, 1] = 1.0 - self.vtx_uv[:, 1]
            self.uv_idx = torch.as_tensor(uv_idx, dtype=torch.int32, device=self.device)
            self.extract_textiles()

    def extract_textiles(self):
        uv = self.vtx_uv
        clip = (
            torch.cat(
                (uv, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])), dim=1
            )[None]
            * 2
            - 1
        )
        visibility, _ = self.raster_rasterize(clip, self.uv_idx, self.texture_size)
        position, _ = self.raster_interpolate(self.vtx_pos, visibility, self.pos_idx)
        occupied = torch.clamp(visibility[0, ..., -1], 0, 1).reshape(-1) > 0
        points = position[0].reshape(-1, 3)[occupied]
        self.tex_position = torch.cat((points, torch.ones_like(points[:, :1])), dim=-1)
        row, col = torch.meshgrid(
            torch.arange(self.texture_size[0], device=self.device),
            torch.arange(self.texture_size[1], device=self.device),
            indexing="ij",
        )
        self.tex_grid = torch.stack((row, col), dim=-1).reshape(-1, 2)[occupied]

    def render_miku_conditions(self, elev, azim, resolution=None):
        state = self._create_view_state(
            SimpleNamespace(elev=elev, azim=azim, resolution=resolution)
        )
        visibility, _ = self.raster_rasterize(
            state.pos_clip, self.pos_idx, state.resolution
        )
        mask = visibility[0, ..., 3:4] > 0
        source = self.miku_source_normals[:, [0, 2, 1]].clone()
        source[:, 2] *= -1
        normal = self.raster_interpolate(source[None], visibility, self.pos_idx)[0][0]
        position = self.raster_interpolate(
            self.vtx_pos[None], visibility, self.pos_idx
        )[0][0].clone()
        position[..., 1:3] *= -1
        normal = (normal * 0.5 + 0.5).clamp(0, 1)
        position = (position * 0.5 + 0.5).clamp(0, 1)
        return (
            torch.where(mask, normal, torch.ones_like(normal)),
            torch.where(mask, position, torch.ones_like(position)),
            mask,
        )

    def back_project(
        self, image, elev, azim, camera_distance=None, center=None, method=None
    ):
        method = self.bake_mode if method is None else method
        if method != "back_sample":
            raise ValueError("SurfaceRenderer currently supports back_sample baking")
        size = (
            (image.height, image.width)
            if isinstance(image, Image.Image)
            else tuple(image.shape[:2])
        )
        key = (
            float(elev),
            float(azim),
            size,
            camera_distance,
            None if center is None else tuple(center),
            self.bake_unreliable_kernel_size,
            self.bake_angle_thres,
            self.camera_proj_mat.tobytes(),
        )
        if key not in self._plans:
            self._plans[key] = projection_plan(
                self, elev, azim, size, camera_distance, center
            )
        return self._plans[key].sample(image)

    def fast_bake_texture(self, textures, cos_maps):
        return compose_views(textures, cos_maps)

    def get_mesh(self, normalize=True):
        vertices = self.vtx_pos.cpu().numpy().copy()
        if not normalize:
            vertices = (
                vertices / self.mesh_normalize_scale_factor
                + self.mesh_normalize_scale_center
            )
        vertices[:, 1] *= -1
        vertices = vertices[:, [0, 2, 1]]
        uv = self.vtx_uv.cpu().numpy().copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        return (
            vertices,
            self.pos_idx.cpu().numpy().copy(),
            uv,
            self.uv_idx.cpu().numpy().copy(),
        )

    def uv_inpaint(
        self, texture, mask, vertex_inpaint=True, method="NS", return_float=False
    ):
        if method != "NS" or return_float:
            raise ValueError("The release uses uint8 Navier-Stokes texture filling")
        if isinstance(texture, torch.Tensor):
            texture = texture.cpu().numpy()
        elif isinstance(texture, Image.Image):
            texture = np.asarray(texture) / 255.0
        if isinstance(mask, torch.Tensor):
            mask = (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
        return fill_texture(texture, mask, self.get_mesh() if vertex_inpaint else None)

    def _texture(self, value, force):
        if force:
            return torch.as_tensor(value, device=self.device).float()
        if isinstance(value, torch.Tensor):
            value = value.cpu().numpy()
        if isinstance(value, np.ndarray):
            value = Image.fromarray((value * 255).astype(np.uint8))
        return (
            torch.from_numpy(
                np.asarray(value.resize(self.texture_size).convert("RGB")) / 255.0
            )
            .to(self.device)
            .float()
        )

    def set_texture(self, value, force_set=False):
        self.tex = self._texture(value, force_set)

    def set_texture_mr(self, value, force_set=False):
        self.tex_mr = self._texture(value, force_set)

    def save_mesh(self, path, downsample=False):
        if downsample:
            raise ValueError("MIKU exports textures at the configured resolution")
        positions, faces, uv, uv_faces = self.get_mesh(normalize=False)
        metal = rough = None
        if hasattr(self, "tex_mr"):
            mr = self.tex_mr.cpu().numpy()
            metal, rough = (np.repeat(mr[..., c : c + 1], 3, axis=2) for c in (2, 1))
        save_mesh(
            path,
            positions,
            faces,
            uv,
            uv_faces,
            self.tex.cpu().numpy(),
            metallic=metal,
            roughness=rough,
            image_format=".png",
        )

    def set_boundary_unreliable_scale(self, scale):
        self.bake_unreliable_kernel_size = int(
            scale / 512 * max(self.default_resolution)
        )

    def set_default_render_resolution(self, size):
        self.default_resolution = dimensions(size)

    def render_alpha(self, elev, azim, return_type="th"):
        state = self._create_view_state(SimpleNamespace(elev=elev, azim=azim))
        visible = self.raster_rasterize(state.pos_clip, self.pos_idx, state.resolution)[
            0
        ][..., -1:].long()
        return visible.cpu().numpy() if return_type == "np" else visible

    def get_face_areas(self, from_one_index=False):
        tri = self.vtx_pos[self.pos_idx.long()]
        areas = (
            (
                torch.norm(
                    torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1),
                    dim=-1,
                )
                * 0.5
            )
            .cpu()
            .numpy()
        )
        return np.insert(areas, 0, 0) if from_one_index else areas

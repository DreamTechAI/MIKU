# SPDX-License-Identifier: Apache-2.0
"""Surface preparation, conditioning and export around the unchanged models."""

import json
import os
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

from .export import convert_obj_to_glb
from .renderer import SurfaceRenderer


def unwrap_mesh(mesh):
    import xatlas

    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("UV unwrapping requires a finite, nonempty triangular mesh")
    original_normals = mesh.vertex_normals.copy()
    mapping, triangles, coordinates = xatlas.parametrize(mesh.vertices, mesh.faces)
    mapped_vertices = mesh.vertices[mapping]
    mesh.vertices, mesh.faces = mapped_vertices, triangles
    mesh.vertex_normals = original_normals[mapping]
    mesh.visual.uv = coordinates
    return mesh


class ViewProcessor:
    def __init__(self, config, render):
        self.config, self.render = config, render

    def render_miku_multiview(self, elevations, azimuths):
        if len(elevations) != len(azimuths):
            raise ValueError("Camera elevations and azimuths must have equal lengths")
        normals, positions, masks = [], [], []
        for elevation, azimuth in zip(elevations, azimuths):
            normal, position, mask = self.render.render_miku_conditions(
                elevation, azimuth
            )
            normals.append(
                Image.fromarray((normal.detach().cpu().numpy() * 255).astype(np.uint8))
            )
            positions.append(
                Image.fromarray(
                    (position.detach().cpu().numpy() * 255).astype(np.uint8)
                )
            )
            masks.append(
                Image.fromarray(
                    mask[..., 0].detach().cpu().numpy().astype(np.uint8) * 255
                )
            )
        return normals, positions, masks

    def bake_view_selection(self, elevations, azimuths, weights, limit):
        if not (len(elevations) == len(azimuths) == len(weights)) or len(weights) < 6:
            raise ValueError(
                "Adaptive selection requires at least six aligned camera candidates"
            )
        original = self.render.default_resolution
        try:
            self.render.set_default_render_resolution(1024)
            self.render.set_boundary_unreliable_scale(2)
            areas = self.render.get_face_areas(from_one_index=True)
            fractions = areas / areas.sum()
            visible = [
                set(
                    np.unique(
                        self.render.render_alpha(e, a, return_type="np").flatten()
                    )
                )
                for e, a in zip(elevations, azimuths)
            ]
            selected = list(range(6))
            union = set().union(*visible[:6])
            while len(selected) < limit:
                gain, winner = 0, None
                for index, faces in enumerate(visible):
                    if index not in selected:
                        added = fractions[list(faces - union)].sum()
                        if added > gain:
                            gain, winner = added, index
                if gain <= 0.01:
                    break
                selected.append(winner)
                union.update(visible[winner])
            return tuple(
                [values[i] for i in selected]
                for values in (elevations, azimuths, weights)
            )
        finally:
            self.render.set_default_render_resolution(original)

    def bake_from_multiview(self, views, elevations, azimuths, weights):
        if not (len(views) == len(elevations) == len(azimuths) == len(weights)):
            raise ValueError("Every view must have one camera and one weight")
        projected, confidence = [], []
        for image, elevation, azimuth, weight in zip(
            views, elevations, azimuths, weights
        ):
            texture, cosine, _ = self.render.back_project(image, elevation, azimuth)
            projected.append(texture)
            confidence.append(weight * (cosine**self.config.bake_exp))
        # Composite once. The release recomputed every prefix but used only
        # the final result, so removing those unused merges changes no pixels.
        return self.render.fast_bake_texture(projected, confidence)

    def texture_inpaint(self, texture, mask, defualt=None):
        if defualt is not None:
            texture[~mask.astype(bool)] = torch.tensor(
                defualt, dtype=texture.dtype, device=texture.device
            )
            return texture
        filled = self.render.uv_inpaint(
            texture, mask, vertex_inpaint=self.config.vertex_inpaint
        )
        return torch.tensor(filled / 255).float().to(texture.device)


class SurfacePipeline:
    def __init__(self, config=None, load_models=True):
        from miku_config import MikuConfig

        self.config = config or MikuConfig()
        self.models, self.stats_logs = {}, {}
        self.render = SurfaceRenderer(
            default_resolution=self.config.render_size,
            texture_size=self.config.texture_size,
            bake_mode=self.config.bake_mode,
            raster_mode=self.config.raster_mode,
            device=self.config.device,
            coordinate_system=self.config.coordinate_system,
            camera_type=self.config.camera_type,
            camera_distance=self.config.camera_distance,
            shader_type=self.config.shader_type,
        )
        self.view_processor = ViewProcessor(self.config, self.render)
        if load_models:
            self.load_models()

    def load_models(self):
        from utils.miku_multiview_utils import MikuMultiviewDiffusionNet

        torch.cuda.empty_cache()
        self.models["multiview_model"] = MikuMultiviewDiffusionNet(self.config)

    @torch.no_grad()
    def prepare_conditions(self, mesh_path, use_remesh=False):
        if use_remesh:
            raise ValueError("Supply the final mesh; inference does not remesh it")
        mesh = trimesh.load(os.fspath(mesh_path), force="mesh")
        coordinates = getattr(mesh.visual, "uv", None)
        valid = (
            coordinates is not None
            and np.shape(coordinates) == (len(mesh.vertices), 2)
            and np.isfinite(coordinates).all()
        )
        if not (self.config.reuse_uv and valid):
            mesh = unwrap_mesh(mesh)
        self.render.load_mesh(mesh)
        elevations = list(self.config.candidate_camera_elevs)
        azimuths = list(self.config.candidate_camera_azims)
        weights = list(self.config.candidate_view_weights)
        if not (len(elevations) == len(azimuths) == len(weights) > 0):
            raise ValueError(
                "Camera elevations, azimuths and weights must have equal nonzero lengths"
            )
        if self.config.view_selection != "fixed":
            elevations, azimuths, weights = self.view_processor.bake_view_selection(
                elevations, azimuths, weights, self.config.max_selected_view_num
            )
        normals, positions, masks = self.view_processor.render_miku_multiview(
            elevations, azimuths
        )
        conditions = dict(
            normal=normals,
            position=positions,
            masks=masks,
            elevations=elevations,
            azimuths=azimuths,
            weights=weights,
        )
        self.last_conditions = conditions
        if self.config.miku_debug_dir:
            self.save_conditions(
                conditions, self.config.miku_debug_dir, os.fspath(mesh_path)
            )
        return conditions

    def save_conditions(self, conditions, directory, mesh_path=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for kind in ("normal", "position", "masks"):
            for index, image in enumerate(conditions[kind] or []):
                image.save(directory / f"{kind}_{index:02d}.png")
        metadata = {
            key: conditions[key] for key in ("elevations", "azimuths", "weights")
        }
        metadata.update(
            mesh=mesh_path,
            coordinate_system=self.config.coordinate_system,
            camera_type=self.config.camera_type,
            camera_distance=self.render.camera_distance,
            projection_matrix=np.asarray(self.render.camera_proj_mat).tolist(),
            view_matrices=[
                self.render.get_view_matrix(e, a).tolist()
                for e, a in zip(conditions["elevations"], conditions["azimuths"])
            ],
            render_size=self.config.render_size,
        )
        (directory / "cameras.json").write_text(json.dumps(metadata, indent=2))

    @torch.no_grad()
    def predict_multiview(self, image_path, conditions, prompt=None):
        if isinstance(image_path, (str, os.PathLike)):
            with Image.open(image_path) as image:
                references = [image.copy()]
        else:
            references = (
                [image_path]
                if isinstance(image_path, Image.Image)
                else list(image_path)
            )
        if not references:
            raise ValueError("At least one reference image is required")
        return self.models["multiview_model"](
            references,
            conditions["normal"] + conditions["position"],
            prompt=prompt,
            custom_view_size=self.config.resolution,
            resize_input=True,
            masks=conditions["masks"],
        )

    @torch.no_grad()
    def bake_multiview(self, predictions, conditions, output_mesh_path, save_glb=True):
        path = Path(output_mesh_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = len(conditions["elevations"])
        for channel, images in predictions.items():
            if len(images) != expected:
                raise ValueError(f"{channel}: prediction count does not match cameras")
        for channel, set_texture in (
            ("albedo", self.render.set_texture),
            ("mr", self.render.set_texture_mr),
        ):
            if channel not in predictions:
                continue
            resized = [
                image.resize(
                    (self.config.render_size, self.config.render_size),
                    Image.Resampling.LANCZOS,
                )
                for image in predictions[channel]
            ]
            texture, mask = self.view_processor.bake_from_multiview(
                resized,
                conditions["elevations"],
                conditions["azimuths"],
                conditions["weights"],
            )
            mask = (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
            set_texture(
                self.view_processor.texture_inpaint(texture, mask), force_set=True
            )
        self.render.save_mesh(os.fspath(path))
        if save_glb:
            convert_obj_to_glb(os.fspath(path), os.fspath(path.with_suffix(".glb")))
        return os.fspath(path)

    @torch.no_grad()
    def __call__(
        self,
        mesh_path=None,
        image_path=None,
        output_mesh_path=None,
        use_remesh=False,
        save_glb=True,
        prompt=None,
        mv_only=False,
    ):
        output = output_mesh_path or Path(mesh_path).with_name("textured_mesh.obj")
        Path(output).absolute().parent.mkdir(parents=True, exist_ok=True)
        conditions = self.prepare_conditions(mesh_path, use_remesh=use_remesh)
        views = self.predict_multiview(image_path, conditions, prompt=prompt)
        return (
            views
            if mv_only
            else self.bake_multiview(views, conditions, output, save_glb=save_glb)
        )

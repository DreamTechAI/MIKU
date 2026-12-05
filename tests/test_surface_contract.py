"""Behavioral fixtures captured from the release, independent of new internals."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import trimesh
from PIL import Image

from miku.surface.baking import compose_views
from miku.surface.inpaint import vertex_fill
from miku.surface.renderer import SurfaceRenderer
from tools.compare_inference_outputs import compare


class SurfaceContractTests(unittest.TestCase):
    def test_vertex_diffusion_matches_release_storage_order_fixture(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/surface_inpaint.json").read_text()
        )
        positions = np.asfortranarray(fixture["positions"], dtype=np.float32)
        faces = np.array(fixture["faces"], dtype=np.int32)
        texture = np.array(fixture["texture"], dtype=np.float32)
        mask = np.array(fixture["mask"], dtype=np.uint8)
        original = texture.copy()
        actual, coverage = vertex_fill(
            texture, mask, positions, np.array(fixture["uv"], np.float32), faces, faces
        )
        np.testing.assert_array_equal(actual, np.array(fixture["result"], np.float32))
        np.testing.assert_array_equal(coverage, np.array(fixture["coverage"], np.uint8))
        np.testing.assert_array_equal(texture, original)

    def test_redundant_view_does_not_repaint_previous_view(self):
        first = torch.full((2, 3, 3), 0.25)
        second = torch.full_like(first, 0.9)
        texture, covered = compose_views(
            [first, second], [torch.ones(2, 3, 1), torch.ones(2, 3, 1)]
        )
        torch.testing.assert_close(texture, first, rtol=0, atol=0)
        self.assertTrue(covered.all())

    def test_projection_cache_reuses_geometry_and_is_cleared_per_mesh(self):
        renderer = SurfaceRenderer(device="cpu")
        plan = type(
            "Plan", (), {"sample": lambda self, image: ("texture", "weight", "edge")}
        )()
        with patch("miku.surface.renderer.projection_plan", return_value=plan) as build:
            renderer.back_project(Image.new("RGB", (8, 8)), 0, 270)
            renderer.back_project(Image.new("RGB", (8, 8), "white"), 0, 270)
            self.assertEqual(build.call_count, 1)
            box = trimesh.creation.box()
            renderer.set_mesh(box.vertices, box.faces)
            renderer.back_project(Image.new("RGB", (8, 8)), 0, 270)
            self.assertEqual(build.call_count, 2)

    def test_comparison_detects_single_pixel_difference_and_missing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            before, after = (Path(directory) / name for name in ("before", "after"))
            before.mkdir()
            after.mkdir()
            a = np.zeros((2, 2, 3), dtype=np.uint8)
            Image.fromarray(a).save(before / "result.png")
            Image.fromarray(a).save(after / "result.png")
            self.assertTrue(compare(before, after)["equal"])
            a[0, 0, 0] = 1
            Image.fromarray(a).save(after / "result.png")
            report = compare(before, after)
            self.assertFalse(report["equal"])
            self.assertEqual(report["checks"]["result.png"]["different_values"], 1)
            (after / "result.png").unlink()
            self.assertFalse(compare(before, after)["equal"])


if __name__ == "__main__":
    unittest.main()

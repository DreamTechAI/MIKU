# Surface runtime compatibility

The acceptance criterion is exact output equality with release `719ebd0`, not
visual similarity. The unchanged model code and checkpoints remain the inference
baseline. The earlier broad runtime experiment is not the implementation here.

## Implementation scope

`miku/surface/` replaces the MaterialMVP-derived rendering, texture projection,
vertex inpainting and orchestration path. The previous renderer import paths
are small compatibility shims. No original custom rasterizer or C++ inpainting
module is loaded by the new runtime. Diffusers-based model forwards, DINOv2,
packing, weights, the viewer and example assets remain unchanged.

The supported surface configuration is the published MIKU path: MIKU coordinates,
vertex normals, fixed or adaptive view selection and `back_sample` UV baking.
The former renderer's internal `linear` and `mip-map` modes are not exposed by
this implementation; unsupported modes fail explicitly. They are not used by
the Base or Turbo release configurations.

This implementation was developed with access to the previous source. It is
not a clean-room provenance certification. MaterialMVP's contribution to the
earlier runtime remains acknowledged in `NOTICE` and `THIRD_PARTY_NOTICES.md`.
The Apache 2.0 license applies to the newly authored implementation, and does
not override third-party or model-weight terms.

## Numerical conventions

Compatibility depends on details beyond using the same seed:

- The camera uses float32 trigonometry, including its pole orientation.
- Mesh normalization, source normals, axis conversion and xatlas seam ordering
  retain their release conventions.
- Rasterization uses pixel centers, quantized depth and face-index tie breaking.
  X-major traversal preserves the release kernel's loop-invariant rounding.
  Perspective interpolation retains its original operation order.
- Conditioning images truncate to uint8. Exported lossless texture maps round
  to uint8. These are deliberately different operations.
- Projection uses the same visibility, depth threshold, Canny boundary mask,
  angle threshold, bilinear sampling and ordered confidence accumulation.
- Views with more than 99% previously covered texels are skipped.
- Vertex diffusion retains directed face-corner order, repeated visits, float32
  accumulation and the original storage-order interpretation of position
  arrays. The old native reader ignored ndarray strides; the new implementation
  reproduces that behavior explicitly and safely rather than silently changing
  the resulting colors.
- OpenCV Navier–Stokes filling, texture channel packing and OBJ precision are
  unchanged. glTF uses G=roughness and B=metallic, without an invented AO channel.

Projection plans are cached per mesh, camera and image size so albedo and MR
reuse geometry. Unused prefix composites and atlas-normal calculations are
removed. These changes must not alter accepted output pixels.

## Verification

The release's default 50K-triangle axe was run twice with cached generated views.
All 30 recorded intermediate arrays and images matched exactly, establishing a
repeatable baseline. The new renderer, baker and inpainting implementation then
matched all 30 baseline items, including the final float32 albedo and MR textures.
Twelve reference source files were verified against release `719ebd0` before the
comparison.

A fresh complete Base run (10 albedo steps, 20 MR steps) was then performed
with both implementations using the same checkpoint files. All **54** image,
prediction-array, OBJ/MTL and decoded-GLB checks passed. The exported GLBs were
also byte-identical, with SHA-256:

```text
bc43472a6d133a257922162138d62f52a3e082cc960a08f49cfdee6f198ef93b
```

The detailed [axe comparison report](validation/axe-surface-parity.json) records
both fingerprints for every check. A second 200K-triangle warrior mesh with
existing UVs also passed all 30 surface-stage comparisons using cached views.
The 32 repository regression tests and 21 model/packing tests passed.

Validation uses Linux, Python 3.10, an NVIDIA L20, CUDA 12.4, PyTorch 2.6.0,
NumPy 2.2.6, trimesh 5.1.0 and xatlas 0.0.11. Exact equality is an observed result
on the tested input and environment, not a guarantee across all hardware,
compiler versions, dependency versions or arbitrary meshes.

The regression suite includes a small frozen inpainting fixture, geometry and
camera orientation checks, model-lifetime checks, GLB channel round trips and a
single-pixel mismatch test for the comparison tool. No legacy implementation
is bundled as a runtime fallback.

To compare complete output directories:

```bash
python tools/compare_inference_outputs.py outputs/before outputs/after --report outputs/comparison.json
```

The tool compares decoded image pixels, NumPy prediction arrays, OBJ/MTL bytes,
decoded GLB geometry and embedded texture pixels. It exits nonzero for any
difference or missing counterpart. Timing logs and path-bearing metadata are
excluded. Keep the mesh, reference image, weights, configuration and environment
identical between runs.

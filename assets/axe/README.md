# Default axe example

- `mesh.glb`: untextured input mesh with 50,000 triangles, simplified from the original 1,000,000-triangle asset.
- `image.png`: 1024 × 1024 reference image.

These are the inputs used for the demonstrated albedo → MR → UV baking/inpainting run. The input mesh has no UV map; inference generates its UVs automatically. No simplification tool is needed to run this prepared example.

From the repository root, after installing the environment and placing the model weights:

```bash
bash scripts/run_miku.sh
```

The default configuration uses 1024 × 1024 geometry views and 2048 × 2048 UV textures. MR inference uses six unpacked 512 × 512 albedo views in a 1536 × 1024 grid. Geometry masks whiten the background after prediction. Outputs are written to `outputs/axe/`, including `textured_mesh.glb`.

## Example output

The preview below uses the earlier `--pbr-mode pack` layout. Rows show **Albedo**, **Roughness**, and **Metallic** from top to bottom.

![Default axe output: six-view albedo, roughness and metallic predictions](pbr_predicted_views.png)

See the main [inference guide](../../README.md#inference) for custom inputs and settings.

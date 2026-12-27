<div align="center">

# MIKU
### Material Invariance and Knowledge Unification for PBR Generation

**Yajie Bao**<sup>1,2</sup>, **Jiaye Fu**<sup>3,2</sup>, **Youtian Lin**<sup>1</sup>, **Shuang Wu**<sup>1,2</sup>, **Jiachen Qian**<sup>4,2</sup>, **Feihu Zhang**<sup>2</sup>, **Xun Cao**<sup>1</sup>, **Yao Yao**<sup>1</sup>

<sup>1</sup> Nanjing University · <sup>2</sup> DreamTech · <sup>3</sup> Peking University · <sup>4</sup> The University of Hong Kong

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2611.07354)
[![Project](https://img.shields.io/badge/Project-Page-70bfa3)](https://dreamtechai.github.io/MIKU/)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E)](https://huggingface.co/datasets/linxizhilll/MIKU)
[![Weights](https://img.shields.io/badge/Weights-Google%20Drive-4285F4)](https://drive.google.com/drive/folders/1SQHBXVere9HeXhrnrn0aG-2BZ7t-kb7B?usp=sharing)

**Congratulations 🎉 Accepted to SIGGRAPH Asia 2026!**

</div>

![MIKU generated scene](docs/assets/teaser.webp)

MIKU generates multi-view albedo from a reference image and mesh geometry, predicts metallic–roughness maps, then bakes and inpaints the views into UV textures and a PBR GLB.

## News

- **[2026-12-27]** We’ve released [**PBR Turbo**](#pbr-turbo), a distilled one-step model for faster metallic and roughness prediction with a better balance of speed and quality.
- **[\[2026-12-22\]](https://github.com/DreamTechAI/MIKU/commit/b679fddc1bf61651adfb8e30e64691af08906f19)** The [PBR weights](https://drive.google.com/drive/folders/1SQHBXVere9HeXhrnrn0aG-2BZ7t-kb7B?usp=sharing) have been re-uploaded to resolve a version mismatch.
- **[2026-11-01]** We have released [MIKU weights](https://drive.google.com/drive/folders/1SQHBXVere9HeXhrnrn0aG-2BZ7t-kb7B?usp=sharing) for the version trained on publicly available data, including the 4-step Turbo albedo adapter.
- **[2026-10-31]** Inference code is available.

## Open Material Studio

From the repository root, run:

```bash
python3 tools/preview_glb.py
```

Your browser opens with the **Dragonbone Axe**, the single bundled demo. Drag a `.glb` into the page to view your own model. You only need **Python 3.9+ and a browser with WebGL 2**; no inference environment, model weights or package installation is required. Keep the terminal open, and press **Ctrl+C** to stop the viewer.

The Midnight Editorial interface includes HDR studio lighting, real-time and path-traced rendering, and 4K PNG export. Choose **full PBR**, **Albedo**, **geometry normals**, or **clay** to inspect the model.

On macOS, run `chmod +x scripts/open_studio.command` once, then double-click [`scripts/open_studio.command`](scripts/open_studio.command). See the [viewer guide](viewer/README.md) for controls and more launch options.

## Installation

Inference requires **Linux x86_64, Python 3.10, CUDA 12.4, PyTorch 2.6.0** and an NVIDIA GPU.

Install the NVIDIA driver and **CUDA toolkit 12.4** (including `nvcc`), a C++ compiler (GCC/G++ 11) and Python development headers before building. Python dependencies, including the CUDA-enabled PyTorch wheels and extension build tools, are pinned in `requirements.txt`; system drivers and the CUDA toolkit are installed separately.

```bash
git clone https://github.com/DreamTechAI/MIKU.git
cd MIKU
conda create -n miku python=3.10 -y
conda activate miku
python -m pip install -r requirements.txt
bash scripts/build_miku_extensions.sh
```

The build compiles the MIKU visibility kernel into PyTorch's extension cache. It detects the visible GPU architecture. For a build machine without a visible GPU, set `TORCH_CUDA_ARCH_LIST` for the target hardware. Set `CUDA_HOME` if the toolkit is not at `/usr/local/cuda`, `TORCH_EXTENSIONS_DIR` to choose a writable build cache, and `MAX_JOBS` to control compiler parallelism. Vertex inpainting uses Numba and compiles on its first call; set `NUMBA_CACHE_DIR` to choose its cache directory. Neither step downloads model weights.

### AutoPack source and installation

The original **AutoPack** C++17/pybind11 extension is included in [`extra_libs/AutoPack/`](extra_libs/AutoPack). After installing `requirements.txt`, build and install it in the activated environment with:

```bash
python -m pip install --no-build-isolation --no-deps ./extra_libs/AutoPack
python -c "import AutoPack; print(AutoPack.__file__)"
```

The build tools are already listed in `requirements.txt`. AutoPack itself runs on the CPU and requires no CUDA toolkit or model weights. Its import name is case-sensitive: `AutoPack`. See the [AutoPack guide](extra_libs/AutoPack/README.md) for the packing API and rotation settings.

**Current inference path:** the default MIKU pipeline uses the Python pack/unpack implementation included in [`utils/miku_multiview_utils.py`](utils/miku_multiview_utils.py), with NumPy and Pillow from `requirements.txt`. Installing the standalone AutoPack extension is optional for this path; it is provided for workflows that call `AutoPack.pack_main_loop` directly.

## Model weights

The default **Turbo** configuration uses two folders from [Google Drive](https://drive.google.com/drive/folders/1SQHBXVere9HeXhrnrn0aG-2BZ7t-kb7B?usp=sharing). Copy [`albedo_turbo/`](https://drive.google.com/drive/folders/1n5DzNWZiS15zLDyPlqmjZ0-rmcm3gbyX?usp=sharing) and [`pbr_turbo/`](https://drive.google.com/drive/folders/1vl_jDLgmpWJkiszqhZ6SXyFyV81nOJ57?usp=sharing) into `checkpoints/`. Keep the PBR LoRA and its matching `dino_linear.pt` together. Download the FLUX and DINO backbones separately.

```text
checkpoints/
├── flux2-klein-base-9b/              # complete FLUX.2 Klein base-9B Diffusers snapshot
│   ├── model_index.json
│   ├── scheduler/
│   ├── tokenizer/
│   ├── text_encoder/
│   ├── transformer/
│   └── vae/
├── albedo_turbo/                   # 4-step albedo
│   └── pytorch_lora_weights.safetensors
├── pbr_turbo/                      # one-step metallic and roughness
│   ├── pytorch_lora_weights.safetensors
│   └── dino_linear.pt
└── dinov2/
    └── dinov2_vitl14_reg4_pretrain.pth
```

All configurations share the **FLUX.2 Klein base-9B** backbone in `flux2-klein-base-9b/`. The DINO backbone is **ViT-L/14 with four registers**. The inference-only backbone code is included, so neither a DINO training checkout nor a hidden Torch Hub cache is required. Base-model and DINO weights retain their upstream licenses.

If the Turbo albedo adapter is named `adapter_diffusers.safetensors`, rename it to `pytorch_lora_weights.safetensors` in `albedo_turbo/`.

By default, paths are resolved under this repository's `checkpoints/` directory. Use `--weights-dir /path/to/checkpoints` or `MIKU_CHECKPOINT_DIR` to select another root. Individual relative paths in the selected YAML configuration are resolved against that root; absolute path overrides remain supported. Missing files produce an explicit error before model loading. Inference reads local weights and does not download them implicitly.

```bash
python tools/check_weights.py
# Alternative location:
python tools/check_weights.py --weights-dir /path/to/checkpoints
```

## Inference

Run the bundled [Dragonbone Axe](assets/axe) with the fastest preset, [**Turbo**](cfgs/miku_turbo.yaml). It generates albedo in **4 steps** and predicts metallic and roughness (MR) in **1 step**.

```bash
bash scripts/run_miku.sh
```

This reads `assets/axe/mesh.glb` and `assets/axe/image.png`, and writes `outputs/axe/textured_mesh.obj` and `outputs/axe/textured_mesh.glb`. Running `python infer_miku.py` uses the same defaults. Default paths are resolved from the repository root.

<img src="assets/axe/image.png" width="280" alt="Default axe reference image">

For your own example, provide both `--mesh` and `--image`:

```bash
bash scripts/run_miku.sh \
  --mesh inputs/mesh.glb \
  --image inputs/reference.png \
  --output outputs/custom/textured_mesh.obj
```

The mesh is normalized for rendering and exported back in its original coordinates. UVs are unwrapped by default; the same six cameras are used for conditioning, prediction and baking.

This runs **albedo → MR → UV baking → vertex/OpenCV inpainting → OBJ and GLB export**. The GLB embeds lossless albedo and metallic–roughness textures. All MR outputs use **R = 1** (255 in PNG), **G = roughness** and **B = metallic**.

| Setting | Default | CLI override |
| --- | --- | --- |
| Geometry render / restored camera view | 1024 × 1024 | `--render-size 1024 --resolution 1024` |
| UV texture | 2048 × 2048 | `--texture-size 2048` |
| Albedo steps / seed / geometry CFG | 4 / 0 / 1.0 | `--steps 4 --seed 0 --guidance 1` |
| Albedo packed canvas longest side | 2048 | `miku_max_canvas_size` in YAML |
| PBR steps / seed | 1 / 99 | `--pbr-steps 1 --pbr-seed 99` |
| PBR layout | `nonpack` (1536 × 1024) | `--pbr-mode pack` for the previous layout |
| MR background whitening | enabled | `--no-pbr-background-white` to disable |
| Model offload | model CPU offload | `--offload model` for albedo; `pbr_offload` in YAML |

By default, MIKU unpacks the generated albedo atlas into six full camera views. It resizes each view to **512 × 512** and places views 0–2 in the first row and 3–5 in the second. MR inference runs on this **1536 × 1024** grid. MIKU then restores each MR view to its original camera resolution for baking.

Use `--pbr-mode pack` to reproduce the previous layout, which halves the albedo atlas dimensions and pads the right and bottom edges to multiples of 16.

The renderer's geometry masks whiten the MR background after prediction, preserving foreground roughness and metallic values. The debug directory stores the float grid and PNG before masking, along with the final MR views. Geometry CFG for albedo preserves the reference image and masks out geometry latents in the unconditional branch.

```bash
# Run the axe with a different weight directory and the default six-view MR grid.
bash scripts/run_miku.sh --weights-dir /path/to/checkpoints \
  --output outputs/nonpack/textured_mesh.obj

# Preview the default axe geometry without loading any model weights.
bash scripts/run_miku.sh --conditions-only \
  --output outputs/conditions/textured_mesh.obj

# Skip MR, or save predicted views without baking.
# Add --albedo-only or --mv-only to a normal inference command.
```

Outputs include `textured_mesh.glb`, OBJ/MTL, albedo PNG, roughness PNG, metallic PNG and a combined MR PNG. `textured_mesh_debug/` stores geometry masks, normal/position conditions, packing metadata, six-view predictions and inference reports.

### PBR Turbo

PBR Turbo predicts all six MR views in one step. For the fastest inference, the default preset pairs it with 4-step Turbo albedo. To use 10-step Base albedo instead, add the `albedo/` folder from Google Drive and follow the second example.

```bash
# Turbo albedo (4 steps) + PBR Turbo (1 step) [default]
python tools/check_weights.py
bash scripts/run_miku.sh

# Base albedo (10 steps) + PBR Turbo (1 step)
python tools/check_weights.py --config cfgs/miku.yaml --pbr-turbo
bash scripts/run_miku.sh --config cfgs/miku.yaml --pbr-turbo \
  --output outputs/axe_base_pbr_turbo/textured_mesh.obj
```

For the original **10-step albedo + 10-step MR** pipeline, use the `albedo/` and `pbr/` weights and run `bash scripts/run_miku.sh --config cfgs/miku.yaml`.

### Dragonbone Axe example

The bundled axe preview shows the earlier `--pbr-mode pack` result. From top to bottom, the rows show **Albedo**, **Roughness**, and **Metallic**. These views are baked into the exported PBR GLB.

![Dragonbone Axe, earlier packed layout: six-view albedo, roughness and metallic predictions](assets/axe/pbr_predicted_views.png)

### Interactive material viewer

The included browser viewer opens the generated axe with HDR studio lighting, a reflective floor and orbit controls. Optional **Photography (PT)** mode uses progressive path tracing for indirect lighting and rough reflections; hold the camera still to converge, then export a 4K PNG. Static models without vertex normals receive smooth normals with preserved creases in the viewer. See [viewer/README.md](viewer/README.md) for controls and dependencies. Drag a self-contained **GLB** into the page to inspect another exported result. Model files are read locally in your browser; they are not uploaded. Presentation lighting changes the view without modifying the model's material textures.

```bash
# Open an existing export.
python3 tools/preview_glb.py --model outputs/axe/textured_mesh.glb

# Automatically open the result after inference and GLB export.
bash scripts/run_miku.sh --preview
```

The viewer uses Python's standard library and the prebuilt files in `viewer/dist/`. A desktop browser with WebGL 2 support is required. The local server binds to `127.0.0.1:8765`; use `--port 0` to select a free port (`--preview-port 0` during inference). `--no-open` prints the address without opening a browser. Stop a foreground viewer with Ctrl+C; an inference-launched viewer prints its process ID and stop command.

For inference on a remote machine, `--preview` starts the viewer there and prints port-forwarding instructions. On your desktop, run `ssh -L 8765:127.0.0.1:8765 <user>@<server>`, then open the printed viewer URL. Alternatively, copy the exported GLB to your desktop and drag it into a locally running viewer. No changes to the remote GPU environment are needed for viewing.

## Repository structure

```text
MIKU/
├── assets/axe/                     # default 50K-triangle mesh and reference image
├── infer_miku.py                    # command-line inference
├── mikuPipeline.py                  # albedo → MR orchestration
├── miku_config.py
├── cfgs/miku.yaml                  # optional Base inference (10 + 10 steps)
├── cfgs/miku_turbo.yaml            # default Turbo inference (4 + 1 steps)
├── miku/                           # model forward and strict checkpoint loading
│   ├── surface/                    # compatible rendering, baking, inpainting and export
│   │   └── native/                 # MIKU CUDA visibility kernel
│   └── vendor/dinov2/              # inference backbone subset + license
├── DifferentiableRenderer/         # compatibility imports for previous callers
├── extra_libs/AutoPack/             # standalone C++ packing source and install guide
├── utils/                          # view packing, masking and UV utilities
├── scripts/                        # build and inference launchers
├── tools/                          # checkpoint and exported-result validation
├── viewer/                         # browser material viewer and generated axe demo
├── tests/                          # inference regression checks
├── requirements.txt
└── docs/                           # project page and paper assets
```

Checkpoints, local inference runs and locally built inference extensions are excluded from version control. The viewer runtime and generated axe demo are included for immediate preview.

## Compatibility and license

The [Apache 2.0](LICENSE) surface runtime reuses projection geometry between albedo and MR and removes redundant intermediate composites. To compare with the [original surface validation](docs/surface-compatibility.md), run with `--pbr-mode pack` and the same weights, camera order and sampling settings.

Compare two completed runs without a perceptual tolerance:

```bash
python tools/compare_inference_outputs.py outputs/before outputs/after --report outputs/comparison.json
```

The comparison checks pixels, prediction arrays, mesh geometry and embedded GLB materials. Third-party code, model weights and assets retain their own licenses; see [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Acknowledgments

MIKU builds upon prior work in texture and physically based material generation, including [LumiTex](https://github.com/LumiTexPBR/LumiTex), [UniTEX](https://github.com/YixunLiang/UniTEX), and [MaterialMVP](https://github.com/ZebinHe/MaterialMVP). We thank their authors for the ideas and publicly shared resources that helped make this work possible.

We also thank Black Forest Labs for [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev), and Meta AI for [DINOv2](https://github.com/facebookresearch/dinov2). We thank the [Diffusers](https://github.com/huggingface/diffusers) contributors for their diffusion-model library, and [Hugging Face](https://huggingface.co/) for its model and dataset sharing platform.

Third-party source and license notes are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

# SPDX-License-Identifier: Apache-2.0
"""OBJ sidecars and lossless glTF material export."""

from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image


def save_mesh(
    mesh_path,
    vtx_pos,
    pos_idx,
    vtx_uv,
    uv_idx,
    texture,
    metallic=None,
    roughness=None,
    normal=None,
    image_format=".jpg",
):
    path = Path(mesh_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        stream.write(f"mtllib {path.stem}.mtl\no {path.stem}\n")
        np.savetxt(
            stream, np.asarray(vtx_pos, dtype=np.float32), fmt="v %.6f %.6f %.6f"
        )
        np.savetxt(stream, np.asarray(vtx_uv, dtype=np.float32), fmt="vt %.6f %.6f")
        stream.write("s 0\nusemtl Material\n")
        for vertices, uv in zip(pos_idx, uv_idx):
            stream.write(
                "f "
                + " ".join(f"{int(v) + 1}/{int(t) + 1}" for v, t in zip(vertices, uv))
                + "\n"
            )
    maps = {}
    for name, suffix, value, gray in (
        ("map_Kd", "", texture, False),
        ("map_Pm", "_metallic", metallic, True),
        ("map_Pr", "_roughness", roughness, True),
        ("map_Bump -bm 1.0", "_normal", normal, False),
    ):
        if value is None:
            continue
        value = np.asarray(value)
        if image_format.lower() == ".png":
            if not np.isfinite(value).all():
                raise ValueError("Cannot export nonfinite texture values")
            pixels = np.rint(np.clip(value, 0, 1) * 255).astype(np.uint8)
        else:
            pixels = (value * 255).astype(np.uint8)
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) if gray else pixels[..., ::-1]
        destination = path.with_name(path.stem + suffix + image_format)
        if not cv2.imwrite(str(destination), pixels):
            raise OSError(f"Could not write texture: {destination}")
        maps[name] = destination.name
    lines = ["newmtl Material"]
    if metallic is None:
        lines += [
            "Ns 250.0",
            "Ka 0.2 0.2 0.2",
            "Kd 0.8 0.8 0.8",
            "Ks 0.5 0.5 0.5",
            "Ke 0.0 0.0 0.0",
            "Ni 1.5",
            "d 1.0",
            "illum 3",
        ]
        maps = {"map_Kd": maps["map_Kd"]}
    else:
        lines += ["Kd 0.8 0.8 0.8", "Ke 0.0 0.0 0.0", "Ni 1.5", "d 1.0", "illum 2"]
    lines += [f"{key} {value}" for key, value in maps.items()]
    path.with_suffix(".mtl").write_text("\n".join(lines) + "\n")


def convert_obj_to_glb(obj_path, glb_path, *, backend="trimesh", **unused):
    if backend != "trimesh":
        raise ValueError("GLB export uses the trimesh backend")
    path = Path(obj_path)
    maps = {}
    for line in path.read_text().splitlines():
        key, _, value = line.strip().partition(" ")
        if key == "mtllib":
            library = path.parent / value.strip()
            for entry in library.read_text().splitlines():
                prop, _, filename = entry.strip().partition(" ")
                if prop in ("map_Pm", "map_Pr"):
                    maps[prop] = library.parent / filename.strip()
    packed = None
    if maps:
        if len(maps) != 2:
            raise ValueError("Metallic and roughness maps must be supplied together")
        with Image.open(maps["map_Pm"]) as image:
            metal = image.convert("L")
        with Image.open(maps["map_Pr"]) as image:
            rough = image.convert("L")
        if metal.size != rough.size:
            raise ValueError("Metallic and roughness sizes do not match")
        packed = Image.merge("RGB", (Image.new("L", metal.size, 255), rough, metal))
        packed.save(path.with_name(path.stem + "_metallic_roughness.png"))
    mesh = trimesh.load(path, force="mesh", process=False)
    albedo = getattr(mesh.visual.material, "image", None)
    if albedo is None:
        raise ValueError(f"Missing base-color texture in {path}")
    mesh.visual.material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=albedo,
        metallicRoughnessTexture=packed,
        metallicFactor=1.0 if packed is not None else 0.0,
        roughnessFactor=1.0,
    )
    mesh.export(glb_path, file_type="glb")
    return True

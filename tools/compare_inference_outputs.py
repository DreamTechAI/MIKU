# SPDX-License-Identifier: Apache-2.0
"""Compare two inference result directories without perceptual tolerances.

Usage: python tools/compare_inference_outputs.py BEFORE AFTER --report report.json
PNG/JPEG pixels, NumPy arrays, OBJ/MTL text and decoded GLB data are checked.
Timing logs and path-bearing metadata are intentionally not treated as images.
"""

import argparse
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def fingerprint(value):
    array = np.asarray(value)
    return dict(
        shape=list(array.shape),
        dtype=str(array.dtype),
        sha256=hashlib.sha256(array.tobytes()).hexdigest(),
    )


def arrays(left, right):
    left, right = np.asarray(left), np.asarray(right)
    equal = (
        left.shape == right.shape
        and left.dtype == right.dtype
        and np.array_equal(left, right, equal_nan=True)
    )
    result = dict(equal=bool(equal), before=fingerprint(left), after=fingerprint(right))
    if left.shape == right.shape and not equal:
        result.update(
            different_values=int(np.count_nonzero(left != right)),
            max_absolute_difference=float(
                np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))
            ),
        )
    return result


def glb_arrays(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    result = {
        "vertices": mesh.vertices,
        "faces": mesh.faces,
        "uv": mesh.visual.uv,
        "normals": mesh.vertex_normals,
    }
    data = Path(path).read_bytes()
    magic, version, size = struct.unpack_from("<4sII", data)
    if (magic, version, size) != (b"glTF", 2, len(data)):
        raise ValueError(f"Invalid GLB header: {path}")
    offset, document, binary = 12, None, None
    while offset < len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + length]
        if kind == 0x4E4F534A:
            document = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + length
    for index, image in enumerate(document.get("images", [])):
        view = document["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(
            io.BytesIO(binary[start : start + view["byteLength"]])
        ) as pixels:
            result[f"image_{index}"] = np.asarray(pixels)
    result["materials"] = np.frombuffer(
        json.dumps(document.get("materials", []), sort_keys=True).encode(),
        dtype=np.uint8,
    )
    return result


def compare(before, after):
    before, after = Path(before), Path(after)
    suffixes = {".png", ".jpg", ".jpeg", ".npy", ".obj", ".mtl", ".glb"}
    names = {
        path.relative_to(root)
        for root in (before, after)
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    }
    if not names:
        raise ValueError("No inference outputs found")
    checks = {}
    for name in sorted(names):
        left, right = before / name, after / name
        if not left.is_file() or not right.is_file():
            checks[str(name)] = dict(equal=False, error="Missing counterpart")
            continue
        if name.suffix.lower() in (".png", ".jpg", ".jpeg"):
            with Image.open(left) as a, Image.open(right) as b:
                checks[str(name)] = arrays(a, b)
        elif name.suffix == ".npy":
            checks[str(name)] = arrays(
                np.load(left, allow_pickle=False), np.load(right, allow_pickle=False)
            )
        elif name.suffix == ".glb":
            a, b = glb_arrays(left), glb_arrays(right)
            for channel in sorted(set(a) | set(b)):
                checks[f"{name}:{channel}"] = (
                    arrays(a[channel], b[channel])
                    if channel in a and channel in b
                    else dict(equal=False, error="Missing GLB channel")
                )
        else:
            checks[str(name)] = arrays(
                np.frombuffer(left.read_bytes(), dtype=np.uint8),
                np.frombuffer(right.read_bytes(), dtype=np.uint8),
            )
    return dict(equal=all(item["equal"] for item in checks.values()), checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.before, args.after)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                equal=report["equal"],
                checks=len(report["checks"]),
                failed=[
                    key for key, value in report["checks"].items() if not value["equal"]
                ],
            )
        )
    )
    raise SystemExit(0 if report["equal"] else 1)

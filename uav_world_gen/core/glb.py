"""Zero-dependency binary glTF 2.0 (.glb) writer for PlacedMesh lists or raw meshes."""
import json
import struct
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

from uav_world_gen.core.geometry import ENGINE_BASES
from uav_world_gen.core.types import PlacedMesh

# Inverse of ENGINE_BASES["gltf"] (NWU Z-up -> glTF Y-up right-handed, det=+1)
_NWU_TO_GLTF = ENGINE_BASES["gltf"].T


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(verts, dtype=np.float64)
    if len(tris) == 0:
        return normals.astype(np.float32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(lens, 1e-12))
    zero_mask = lens[:, 0] < 1e-12
    normals[zero_mask] = np.array([0.0, 1.0, 0.0])
    return normals.astype(np.float32)


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def write_meshes_glb(
    meshes: Iterable[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray], Tuple[float, float, float]]],
    out_path: Path,
    convert_to_gltf_yup: bool = True,
) -> Path:
    """Write a collection of (name, verts_nwu, tris, vertex_colors_srgb, fallback_rgb) to a .glb file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bin_chunks: List[bytes] = []
    byte_offset = 0
    buffer_views = []
    accessors = []
    gltf_meshes = []
    nodes = []

    def _append_chunk(raw: bytes, target: int) -> int:
        nonlocal byte_offset
        pad = (-len(raw)) % 4
        if pad:
            raw = raw + b"\x00" * pad
        bv_idx = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(raw), "target": target}
        )
        bin_chunks.append(raw)
        byte_offset += len(raw)
        return bv_idx

    for idx, (name, verts, tris, vcolors, fallback_rgb) in enumerate(meshes):
        verts = np.asarray(verts, dtype=np.float64)
        tris = np.asarray(tris, dtype=np.int32)
        if len(verts) == 0 or len(tris) == 0:
            continue

        if convert_to_gltf_yup:
            pos = (verts @ _NWU_TO_GLTF.T).astype(np.float32)
        else:
            pos = verts.astype(np.float32)
        normals = _compute_vertex_normals(pos.astype(np.float64), tris)

        if vcolors is not None and len(vcolors) == len(pos):
            col = _srgb_to_linear(np.asarray(vcolors, dtype=np.float32)[:, :3])
        else:
            col = np.tile(_srgb_to_linear(np.asarray(fallback_rgb, dtype=np.float32)), (len(pos), 1))

        indices = tris.reshape(-1).astype(np.uint32)

        bv_pos = _append_chunk(pos.tobytes(), 34962)
        acc_pos = len(accessors)
        accessors.append(
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": len(pos),
                "type": "VEC3",
                "min": pos.min(axis=0).tolist(),
                "max": pos.max(axis=0).tolist(),
            }
        )

        bv_norm = _append_chunk(normals.tobytes(), 34962)
        acc_norm = len(accessors)
        accessors.append(
            {"bufferView": bv_norm, "componentType": 5126, "count": len(normals), "type": "VEC3"}
        )

        bv_col = _append_chunk(col.tobytes(), 34962)
        acc_col = len(accessors)
        accessors.append(
            {"bufferView": bv_col, "componentType": 5126, "count": len(col), "type": "VEC3"}
        )

        bv_idx = _append_chunk(indices.tobytes(), 34963)
        acc_idx = len(accessors)
        accessors.append(
            {"bufferView": bv_idx, "componentType": 5125, "count": len(indices), "type": "SCALAR"}
        )

        mesh_idx = len(gltf_meshes)
        gltf_meshes.append(
            {
                "name": name or f"mesh_{idx}",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": acc_pos,
                            "NORMAL": acc_norm,
                            "COLOR_0": acc_col,
                        },
                        "indices": acc_idx,
                        "material": 0,
                    }
                ],
            }
        )
        nodes.append({"name": name or f"node_{idx}", "mesh": mesh_idx})

    bin_blob = b"".join(bin_chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "uav_world_gen"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": [
            {
                "name": "vertex_color_pbr",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.78,
                },
                "doubleSided": True,
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob

    out_path.write_bytes(header + json_chunk + bin_chunk)
    return out_path


def write_placed_meshes_glb(placed: Iterable[PlacedMesh], out_path: Path) -> Path:
    items = [
        (m.name, m.vertices, m.triangles, m.vertex_colors, m.color_rgb)
        for m in placed
    ]
    return write_meshes_glb(items, out_path, convert_to_gltf_yup=True)

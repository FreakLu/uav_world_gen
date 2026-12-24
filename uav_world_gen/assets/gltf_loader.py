"""Pure-Python glTF 2.0 loader & NWU normalizer with diffuse-texture vertex color baking."""
import base64
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from uav_world_gen.core.geometry import ENGINE_BASES

_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _quat_to_mat(q: List[float]) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _node_local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.eye(4, dtype=np.float64)
    if "translation" in node:
        t[:3, 3] = node["translation"]
    r = _quat_to_mat(node["rotation"]) if "rotation" in node else np.eye(4, dtype=np.float64)
    s = np.eye(4, dtype=np.float64)
    if "scale" in node:
        s[0, 0], s[1, 1], s[2, 2] = node["scale"]
    return t @ r @ s


def _load_buffer(gltf_dir: Path, buf: dict) -> bytes:
    uri = buf["uri"]
    if uri.startswith("data:"):
        _, payload = uri.split(",", 1)
        return base64.b64decode(payload)
    return (gltf_dir / uri).read_bytes()


def _read_accessor(gltf: dict, buffers: List[bytes], acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf = buffers[bv["buffer"]]
    dtype = np.dtype(_COMP_DTYPE[acc["componentType"]])
    n_comp = _TYPE_COUNT[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    elem_bytes = dtype.itemsize * n_comp

    if stride and stride != elem_bytes:
        out = np.empty((count, n_comp), dtype=dtype)
        for i in range(count):
            start = offset + i * stride
            out[i] = np.frombuffer(buf, dtype=dtype, count=n_comp, offset=start)
        arr = out
    else:
        arr = np.frombuffer(buf, dtype=dtype, count=count * n_comp, offset=offset).copy()
        if n_comp > 1:
            arr = arr.reshape(count, n_comp)
    return arr


def _load_image_rgb(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    try:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    except Exception:
        pass
    try:
        import cv2
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None:
            return bgr[:, :, ::-1].astype(np.float32) / 255.0
    except Exception:
        pass
    return None


def _sample_texture_colors(
    img_rgb: Optional[np.ndarray],
    uvs: Optional[np.ndarray],
    base_factor: Tuple[float, float, float],
    n_verts: int,
) -> np.ndarray:
    factor = np.asarray(base_factor, dtype=np.float32)
    if img_rgb is None or uvs is None or len(uvs) != n_verts:
        return np.tile(np.clip(factor, 0.0, 1.0), (n_verts, 1))
    h, w, _ = img_rgb.shape
    u = np.mod(uvs[:, 0], 1.0)
    v = np.mod(uvs[:, 1], 1.0)
    px = np.clip((u * (w - 1)).astype(np.int32), 0, w - 1)
    py = np.clip((v * (h - 1)).astype(np.int32), 0, h - 1)
    sampled = img_rgb[py, px] * factor
    return np.clip(sampled, 0.0, 1.0).astype(np.float32)


def _decimate_if_needed(
    verts: np.ndarray,
    tris: np.ndarray,
    vcolors: np.ndarray,
    max_triangles: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_triangles <= 0 or len(tris) <= max_triangles:
        return verts, tris, vcolors
    try:
        import open3d as o3d
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts.astype(np.float64))
        mesh.triangles = o3d.utility.Vector3iVector(tris.astype(np.int32))
        mesh.vertex_colors = o3d.utility.Vector3dVector(vcolors.astype(np.float64))
        simplified = mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_triangles))
        sv = np.asarray(simplified.vertices, dtype=np.float64)
        st = np.asarray(simplified.triangles, dtype=np.int32)
        sc = np.asarray(simplified.vertex_colors, dtype=np.float32)
        if len(sv) > 0 and len(st) > 0 and len(sc) == len(sv):
            return sv, st, sc
    except Exception:
        pass
    return verts, tris, vcolors


def load_and_normalize_gltf(
    gltf_path: Path,
    target_height_m: Optional[float] = None,
    max_triangles: int = 6500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a glTF 2.0 scene, bake diffuse textures to vertex colors, and normalize to NWU metres."""
    gltf_path = Path(gltf_path)
    gltf_dir = gltf_path.parent
    gltf = json.loads(gltf_path.read_text(encoding="utf-8"))
    buffers = [_load_buffer(gltf_dir, b) for b in gltf.get("buffers", [])]

    images_cache: Dict[int, Optional[np.ndarray]] = {}

    def _get_material_appearance(mat_idx: Optional[int]) -> Tuple[Optional[np.ndarray], Tuple[float, float, float]]:
        if mat_idx is None or mat_idx >= len(gltf.get("materials", [])):
            return None, (0.72, 0.72, 0.72)
        mat = gltf["materials"][mat_idx]
        pbr = mat.get("pbrMetallicRoughness", {})
        bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        base_rgb = (float(bcf[0]), float(bcf[1]), float(bcf[2]))
        tex_info = pbr.get("baseColorTexture")
        if tex_info is not None:
            tex = gltf["textures"][tex_info["index"]]
            img_idx = tex.get("source")
            if img_idx is not None:
                if img_idx not in images_cache:
                    uri = gltf["images"][img_idx].get("uri", "")
                    images_cache[img_idx] = _load_image_rgb(gltf_dir / uri) if uri and not uri.startswith("data:") else None
                return images_cache[img_idx], base_rgb
        return None, base_rgb

    verts_all: List[np.ndarray] = []
    tris_all: List[np.ndarray] = []
    cols_all: List[np.ndarray] = []
    v_offset = 0

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])

    def _visit(node_idx: int, parent_mat: np.ndarray) -> None:
        nonlocal v_offset
        node = nodes[node_idx]
        world_mat = parent_mat @ _node_local_matrix(node)
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            for prim in mesh.get("primitives", []):
                if prim.get("mode", 4) != 4:
                    continue
                attrs = prim["attributes"]
                if "POSITION" not in attrs:
                    continue
                pos = _read_accessor(gltf, buffers, attrs["POSITION"]).astype(np.float64)
                uvs = _read_accessor(gltf, buffers, attrs["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in attrs else None
                if "indices" in prim:
                    idx_raw = _read_accessor(gltf, buffers, prim["indices"]).astype(np.int32).reshape(-1)
                else:
                    idx_raw = np.arange(len(pos), dtype=np.int32)
                if len(idx_raw) < 3:
                    continue
                tris = idx_raw[: (len(idx_raw) // 3) * 3].reshape(-1, 3)

                pos_h = np.hstack([pos, np.ones((len(pos), 1), dtype=np.float64)])
                pos_w = (pos_h @ world_mat.T)[:, :3]
                if np.linalg.det(world_mat[:3, :3]) < 0:
                    tris = tris[:, [0, 2, 1]]

                img_rgb, base_rgb = _get_material_appearance(prim.get("material"))
                cols = _sample_texture_colors(img_rgb, uvs, base_rgb, len(pos_w))

                verts_all.append(pos_w)
                tris_all.append(tris + v_offset)
                cols_all.append(cols)
                v_offset += len(pos_w)

        for child_idx in node.get("children", []):
            _visit(child_idx, world_mat)

    scene_idx = gltf.get("scene", 0)
    scenes = gltf.get("scenes", [])
    root_nodes = scenes[scene_idx].get("nodes", []) if scenes else list(range(len(nodes)))
    for r_idx in root_nodes:
        _visit(r_idx, np.eye(4, dtype=np.float64))

    if not verts_all:
        raise ValueError(f"No triangle primitives found in {gltf_path}")

    verts = np.vstack(verts_all)
    tris = np.vstack(tris_all)
    cols = np.vstack(cols_all)

    # Convert RH glTF Y-up -> RH NWU Z-up (det=+1, preserves winding)
    verts = verts @ ENGINE_BASES["gltf"].T

    # Decimate high-poly meshes before final normalization if Open3D is available
    verts, tris, cols = _decimate_if_needed(verts, tris, cols, max_triangles=max_triangles)

    # Uniformly scale to target realistic height
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    raw_h = max(z_max - z_min, 1e-6)
    if target_height_m is not None and target_height_m > 0:
        scale = float(target_height_m) / raw_h
        verts = verts * scale

    # Center XY and rest bottom flush on z=0
    cx = 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    cy = 0.5 * (verts[:, 1].min() + verts[:, 1].max())
    z0 = verts[:, 2].min()
    verts[:, 0] -= cx
    verts[:, 1] -= cy
    verts[:, 2] -= z0

    return verts.astype(np.float32), tris.astype(np.int32), cols.astype(np.float32)

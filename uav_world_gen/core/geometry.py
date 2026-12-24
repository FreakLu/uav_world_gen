"""Shared 3D NWU geometry primitives, coordinate transforms, and 2D/3D collision helpers."""
from typing import Iterable, Tuple

import numpy as np

# Engine basis conversions to Right-Handed NWU (+X forward, +Y left, +Z up, metres)
ENGINE_BASES = {
    "nwu": np.eye(3, dtype=np.float64),
    "gltf": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),  # RH Y-Up (+Z fwd, +X left) -> NWU (det=+1)
    "unity": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),  # LH Y-Up -> NWU (flip winding)
    "ue5": np.diag([0.01, -0.01, 0.01]).astype(np.float64),  # LH Z-Up cm -> NWU m (flip winding)
}


def box_mesh(
    x_min: float,
    y_min: float,
    z_min: float,
    x_max: float,
    y_max: float,
    z_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create an outward-facing axis-aligned box mesh (8 vertices, 12 triangles)."""
    if x_max <= x_min or y_max <= y_min or z_max <= z_min:
        raise ValueError(f"Degenerate box: ({x_min},{y_min},{z_min}) -> ({x_max},{y_max},{z_max})")
    verts = np.array(
        [
            [x_min, y_min, z_min],
            [x_max, y_min, z_min],
            [x_max, y_max, z_min],
            [x_min, y_max, z_min],
            [x_min, y_min, z_max],
            [x_max, y_min, z_max],
            [x_max, y_max, z_max],
            [x_min, y_max, z_max],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-Z)
            [4, 5, 6], [4, 6, 7],  # top (+Z)
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [1, 2, 6], [1, 6, 5],  # +X
            [3, 0, 4], [3, 4, 7],  # -X
        ],
        dtype=np.int32,
    )
    return verts, tris


def prism_mesh(
    sides: int,
    radius: float,
    height: float,
    center_xy: Tuple[float, float] = (0.0, 0.0),
    z_min: float = 0.0,
    yaw_rad: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a closed regular polygonal prism (cylinder when sides >= 12) standing on z_min."""
    if sides < 3 or radius <= 0 or height <= 0:
        raise ValueError("sides>=3, radius>0, height>0 required")
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False) + yaw_rad
    cx, cy = center_xy
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    bottom = np.column_stack([xs, ys, np.full(sides, z_min)])
    top = np.column_stack([xs, ys, np.full(sides, z_min + height)])
    c_bot = np.array([[cx, cy, z_min]])
    c_top = np.array([[cx, cy, z_min + height]])
    verts = np.vstack([bottom, top, c_bot, c_top]).astype(np.float64)
    ib, it = 2 * sides, 2 * sides + 1
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris.append([ib, j, i])  # bottom
        tris.append([it, sides + i, sides + j])  # top
        tris.append([i, j, sides + j])  # side 1
        tris.append([i, sides + j, sides + i])  # side 2
    return verts, np.asarray(tris, dtype=np.int32)


def transform_vertices(
    vertices: np.ndarray,
    yaw_rad: float = 0.0,
    scale: float = 1.0,
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Scale, rotate around +Z by yaw_rad, and translate vertices."""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (vertices * scale) @ rot.T + np.asarray(translation, dtype=np.float64)


def aabb_overlaps_2d(
    box: Tuple[float, float, float, float],
    others: Iterable[Tuple[float, float, float, float]],
    margin: float = 0.0,
) -> bool:
    """Check whether 2D AABB (xmin, ymin, xmax, ymax) intersects any box in others within margin."""
    ax0, ay0, ax1, ay1 = box
    for bx0, by0, bx1, by1 in others:
        if ax0 < bx1 + margin and ax1 + margin > bx0 and ay0 < by1 + margin and ay1 + margin > by0:
            return True
    return False

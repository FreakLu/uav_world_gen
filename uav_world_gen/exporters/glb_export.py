"""Scene geometry and a JSON index, independent of the world builder."""
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from uav_world_gen.core import WorldScene
from uav_world_gen.core.glb import write_placed_meshes_glb


def export_glb(scene: WorldScene, path: Path, exclude_categories=()) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    excluded = set(exclude_categories)
    return write_placed_meshes_glb((m for m in scene.meshes if m.category not in excluded), path)


def _native(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_scene_meta(scene: WorldScene, path: Path) -> dict:
    lo, hi = scene.bounds()
    meta = {
        "world_type": scene.world_type, "seed": scene.seed, "metadata": scene.metadata,
        "bounds": {"min": lo, "max": hi}, "coordinate_frame": "NWU_metres",
        "rooms": [asdict(room) for room in scene.rooms],
        "openings": [asdict(o) for o in scene.openings],
        "opening_counts": Counter(o.kind for o in scene.openings),
        "seed_points_xyz": scene.seed_points_xyz, "keepout_boxes_xy": scene.keepout_boxes_xy,
        "mesh_count": len(scene.meshes), "mesh_counts": Counter(m.category for m in scene.meshes),
        "triangle_count": sum(len(m.triangles) for m in scene.meshes),
    }
    path.write_text(json.dumps(meta, indent=2, default=_native, ensure_ascii=False), encoding="utf-8")
    return meta

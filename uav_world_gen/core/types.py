"""Shared data contracts decoupled from any specific world type or planner."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class AssetEntry:
    """Normalized 3D asset metadata in right-handed NWU metres (bottom at z=0, centered in XY)."""
    asset_id: str
    category: str
    path: Path
    size_xyz: Tuple[float, float, float]
    source: str = "local"
    license: str = "CC0"
    tags: Tuple[str, ...] = ()


@dataclass
class RoomMeta:
    """Axis-aligned room or corridor footprint in NWU metres."""
    room_id: str
    kind: str  # corridor_wide, corridor_narrow, corridor_short, office, lounge, bar, storage, ...
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    z_floor: float = 0.0
    z_ceil: float = 3.0

    @property
    def center_xy(self) -> Tuple[float, float]:
        return ((self.x_min + self.x_max) * 0.5, (self.y_min + self.y_max) * 0.5)

    @property
    def size_xy(self) -> Tuple[float, float]:
        return (self.x_max - self.x_min, self.y_max - self.y_min)


@dataclass
class OpeningMeta:
    """Traversable opening between two spaces (doorway or horizontal bar pass-through)."""
    opening_id: str
    kind: str  # doorway | bar_slot
    room_a: str
    room_b: str
    center: Tuple[float, float, float]
    normal_xy: Tuple[float, float]
    width: float
    z_min: float
    z_max: float


@dataclass
class PlacedMesh:
    """Single geometry element in a generated world (vertices/triangles in NWU metres)."""
    name: str
    category: str  # structure | wall | floor | ceiling | bar | wall_cabinet | furniture | tabletop | clutter
    vertices: np.ndarray  # (N, 3) float64
    triangles: np.ndarray  # (M, 3) int32
    color_rgb: Tuple[float, float, float] = (0.78, 0.78, 0.78)
    vertex_colors: Optional[np.ndarray] = None  # optional (N, 3) float32 in [0, 1]
    uvs: Optional[np.ndarray] = None  # optional (3*M, 2) float32
    texture_path: Optional[Path] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorldScene:
    """Universal world container passed to any exporter (GLB, previews, YOPO dataset, ROS sim)."""
    world_type: str
    seed: int
    meshes: List[PlacedMesh] = field(default_factory=list)
    rooms: List[RoomMeta] = field(default_factory=list)
    openings: List[OpeningMeta] = field(default_factory=list)
    keepout_boxes_xy: List[Tuple[float, float, float, float]] = field(default_factory=list)
    seed_points_xyz: List[Tuple[float, float, float]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.meshes:
            return np.zeros(3), np.zeros(3)
        mins = np.min([m.vertices.min(axis=0) for m in self.meshes if len(m.vertices)], axis=0)
        maxs = np.max([m.vertices.max(axis=0) for m in self.meshes if len(m.vertices)], axis=0)
        return mins, maxs

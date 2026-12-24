"""Fast numpy-only loader & instantiator for normalized NWU 3D furniture assets."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from uav_world_gen.assets.procedural import OFFLINE_EXTRA_SPECS, PROCEDURAL_SPECS
from uav_world_gen.core.geometry import transform_vertices
from uav_world_gen.core.types import AssetEntry, PlacedMesh


class AssetCatalog:
    """Category-indexed catalog of normalized 3D assets with automatic offline procedural fallback."""

    def __init__(self, assets_dir: Optional[Path] = None) -> None:
        self.assets_dir = Path(assets_dir).expanduser() if assets_dir is not None else None
        self._entries: Dict[str, AssetEntry] = {}
        self._subkind: Dict[str, str] = {}
        self._under_clearance: Dict[str, Optional[float]] = {}
        self._mesh_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float]]] = {}
        self._by_category: Dict[str, List[AssetEntry]] = {}
        self._load()

    def _register(
        self,
        entry: AssetEntry,
        subkind: str,
        under_clearance_z: Optional[float] = None,
    ) -> None:
        self._entries[entry.asset_id] = entry
        self._subkind[entry.asset_id] = subkind
        self._under_clearance[entry.asset_id] = under_clearance_z
        self._by_category.setdefault(entry.category, []).append(entry)

    def _load(self) -> None:
        loaded_from_disk = False
        if self.assets_dir is not None:
            catalog_path = self.assets_dir / "catalog.json"
            try:
                has_catalog = catalog_path.exists()
            except OSError:
                has_catalog = False
            if has_catalog:
                payload = json.loads(catalog_path.read_text(encoding="utf-8"))
                for rec in payload.get("assets", []):
                    npz_path = self.assets_dir / rec["path"]
                    if not npz_path.exists():
                        continue
                    entry = AssetEntry(
                        asset_id=rec["asset_id"],
                        category=rec["category"],
                        path=npz_path,
                        size_xyz=tuple(float(x) for x in rec["size_xyz"]),
                        source=rec.get("source", "local"),
                        license=rec.get("license", "CC0"),
                        tags=tuple(rec.get("tags", ())),
                    )
                    self._register(entry, rec.get("subkind", entry.category), rec.get("under_clearance_z"))
                    loaded_from_disk = True

        # Ensure every required category has at least procedural assets available offline
        specs = list(PROCEDURAL_SPECS) + list(OFFLINE_EXTRA_SPECS)
        for spec in specs:
            aid = spec["asset_id"]
            if aid in self._entries:
                continue
            if loaded_from_disk and spec in OFFLINE_EXTRA_SPECS and self._by_category.get(spec["category"]):
                continue
            verts, tris, cols = spec["builder"]()
            size_xyz = tuple(float(x) for x in (verts.max(axis=0) - verts.min(axis=0)))
            mean_rgb = tuple(float(x) for x in cols.mean(axis=0))
            self._mesh_cache[aid] = (verts.astype(np.float64), tris.astype(np.int32), cols.astype(np.float32), mean_rgb)
            entry = AssetEntry(
                asset_id=aid,
                category=spec["category"],
                path=Path(f"<procedural>/{aid}"),
                size_xyz=size_xyz,
                source="procedural",
                license="CC0",
                tags=tuple(spec.get("tags", ())),
            )
            self._register(entry, spec["subkind"], spec.get("under_clearance_z"))

    @property
    def categories(self) -> List[str]:
        return sorted(self._by_category.keys())

    def entries(
        self,
        category: str,
        subkind: Optional[str] = None,
        tags_any: Optional[Sequence[str]] = None,
    ) -> List[AssetEntry]:
        items = list(self._by_category.get(category, ()))
        if subkind is not None:
            items = [e for e in items if self._subkind.get(e.asset_id) == subkind]
        if tags_any:
            tag_set = set(tags_any)
            items = [e for e in items if tag_set.intersection(e.tags)]
        return items

    def get_entry(self, asset_id: str) -> AssetEntry:
        return self._entries[asset_id]

    def get_subkind(self, asset_id: str) -> str:
        return self._subkind.get(asset_id, self._entries[asset_id].category)

    def get_under_clearance(self, asset_id: str) -> Optional[float]:
        return self._under_clearance.get(asset_id)

    def load_mesh(self, asset_id: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float]]:
        if asset_id not in self._mesh_cache:
            entry = self._entries[asset_id]
            data = np.load(entry.path)
            verts = data["vertices"].astype(np.float64)
            tris = data["triangles"].astype(np.int32)
            cols = data["vertex_colors"].astype(np.float32)
            rgb = tuple(float(x) for x in data["default_rgb"]) if "default_rgb" in data else tuple(float(x) for x in cols.mean(axis=0))
            self._mesh_cache[asset_id] = (verts, tris, cols, rgb)
        return self._mesh_cache[asset_id]

    def instantiate(
        self,
        asset_id: str,
        name: str,
        mesh_category: str,
        translation: Tuple[float, float, float],
        yaw_rad: float = 0.0,
        scale: float = 1.0,
        extra_metadata: Optional[dict] = None,
    ) -> PlacedMesh:
        verts, tris, cols, rgb = self.load_mesh(asset_id)
        entry = self._entries[asset_id]
        w_verts = transform_vertices(verts, yaw_rad=yaw_rad, scale=scale, translation=translation)
        meta = {
            "asset_id": asset_id,
            "asset_category": entry.category,
            "subkind": self.get_subkind(asset_id),
            "source": entry.source,
            "scale": float(scale),
            "yaw_rad": float(yaw_rad),
        }
        if extra_metadata:
            meta.update(extra_metadata)
        return PlacedMesh(
            name=name,
            category=mesh_category,
            vertices=w_verts,
            triangles=tris.copy(),
            color_rgb=rgb,
            vertex_colors=cols.copy(),
            metadata=meta,
        )

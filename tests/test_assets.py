import tempfile
import unittest
from pathlib import Path

import numpy as np

from uav_world_gen.assets import AssetCatalog
from uav_world_gen.assets.procedural import PROCEDURAL_SPECS
from uav_world_gen.core.geometry import ENGINE_BASES
from uav_world_gen.core.glb import write_placed_meshes_glb


class AssetsTest(unittest.TestCase):
    def test_gltf_basis_is_proper_rotation(self) -> None:
        r = ENGINE_BASES["gltf"]
        self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=6)
        self.assertTrue(np.allclose(r.T @ r, np.eye(3)))

    def test_procedural_staples_normalized_and_under_desk_clear(self) -> None:
        for spec in PROCEDURAL_SPECS:
            verts, tris, cols = spec["builder"]()
            self.assertGreater(len(verts), 8)
            self.assertGreater(len(tris), 4)
            self.assertEqual(len(cols), len(verts))
            self.assertAlmostEqual(float(verts[:, 2].min()), 0.0, places=5)
            cx = 0.5 * (verts[:, 0].min() + verts[:, 0].max())
            cy = 0.5 * (verts[:, 1].min() + verts[:, 1].max())
            self.assertAlmostEqual(float(cx), 0.0, places=5)
            self.assertAlmostEqual(float(cy), 0.0, places=5)
            if spec["asset_id"] == "proc_workstation_desk":
                # Center region under tabletop must have zero geometry below 0.67m
                blocked = (np.abs(verts[:, 0]) < 0.25) & (np.abs(verts[:, 1]) < 0.55) & (verts[:, 2] < 0.67)
                self.assertFalse(bool(np.any(blocked)))
                self.assertAlmostEqual(float(verts[:, 2].max()), 0.75, places=3)

    def test_offline_catalog_and_glb_export(self) -> None:
        cat = AssetCatalog(assets_dir=Path("/nonexistent_uav_assets_dir"))
        for req in ("desks", "chairs", "sofas", "cabinets", "tabletop", "decor", "people"):
            self.assertGreater(len(cat.entries(req)), 0, f"missing fallback for {req}")

        desk_id = cat.entries("desks")[0].asset_id
        placed = cat.instantiate(desk_id, name="desk_0", mesh_category="furniture", translation=(2.0, -1.0, 0.0), yaw_rad=0.5)
        self.assertAlmostEqual(float(placed.vertices[:, 2].min()), 0.0, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            glb_path = write_placed_meshes_glb([placed], Path(tmp) / "desk.glb")
            raw = glb_path.read_bytes()
            self.assertEqual(raw[:4], b"glTF")
            self.assertGreater(len(raw), 512)


if __name__ == "__main__":
    unittest.main()

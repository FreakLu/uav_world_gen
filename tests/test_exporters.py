import csv
import importlib.util
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import numpy as np

from uav_world_gen.core import OpeningMeta, PlacedMesh, RoomMeta, WorldScene
from uav_world_gen.core.geometry import box_mesh
from uav_world_gen.exporters import export_world
from uav_world_gen.exporters.preview import VIEWS, _reachable, draw_connectivity_map, render_previews
from uav_world_gen.exporters.yopo_dataset import export_yopo_dataset
from uav_world_gen.worlds.indoor import build_indoor_world


def read_glb(path):
    with path.open("rb") as f:
        magic, version, length, size, chunk = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, length, chunk) != (b"glTF", 2, path.stat().st_size, b"JSON"):
            raise ValueError("Invalid GLB header")
        return json.loads(f.read(size))


class ExporterTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Deliberately independent of any registered world or local catalog.
        self.scene = WorldScene("fixture", 123)
        for role, limits in [
            ("floor", (-3, -2, -.1, 3, 2, 0)), ("ceiling", (-3, -2, 3, 3, 2, 3.1)),
            ("west", (-3.1, -2, 0, -3, 2, 3)), ("east", (3, -2, 0, 3.1, 2, 3)),
            ("north", (-3, 2, 0, 3, 2.1, 3)), ("south", (-3, -2.1, 0, 3, -2, 3)),
            ("block", (1, -.5, 0, 2, .5, 2)),
        ]:
            self.scene.meshes.append(PlacedMesh(role, role, *box_mesh(*limits)))
        self.scene.meshes[0].vertex_colors = np.tile([.2, .5, .7], (8, 1))
        self.scene.rooms = [RoomMeta("a", "test", -3, -2, 0, 2), RoomMeta("b", "annex", 0, -2, 3, 2)]
        self.scene.openings = [OpeningMeta("gate", "doorway", "a", "b", (0, 0, 1), (1, 0), 1, 0, 2)]
        self.scene.seed_points_xyz = [(-1., 0., 1.25), (1.5, 0., 1.)]

    def test_glb_categories_and_metadata(self):
        export_world(self.scene, self.root, {}, render_previews=False)
        self.assertFalse((self.root / "previews").exists())
        full = read_glb(self.root / "world.glb")
        cut = read_glb(self.root / "world_cutaway.glb")
        self.assertEqual(len(full["meshes"]), 7)
        self.assertEqual(len(cut["meshes"]), 6)
        self.assertNotIn("ceiling", {m["name"] for m in cut["meshes"]})
        self.assertIn("COLOR_0", full["meshes"][0]["primitives"][0]["attributes"])
        meta = json.loads((self.root / "scene_meta.json").read_text())
        self.assertEqual(meta["seed"], 123)
        self.assertEqual(meta["mesh_counts"]["ceiling"], 1)
        self.assertEqual(meta["bounds"]["max"], [3.1, 2.1, 3.1])
        self.assertEqual(meta["openings"][0]["room_b"], "b")
        self.assertEqual(meta["rooms"][0]["room_id"], "a")

    def test_map_connected_and_disconnected(self):
        path = self.root / "map.png"
        self.assertEqual(_reachable(self.scene), {"a", "b"})
        draw_connectivity_map(self.scene, path)
        before = path.read_bytes()
        self.scene.openings.clear()
        self.assertEqual(_reachable(self.scene), {"a"})
        draw_connectivity_map(self.scene, path)
        self.assertNotEqual(before, path.read_bytes())
        with Image.open(path) as image:
            self.assertEqual(image.size, (1800, 1320))
            image.verify()

    def test_optional_open3d(self):
        with patch.dict("sys.modules", {"open3d": None}), self.assertWarnsRegex(UserWarning, "Open3D"):
            export_world(self.scene, self.root, {})
        self.assertTrue((self.root / "previews/07_connectivity_map.png").is_file())
        self.assertTrue((self.root / "world.glb").is_file())

    @unittest.skipUnless(importlib.util.find_spec("open3d"), "Requires Open3D")
    def test_yopo_round_trip(self):
        import open3d as o3d

        cfg = {"yopo_export": {"samples": 5, "index": 2, "safe_dist": .28, "voxel_size": .05}}
        report = export_yopo_dataset(self.scene, self.root, cfg)
        self.assertEqual(report, json.loads((self.root / "export_report.json").read_text()))
        self.assertLess(report["median_error_m"], .03)
        self.assertGreaterEqual(report["min_clearance_m"], .28)
        cloud = o3d.io.read_point_cloud(str(self.root / "pointcloud-2.ply"))
        self.assertEqual(len(cloud.points), report["points"])
        with (self.root / "pose-2.csv").open() as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0], ["px", "py", "pz", "qw", "qx", "qy", "qz"])
        self.assertEqual(len(rows), 6)
        for i, pose in enumerate(rows[1:]):
            x, y, z, *quat = map(float, pose)
            self.assertTrue(.55 <= z <= 2.55)
            self.assertFalse(1 <= x <= 2 and -.5 <= y <= .5 and z < 2)
            self.assertAlmostEqual(np.linalg.norm(quat), 1.)
            with Image.open(self.root / "2" / f"img_{i}.png") as image:
                depth = np.asarray(image)
                self.assertEqual(depth.shape, (480, 640))
                self.assertTrue(280 <= depth.min() and depth.max() < 8000)

    @unittest.skipUnless(os.environ.get("UAV_TEST_EGL") == "1", "Requires a working EGL device")
    def test_gpu_semantic_previews(self):
        scene = build_indoor_world({}, 0)
        render_previews(scene, self.root)
        for name in (*VIEWS, "07_connectivity_map"):
            with Image.open(self.root / f"{name}.png") as image:
                self.assertGreaterEqual(image.width, 1280)
                self.assertGreaterEqual(image.height, 720)
                self.assertGreater(np.asarray(image).std(), 8)

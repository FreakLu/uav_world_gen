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
from uav_world_gen.exporters.sampling import KINDS, quotas
from uav_world_gen.exporters.yopo_dataset import build_raycast_scene, export_yopo_dataset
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

    def test_skip_glb_and_quotas(self):
        export_world(self.scene, self.root, {}, render_previews=False, no_glb=True)
        self.assertTrue((self.root / "scene_meta.json").exists())
        self.assertFalse(list(self.root.glob("*.glb")))
        weights = dict(zip(KINDS, [.30, .16, .16, .22, .16]))
        self.assertEqual(list(quotas(dict(samples=80, sampling_weights=weights)).values()),
                         [24, 13, 13, 17, 13])
        with self.assertRaises(ValueError):
            quotas({"sampling_weights": {"under_desk": -1}})

    @unittest.skipUnless(importlib.util.find_spec("open3d"), "Requires Open3D")
    def test_targeted_compact_dataset(self):
        scene = build_indoor_world({"assets_dir": str(self.root)}, 0)
        cfg = {"yopo_export": {"sampling_weights": dict.fromkeys(KINDS, 1),
                               "samples": 15, "compact_xyz_ply": True, "safe_dist": .28},
               "camera": {"width": 160, "height": 120, "fx": 96., "fy": 96., "cx": 80., "cy": 60.}}
        report = export_yopo_dataset(scene, self.root, cfg)
        self.assertLess(report["median_error_mm"], 30)
        self.assertEqual(report["sampling_counts"], dict.fromkeys(KINDS, 3))
        path = self.root / "pointcloud-0.ply"
        with path.open("rb") as f:
            header = f.read(256).split(b"end_header\n")[0]
        self.assertIn(b"format binary_little_endian", header)
        self.assertEqual(header.count(b"property float"), 3)
        self.assertEqual(path.stat().st_size, len(header)+11+12*report["points"])
        poses = np.loadtxt(self.root / "pose-0.csv", skiprows=1, delimiter=",")
        distances = build_raycast_scene(scene).compute_distance(poses[:, :3].astype(np.float32)).numpy()
        self.assertTrue((distances >= .28).all())
        meshes = {m.name: m for m in scene.meshes}
        openings = {o.opening_id: o for o in scene.openings}
        for frame, pose in zip(report["frames"], poses):
            key, name = frame["kind"], frame["target"]
            np.testing.assert_allclose(pose[:3], frame["xyz"], atol=1e-5)
            if key == "general_free":
                self.assertGreaterEqual(pose[2], .55)
            elif key == "opening_approach":
                offset = np.asarray(openings[name].center) - pose[:3]
                self.assertTrue(.6 <= np.linalg.norm(offset) <= 2.2)
                self.assertAlmostEqual(offset[2], 0., places=5)
                self.assertGreater(offset[:2] @ np.array([1-2*pose[6]**2, 2*pose[3]*pose[6]]), 0)
            else:
                lo, hi = meshes[name].vertices.min(0), meshes[name].vertices.max(0)
                if key == "crowd_corridor":
                    self.assertTrue(.6 <= np.linalg.norm(pose[:3]-(lo+hi)/2) <= 2.)
                else:
                    self.assertTrue(((pose[:2] >= lo[:2]) & (pose[:2] <= hi[:2])).all())
                    if key == "under_desk":
                        self.assertTrue(.22 <= pose[2] <= .58)
                    else:
                        self.assertTrue(.14 <= pose[2]-hi[2] <= .45)

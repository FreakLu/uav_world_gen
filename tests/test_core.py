import unittest
import numpy as np

from uav_world_gen.core import RoomMeta, WorldScene, get_world, list_worlds, register_world
from uav_world_gen.core.geometry import aabb_overlaps_2d, box_mesh, prism_mesh, transform_vertices


class CoreTest(unittest.TestCase):
    def test_box_and_prism_geometry(self):
        v, t = box_mesh(0, 0, 0, 2, 3, 4)
        self.assertEqual(v.shape, (8, 3))
        self.assertEqual(t.shape, (12, 3))
        np.testing.assert_allclose(v.min(0), [0, 0, 0])
        np.testing.assert_allclose(v.max(0), [2, 3, 4])

        pv, pt = prism_mesh(6, radius=0.5, height=1.2, center_xy=(1.0, -2.0), z_min=0.3)
        self.assertEqual(pv.shape, (14, 3))
        self.assertEqual(pt.shape, (24, 3))
        self.assertAlmostEqual(pv[:, 2].min(), 0.3)
        self.assertAlmostEqual(pv[:, 2].max(), 1.5)

    def test_transform_and_overlap(self):
        pts = np.array([[1.0, 0.0, 0.0]])
        out = transform_vertices(pts, yaw_rad=np.pi / 2, scale=2.0, translation=(1.0, 2.0, 3.0))
        np.testing.assert_allclose(out, [[1.0, 4.0, 3.0]], atol=1e-6)
        self.assertTrue(aabb_overlaps_2d((0, 0, 1, 1), [(0.9, 0.9, 2, 2)]))
        self.assertFalse(aabb_overlaps_2d((0, 0, 1, 1), [(1.2, 0, 2, 1)], margin=0.1))

    def test_world_registry(self):
        register_world("_dummy_test", lambda cfg, seed: WorldScene("_dummy_test", seed, rooms=[RoomMeta("r0", "office", 0, 0, 4, 4)]))
        self.assertIn("_dummy_test", list_worlds())
        scene = get_world("_dummy_test")({}, 7)
        self.assertEqual(scene.seed, 7)
        self.assertEqual(scene.rooms[0].center_xy, (2.0, 2.0))


if __name__ == "__main__":
    unittest.main()

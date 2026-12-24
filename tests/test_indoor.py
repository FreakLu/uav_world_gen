import unittest
from collections import Counter, deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ruamel.yaml import YAML

from uav_world_gen.core import get_world
from uav_world_gen.core.geometry import aabb_overlaps_2d
from uav_world_gen.worlds.indoor import build_indoor_world


def mesh_limits(scene):
    return (np.array([m.vertices.min(0) for m in scene.meshes]),
            np.array([m.vertices.max(0) for m in scene.meshes]))


def hits(lo, hi, minimum, maximum):
    return np.flatnonzero(((lo < maximum - 1e-7) & (hi > minimum + 1e-7)).all(1))


def center_clearance(mesh):
    """Intersect a vertical line with triangle interiors, not just the desk's vertices."""
    xy = (mesh.vertices.min(0) + mesh.vertices.max(0))[:2] / 2
    a, b, c = mesh.vertices[mesh.triangles].transpose(1, 0, 2)
    edges = np.stack((b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]), axis=2)
    valid = np.abs(np.linalg.det(edges)) > 1e-10
    weights = np.linalg.solve(edges[valid], (xy - a[valid, :2])[:, :, None])[:, :, 0]
    inside = (weights.min(1) >= -1e-7) & (weights.sum(1) <= 1.0000001)
    z = a[valid, 2] + weights[:, 0] * (b-a)[valid, 2] + weights[:, 1] * (c-a)[valid, 2]
    return z[inside].min()


class IndoorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "configs" / "indoor_office.yaml"
        cls.cfg = YAML(typ="safe").load(path)
        cls.scenes = [get_world("indoor")(cls.cfg, seed) for seed in range(3)]

    def test_registry_and_reproducibility(self):
        self.assertIs(get_world("indoor"), build_indoor_world)
        topologies = set()
        for seed, scene in enumerate(self.scenes):
            repeat = build_indoor_world(self.cfg, seed)
            self.assertEqual(scene.rooms, repeat.rooms)
            self.assertEqual(scene.openings, repeat.openings)
            self.assertEqual(scene.seed_points_xyz, repeat.seed_points_xyz)
            self.assertEqual(len(scene.meshes), len(repeat.meshes))
            for a, b in zip(scene.meshes, repeat.meshes):
                self.assertEqual((a.name, a.metadata), (b.name, b.metadata))
                self.assertTrue(np.array_equal(a.vertices, b.vertices))
                self.assertTrue(np.array_equal(a.triangles, b.triangles))
            ids = {r.room_id: i for i, r in enumerate(scene.rooms)}
            topologies.add(tuple((ids[o.room_a], ids[o.room_b]) for o in scene.openings
                                 if o.kind == "doorway"))
        self.assertEqual(len(topologies), 3)

    def test_connected_corridors(self):
        for scene in self.scenes:
            graph = {r.room_id: set() for r in scene.rooms}
            for o in scene.openings:
                if o.kind in ("doorway", "passage"):
                    graph[o.room_a].add(o.room_b)
                    graph[o.room_b].add(o.room_a)
            visited = set()
            queue = deque([scene.rooms[-1].room_id])
            while queue:
                node = queue.popleft()
                if node not in visited:
                    visited.add(node)
                    queue.extend(graph[node] - visited)
            self.assertEqual(visited, set(graph))
            for kind, limits in self.cfg["layout"]["corridor_widths"].items():
                short = kind == "short_len"
                name = "corridor_short" if short else "corridor_" + kind
                corridors = [r for r in scene.rooms if r.kind == name]
                self.assertTrue(corridors)
                for r in corridors:
                    dimension = (max if short else min)(r.size_xy)
                    self.assertTrue(limits[0] <= dimension <= limits[1])
                    if short:
                        exits = [o for o in scene.openings if o.room_a == r.room_id and o.kind == "doorway"]
                        self.assertEqual(len(exits), 1)
                        self.assertFalse(exits[0].room_b.startswith("corridor"))
                        self.assertAlmostEqual(abs(exits[0].center[1] - r.center_xy[1]),
                                               (dimension + scene.metadata["wall_thickness"]) / 2)

    def test_irregular_topology(self):
        for scene in self.scenes:
            rooms = {r.room_id: r for r in scene.rooms}
            groups = scene.metadata["compound_rooms"]
            self.assertTrue({"L", "T"} <= {g["shape"] for g in groups})
            halls = {k for k, r in rooms.items() if r.kind.startswith("corridor")}
            links = [o for o in scene.openings if o.kind == "passage"]
            self.assertGreaterEqual(sum({o.room_a, o.room_b} <= halls for o in links), len(halls))
            for group in groups:
                head, stem = (rooms[k] for k in group["members"])
                self.assertGreater(head.size_xy[0], stem.size_xy[0])
                if group["shape"] == "T":
                    self.assertTrue(head.x_min < stem.x_min < stem.x_max < head.x_max)
                opening = next(o for o in links if {o.room_a, o.room_b} == set(group["members"]))
                self.assertAlmostEqual(opening.width, stem.size_xy[0])
            elbows = [r for r in rooms.values() if r.kind == "corridor_elbow"]
            self.assertGreaterEqual(len(elbows), 4)
            for r in elbows:
                normals = {abs(o.normal_xy[0]) for o in links if r.room_id in (o.room_a, o.room_b)}
                self.assertEqual(normals, {0, 1})
            self.assertTrue(any(m.category == "corridor_baffle" for m in scene.meshes))
            self.assertTrue({"window_slot", "high_transom"} <= {o.kind for o in scene.openings})

    def test_openings_and_suspended_geometry(self):
        for scene in self.scenes:
            lo, hi = mesh_limits(scene)
            slots = [o for o in scene.openings if o.kind == "bar_slot"]
            self.assertGreaterEqual(len(slots), self.cfg["layout"]["bar_pass_through"]["min_count"])
            for o in scene.openings:
                if o.kind == "doorway":
                    self.assertTrue(1. <= o.width <= 1.35 and 2.1 <= o.z_max <= 2.25)
                    self.assertEqual(o.z_min, 0)
                elif o.kind == "passage":
                    self.assertGreaterEqual(o.width, .95)
                    continue
                elif o.kind == "window_slot":
                    self.assertTrue(1.05 <= o.width <= 1.85 and .92 <= o.z_min <= 1.15)
                    self.assertTrue(.95 <= o.z_max - o.z_min <= 1.20)
                elif o.kind == "high_transom":
                    self.assertTrue(1 <= o.width <= 1.75 and 1.85 <= o.z_min <= 2.08)
                    self.assertTrue(.72 <= o.z_max - o.z_min <= .92)
                else:
                    self.assertGreaterEqual(o.width, 1.6)
                    self.assertTrue(.95 <= o.z_min <= 1.08 and .9 <= o.z_max - o.z_min <= 1.15)
                    for z in (o.z_min - .02, o.z_max + .02):
                        point = np.array([*o.center[:2], z])
                        self.assertTrue(hits(lo, hi, point - .001, point + .001).size)
                half = np.array([.45 if n else o.width / 2 for n in o.normal_xy] +
                                [(o.z_max - o.z_min) / 2])
                self.assertEqual(hits(lo, hi, o.center - half, o.center + half).size, 0, o.opening_id)
            categories = Counter(m.category for m in scene.meshes)
            self.assertTrue(categories["wall_cabinet"] and categories["ceiling_fixture"])
            self.assertEqual(categories["ceiling"], 1)
            for i, m in enumerate(scene.meshes):
                if m.category == "wall_cabinet":
                    self.assertTrue(1.55 <= lo[i, 2] <= 1.95)
                elif m.category == "ceiling_fixture":
                    self.assertGreaterEqual(lo[i, 2], 2.45)
                elif m.category == "ceiling":
                    np.testing.assert_allclose((hi[i]-lo[i])[:2], self.cfg["layout"]["footprint_xy"])

    def test_clearance_and_seeds(self):
        for scene in self.scenes:
            lo, hi = mesh_limits(scene)
            for i, m in enumerate(scene.meshes):
                collisions = [scene.meshes[j].name for j in hits(lo[:i], hi[:i], lo[i], hi[i])]
                expected = [m.metadata["seat"]] if "seat" in m.metadata else []
                self.assertEqual(collisions, expected, m.name)
                if m.category in ("furniture", "tabletop", "clutter", "wall_cabinet", "people"):
                    xy = (*lo[i, :2], *hi[i, :2])
                    self.assertFalse(aabb_overlaps_2d(xy, scene.keepout_boxes_xy), m.name)
            self.assertEqual(len(scene.rooms), len(scene.seed_points_xyz))
            for room, point in zip(scene.rooms, scene.seed_points_xyz):
                x, y, z = point
                self.assertTrue(room.x_min < x < room.x_max and room.y_min < y < room.y_max)
                self.assertTrue(0 < z < room.z_ceil)
                p = np.array(point)
                self.assertEqual(hits(lo, hi, p-.28, p+.28).size, 0)

    def test_flight_paths_after_furnishing(self):
        # Independent of the opening graph. Inflate all obstacles and flood a horizontal slice.
        step, radius = .10, self.cfg["yopo_export"]["safe_dist"]
        for scene in self.scenes:
            footprint = np.asarray(self.cfg["layout"]["footprint_xy"])
            free = np.ones(np.ceil(footprint / step).astype(int) + 1, dtype=bool)
            lo, hi = mesh_limits(scene)
            for lower, upper in zip(lo - radius, hi + radius):
                if lower[2] < 1.4 < upper[2]:
                    a, b = np.maximum(0, np.ceil(lower[:2] / step).astype(int))
                    c, d = np.floor(upper[:2] / step).astype(int)
                    free[a:c+1, b:d+1] = False
            points = [(round(x / step), round(y / step)) for x, y, _ in scene.seed_points_xyz]
            queue = deque([points[0]])
            visited = set()
            while queue:
                x, y = queue.popleft()
                if not free[x, y] or (x, y) in visited:
                    continue
                visited.add((x, y))
                queue.extend([(x-1, y), (x+1, y), (x, y-1), (x, y+1)])
            self.assertTrue(set(points) <= visited)

    def check_furniture(self, scene):
        roles = Counter((m.metadata.get("room_id"), m.metadata.get("role")) for m in scene.meshes)
        required = {"office_open": ("desk", "desk_chair", "shelf"), "meeting": ("meeting_table", "chair"),
                    "lounge": ("sofa", "coffee_table", "armchair"), "storage": ("shelf", "crate"),
                    "bar_lounge": ("bar_stool", "round_table", "countertop")}
        self.assertTrue(set(required) <= {r.kind for r in scene.rooms})
        for room in scene.rooms:
            for role in required.get(room.kind, ()):
                self.assertGreater(roles[room.room_id, role], 0, (room.room_id, role))
            if room.kind == "bar_lounge":
                self.assertIn(roles[room.room_id, "bar_stool"], range(2, 5))
            if room.kind == "office_open":
                self.assertEqual(roles[room.room_id, "desk"], roles[room.room_id, "desk_chair"])
        by_name = {m.name: m for m in scene.meshes}
        on_top = Counter(m.metadata.get("support") for m in scene.meshes)
        for mesh in scene.meshes:
            role = mesh.metadata.get("role")
            if role == "desk":
                self.assertGreaterEqual(center_clearance(mesh), self.cfg["furnishing"]["desk_clearance_min"])
                self.assertIn(on_top[mesh.name], range(2, 6))
            if role == "countertop":
                self.assertIn(on_top[mesh.name], range(3, 7))
            support = mesh.metadata.get("support")
            if support:
                base = by_name[support].vertices
                self.assertAlmostEqual(mesh.vertices[:, 2].min(), base[:, 2].max())
                self.assertTrue((mesh.vertices[:, :2] >= base.min(0)[:2]).all())
                self.assertTrue((mesh.vertices[:, :2] <= base.max(0)[:2]).all())
            if mesh.category == "clutter":
                low, high = (.06, .28) if support else (.22, .65)
                size = np.ptp(mesh.vertices, axis=0)
                self.assertTrue(((size >= low) & (size <= high)).all())
        assets = sum("asset_id" in m.metadata for m in scene.meshes)
        unknown = sum(m.category == "clutter" for m in scene.meshes)
        self.assertGreater(unknown, 0)
        self.assertAlmostEqual(assets / (assets + unknown), .8, delta=.03)

    def test_furniture_and_offline_fallback(self):
        for scene in self.scenes:
            self.check_furniture(scene)
        with TemporaryDirectory() as empty:
            self.check_furniture(build_indoor_world(dict(self.cfg, assets_dir=empty), 0))

    def test_optional_features_and_ratios(self):
        layout = dict(self.cfg["layout"], doorway={"open_leaf_prob": 0},
                      ceiling_fixtures={"enabled": False}, wall_cabinets={"enabled": False},
                      bar_pass_through={"enabled": False}, wall_openings={"enabled": False})
        furnishing = dict(self.cfg["furnishing"], unknown_clutter_ratio=0, real_asset_ratio=1,
                          people={"enabled": False})
        scene = build_indoor_world(dict(self.cfg, layout=layout, furnishing=furnishing), 1)
        excluded = {"people", "bar", "ceiling_fixture", "wall_cabinet", "door_leaf", "clutter"}
        self.assertFalse(excluded & {m.category for m in scene.meshes})
        self.assertTrue(all(o.kind in ("passage", "doorway") for o in scene.openings))

    def test_custom_counts_and_obstacle_mix(self):
        layout = dict(self.cfg["layout"], bar_pass_through={"min_count": 3})
        furnishing = dict(self.cfg["furnishing"], unknown_clutter_ratio=.1, real_asset_ratio=.9,
                          tabletop_items_per_desk=[4, 4], bar_items_per_counter=[6, 6])
        scene = build_indoor_world(dict(self.cfg, layout=layout, furnishing=furnishing), 2)
        self.assertEqual(sum(o.kind == "bar_slot" for o in scene.openings), 3)
        assets = sum("asset_id" in mesh.metadata for mesh in scene.meshes)
        unknown = sum(mesh.category == "clutter" for mesh in scene.meshes)
        self.assertAlmostEqual(unknown / (assets + unknown), .1, delta=.01)
        counts = Counter(m.metadata.get("support") for m in scene.meshes)
        for mesh in scene.meshes:
            if mesh.metadata.get("role") == "desk":
                self.assertEqual(counts[mesh.name], 4)
            if mesh.metadata.get("role") == "countertop":
                self.assertEqual(counts[mesh.name], 6)

    def test_large_density_people_and_reachability(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "indoor_office_large.yaml"
        cfg = YAML(typ="safe").load(path)
        scene = build_indoor_world(cfg, 0)
        self.assertGreaterEqual(len(scene.rooms), 30)
        self.assertEqual(scene.metadata["footprint_xy"], (56., 48.))
        self.assertGreaterEqual(sum(o.kind == "window_slot" for o in scene.openings), 8)
        self.assertGreaterEqual(sum(o.kind == "high_transom" for o in scene.openings), 6)
        people = [m for m in scene.meshes if m.category == "people"]
        self.assertEqual(len({m.metadata["asset_id"] for m in people}), 4)
        self.assertEqual(sum(m.metadata["role"] == "corridor_person" for m in people), 14)
        meshes = {m.name: m for m in scene.meshes}
        for person in people:
            if "seat" in person.metadata:
                chair = meshes[person.metadata["seat"]]
                self.assertEqual(person.metadata["yaw_rad"], chair.metadata["yaw_rad"])
            a, b = person.vertices.min(0), person.vertices.max(0)
            self.assertFalse(aabb_overlaps_2d((*a[:2], *b[:2]), scene.keepout_boxes_xy))
        total = scene.metadata["asset_count"] + scene.metadata["unknown_count"]
        self.assertAlmostEqual(scene.metadata["asset_count"] / total, .8, delta=.01)
        self.scenes = [scene]
        self.cfg = cfg
        self.test_connected_corridors()
        self.test_flight_paths_after_furnishing()

    def test_large_alternate_axis(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "indoor_office_large.yaml"
        cfg = YAML(typ="safe").load(path)
        scene = build_indoor_world(cfg, 1)
        lo, hi = scene.bounds()
        np.testing.assert_allclose(hi[:2]-lo[:2], cfg["layout"]["footprint_xy"])
        self.assertTrue(any(r.kind == "corridor_wide" and r.size_xy[1] > r.size_xy[0]
                            for r in scene.rooms))
        for o in scene.openings:
            self.assertAlmostEqual(np.linalg.norm(o.normal_xy), 1.)
        self.scenes = [scene]
        self.cfg = cfg
        self.test_flight_paths_after_furnishing()
        self.test_clearance_and_seeds()

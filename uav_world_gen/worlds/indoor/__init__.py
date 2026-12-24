"""Fully connected indoor office generator."""
from math import pi
from pathlib import Path
from random import Random

from uav_world_gen.assets import AssetCatalog
from uav_world_gen.core import WorldScene, register_world

from .features import build_features
from .floorplan import build_floorplan
from .furnish import Furnisher, UnreachableRoom


def _quarter_turn(scene, width):
    """Map a plan grown along the short axis back to the configured NWU footprint."""
    def xy(x, y):
        return width-y, x

    def box(x0, y0, x1, y1):
        return width-y1, x0, width-y0, x1

    for m in scene.meshes:
        m.vertices[:, :2] = m.vertices[:, [1, 0]] * (-1, 1) + (width, 0)
        if "yaw_rad" in m.metadata:
            m.metadata["yaw_rad"] += pi/2
    for r in scene.rooms:
        r.x_min, r.y_min, r.x_max, r.y_max = box(r.x_min, r.y_min, r.x_max, r.y_max)
    for o in scene.openings:
        x, y, z = o.center
        o.center = (*xy(x, y), z)
        o.normal_xy = (-o.normal_xy[1], o.normal_xy[0])
    scene.seed_points_xyz = [(*xy(x, y), z) for x, y, z in scene.seed_points_xyz]
    scene.keepout_boxes_xy = [box(*b) for b in scene.keepout_boxes_xy]
    scene.metadata["footprint_xy"] = scene.metadata["footprint_xy"][::-1]
    for person in scene.metadata["people"]:
        person["xy"] = list(xy(*person["xy"]))


def build_indoor_world(cfg: dict, seed: int) -> WorldScene:
    rng = Random(seed)
    scene = WorldScene("indoor", seed)
    layout = cfg.get("layout", {})
    width, length = layout.get("footprint_xy", (32., 28.))
    turn = min(width, length) >= 45 and seed % 2
    if turn:
        layout = dict(layout, footprint_xy=(length, width))
    furnishing = cfg.get("furnishing", {})
    build_floorplan(scene, layout, rng, furnishing.get("room_types", ()))
    build_features(scene, layout, rng)
    catalog = AssetCatalog(Path(cfg.get("assets_dir", "~/uav_assets")))
    structure = len(scene.meshes)
    for attempt in range(5):
        try:
            Furnisher(scene, catalog, furnishing, rng).run()
            break
        except UnreachableRoom:
            if attempt == 4:
                raise
            # Redraw only movable contents, advancing the deterministic RNG stream.
            del scene.meshes[structure:]
            scene.seed_points_xyz.clear()
    if turn:
        _quarter_turn(scene, width)
    return scene


register_world("indoor", build_indoor_world)

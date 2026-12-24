"""Pass-through counters, suspended cabinets and overhead fixtures."""
from random import Random

from uav_world_gen.core import OpeningMeta, WorldScene
from uav_world_gen.core.geometry import aabb_overlaps_2d

from .floorplan import COUNTER_WIDTH, WALL, WOOD, block, rect


def _counter(scene: WorldScene, opening: OpeningMeta, depth: float) -> None:
    """Build across the main hall boundary, with work surfaces beside the flight path."""
    x, y, _ = opening.center
    thickness = scene.metadata["wall_thickness"]
    height = scene.metadata["ceiling_height"]
    low, high = opening.z_min, opening.z_max
    sign = opening.normal_xy[1]
    base = rect(1, x, y, COUNTER_WIDTH, thickness)
    block(scene, "bar", base, 0, low - .05, WOOD)
    block(scene, "bar", base, high, height, WALL)
    # Solid returns at either end support the lintel and back the two serving areas.
    flank = (COUNTER_WIDTH - opening.width) / 2
    for side in (-1, 1):
        center = x + side * (opening.width + flank) / 2
        block(scene, "bar", rect(1, center, y, flank, thickness), low, high, WALL)
    front = y + sign * (depth - thickness) / 2
    block(scene, "bar", rect(1, x, front, COUNTER_WIDTH, depth), low - .05, low,
          (.40, .30, .23), opening_id=opening.opening_id, room_id=opening.room_b,
          role="countertop")


def build_features(scene: WorldScene, layout: dict, rng: Random) -> None:
    height = scene.metadata["ceiling_height"]
    bar = layout.get("bar_pass_through", {})
    for opening in scene.openings:
        if opening.kind == "bar_slot":
            _counter(scene, opening, bar.get("counter_depth", .65))

    cabinets = layout.get("wall_cabinets", {})
    for room in scene.rooms:
        x, y = room.center_xy
        width, length = room.size_xy
        hall = room.kind.startswith("corridor")
        if layout.get("ceiling_fixtures", {}).get("enabled", True):
            horizontal = width >= length
            span = max(width, length)
            count = max(1, round(span / 3.6))
            for i in range(count):
                offset = span * ((i + .5) / count - .5)
                xy = rect(1, x + offset, y, 1.35, .34) if horizontal else rect(0, y + offset, x, 1.35, .34)
                block(scene, "ceiling_fixture", xy, max(2.45, height - rng.uniform(.12, .34)),
                      height, (.94, .92, .82), room_id=room.room_id)
        baffles = layout.get("corridor_baffles", {})
        if room.kind == "corridor_wide" and baffles.get("enabled", True):
            density = baffles.get("density", .4)
            for i in range(round(width * density / 5)):
                for _ in range(25):
                    reach = (length - .99) * rng.uniform(.35, .49)
                    side = rng.choice((-1, 1))
                    cx = rng.uniform(room.x_min + .6, room.x_max - .6)
                    xy = rect(1, cx, y + side*(length-reach)/2, .16, reach)
                    if not aabb_overlaps_2d(xy, scene.keepout_boxes_xy, .01):
                        block(scene, "corridor_baffle", xy, 0, rng.uniform(1., 2.32), WALL,
                              room_id=room.room_id)
                        scene.keepout_boxes_xy.append(xy)
                        break
        if hall or not cabinets.get("enabled", True):
            continue

        # Mount to either side wall. Keep the full doorway approach clear at all heights.
        installed = []
        density = cabinets.get("density", 1.)
        for side in rng.sample([-1, 1], 2) * round(length*density/3):
            w = rng.uniform(*cabinets.get("width_range", (.60, 1.40)))
            d = rng.uniform(*cabinets.get("depth_range", (.30, .55)))
            h = rng.uniform(*cabinets.get("height_range", (.55, .85)))
            z = rng.uniform(*cabinets.get("z_bottom_range", (1.55, 1.95)))
            cx = x + side * (width - d) / 2
            cy = y + rng.uniform(-.32, .32) * (length - w)
            xy = rect(0, cy, cx, w, d)
            if aabb_overlaps_2d(xy, scene.keepout_boxes_xy + installed, .06):
                continue
            block(scene, "wall_cabinet", xy, z, z + h, (.72, .65, .54), room_id=room.room_id)
            installed.append(xy)
            if len(installed) >= max(1, round(length*density/4)):
                break

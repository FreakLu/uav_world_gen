"""Rectangular partitions in metres. Room bounds exclude the wall thickness."""
from dataclasses import dataclass, field
from random import Random
from typing import List, Sequence, Tuple

from uav_world_gen.core import OpeningMeta, PlacedMesh, RoomMeta, WorldScene
from uav_world_gen.core.geometry import box_mesh

Rect = Tuple[float, float, float, float]
COUNTER_WIDTH = 4.2
WALL = (0.87, 0.85, 0.81)
TRIM = (0.54, 0.43, 0.34)
WOOD = (0.68, 0.49, 0.33)


def rect(axis, along, normal, width, depth) -> Rect:
    """axis is the wall normal index (0=X, 1=Y). 'along' runs along the wall."""
    a, b = along - width / 2, along + width / 2
    c, d = normal - depth / 2, normal + depth / 2
    return (c, a, d, b) if axis == 0 else (a, c, b, d)


def block(scene, kind, xy, bottom, top, color, **metadata):
    x0, y0, x1, y1 = xy
    mesh = PlacedMesh(f"{kind}_{len(scene.meshes)}", kind,
                      *box_mesh(x0, y0, bottom, x1, y1, top), color, metadata=metadata)
    scene.meshes.append(mesh)
    return mesh


@dataclass
class Wall:
    axis: int
    normal: float
    start: float
    end: float
    cuts: List[OpeningMeta] = field(default_factory=list)

    def span(self, start, end, thickness):
        return rect(self.axis, (start + end) / 2, self.normal, end - start, thickness)


def _door(scene, wall, opening, height, t, rng, probability):
    """The jambs sit outside the reported clear span. Leaves swing into rooms."""
    axis = wall.axis
    mid = opening.center[1 - axis]
    half = opening.width / 2
    top = opening.z_max
    for side in (-1, 1):
        jamb = rect(axis, mid + side * (half + .02), wall.normal, .04, t)
        block(scene, "door_frame", jamb, 0, top, TRIM)
    head = wall.span(mid - half - .04, mid + half + .04, t)
    block(scene, "door_frame", head, top, top + .05, TRIM)
    block(scene, "wall", head, top + .05, height, WALL)
    if not opening.room_b.startswith("corridor") and rng.random() < probability:
        hinge = mid + rng.choice((-1, 1)) * (half + .02)
        depth = wall.normal + opening.normal_xy[axis] * (t / 2 + half)
        leaf = rect(axis, hinge, depth, .036, opening.width)
        block(scene, "door_leaf", leaf, .015, top, WOOD, opening_id=opening.opening_id)


def _render_walls(scene, walls, h, t, rng, probability):
    # Each partition owns its junctions. Emit only the solid spans between cuts.
    for wall in walls:
        cursor = wall.start
        tangent = 1 - wall.axis
        for cut in sorted(wall.cuts, key=lambda c: c.center[tangent]):
            mid = cut.center[tangent]
            half = COUNTER_WIDTH / 2 if cut.kind == "bar_slot" else cut.width / 2 + .04
            if mid - half < cursor or mid + half > wall.end:
                raise ValueError(f"Opening {cut.opening_id} crosses a wall junction")
            if mid - half > cursor:
                block(scene, "wall", wall.span(cursor, mid-half, t), 0, h, WALL)
            if cut.kind == "doorway":
                _door(scene, wall, cut, h, t, rng, probability)
            cursor = mid + half
        if wall.end > cursor:
            block(scene, "wall", wall.span(cursor, wall.end, t), 0, h, WALL)


def build_floorplan(scene: WorldScene, layout: dict, rng: Random,
                    room_types: Sequence[str] = ()) -> None:
    """Split each wing into three bays served by two perpendicular corridors."""
    width, length = layout.get("footprint_xy", (32., 28.))
    t = layout.get("wall_thickness", .16)
    h = rng.uniform(*layout.get("ceiling_height_range", (2.8, 3.2)))
    widths = layout.get("corridor_widths", {})
    door = layout.get("doorway", {})
    bar = layout.get("bar_pass_through", {})
    count = bar.get("min_count", 2) if bar.get("enabled", True) else 0
    if not 0 <= count <= 6:
        raise ValueError("Each of the six bays can host one bar counter")
    scene.metadata.update(ceiling_height=h, wall_thickness=t)
    footprint = (0., 0., width, length)
    block(scene, "floor", footprint, -.12, 0, (.69, .65, .58))
    block(scene, "ceiling", footprint, h, h + .12, (.94, .93, .90))
    for x in (0, width - t):
        block(scene, "wall", (x, 0, x + t, length), 0, h, WALL)
    for y in (0, length - t):
        block(scene, "wall", (t, y, width - t, y + t), 0, h, WALL)

    walls: List[Wall] = []

    def partition(axis, position, start, end):
        wall = Wall(axis, position, start, end)
        walls.append(wall)
        return wall

    def room(kind, x0, y0, x1, y1):
        if min(x1 - x0, y1 - y0) <= 0:
            raise ValueError("Footprint too small for the requested partitions")
        area = RoomMeta(f"{kind}_{len(scene.rooms)}", kind, x0, y0, x1, y1, 0, h)
        scene.rooms.append(area)
        return area

    def connect(wall, source, target, along, limit, slot=False):
        axis = wall.axis
        sign = 1 if target.center_xy[axis] > source.center_xy[axis] else -1
        if slot:
            w = rng.uniform(1.75, 2.05)
            low = rng.uniform(*bar.get("lower_wall_height", (.95, 1.08)))
            high = low + rng.uniform(*bar.get("slot_height", (.90, 1.15)))
        else:
            w_min, w_max = door.get("width_range", (1., 1.35))
            if limit < w_min - 1e-8:
                raise ValueError("Door cannot fit the clear corridor width")
            w = rng.uniform(w_min, min(w_max, max(w_min, limit)))
            low, high = 0., rng.uniform(*door.get("height_range", (2.1, 2.25)))
        xy = (wall.normal, along) if axis == 0 else (along, wall.normal)
        normal = (sign, 0) if axis == 0 else (0, sign)
        kind = "bar_slot" if slot else "doorway"
        opening = OpeningMeta(f"{kind}_{len(scene.openings)}", kind, source.room_id,
                              target.room_id, (*xy, (low + high) / 2), normal, w, low, high)
        scene.openings.append(opening)
        wall.cuts.append(opening)
        scene.keepout_boxes_xy.append(rect(axis, along, wall.normal, w + .12, 3.0 + t))

    wide = rng.uniform(*widths.get("wide", (2.4, 3.2)))
    center = length * rng.uniform(.46, .54)
    main = room("corridor_wide", t, center - wide / 2, width - t, center + wide / 2)
    scene.keepout_boxes_xy.append(rect(1, width / 2, center, width - 2*t, 1.2))
    # Keep at least one short branch, with a distinct room behind its end wall.
    bar_bays = rng.sample(range(6), max(1, count))
    candidates = [i for i in range(6) if i not in bar_bays]
    short_bays = rng.sample(candidates, min(len(candidates), rng.randint(1, 2)))
    if not candidates:
        short_bays = [rng.randrange(6)]
    ordinary = []
    for side, sign in enumerate((-1, 1)):
        edge = center + sign * (wide / 2 + t)
        outer = t if sign < 0 else length - t
        depth = abs(outer - edge)
        y0, y1 = sorted((edge, outer))
        spine = partition(1, edge - sign * t / 2, t, width - t)
        lanes = [("standard", rng.uniform(*widths.get("standard", (1.5, 2.)))),
                 ("narrow", rng.uniform(*widths.get("narrow", (1., 1.35))))]
        rng.shuffle(lanes)
        usable = width - 6*t - sum(w for _, w in lanes)
        weights = [rng.uniform(.88, 1.12) for _ in range(3)]
        if count == 6 and short_bays[0] // 3 == side:
            # Leave enough frontage for both the branch entrance and the counter.
            weights[short_bays[0] % 3] = 1.32
        bays, passages = [], []
        left = t
        for i, (name, span) in enumerate(lanes):
            right = left + usable * weights[i] / sum(weights)
            bays.append((left, right))
            west = partition(0, right + t/2, y0, y1)
            lane = room("corridor_" + name, right + t, y0, right + t + span, y1)
            left = lane.x_max + t
            east = partition(0, left - t/2, y0, y1)
            passages.append((lane, west, east))
            connect(spine, main, lane, lane.center_xy[0], span)
            scene.keepout_boxes_xy.append(rect(0, (y0+y1)/2, lane.center_xy[0], depth, .94))
        bays.append((left, width - t))

        for i, (x0, x1) in enumerate(bays):
            index = side * 3 + i
            is_bar = index in bar_bays
            short = index in short_bays
            if x1 - x0 < 6.5 or depth < 8:
                raise ValueError("Bays require at least 6.5 m width and 8 m depth")
            n = 2 if short or is_bar or depth < 11 else rng.choice((2, 2, 3))
            if short:
                first = rng.uniform(*widths.get("short_len", (2.5, 4.5)))
            else:
                first = depth * (rng.uniform(.46, .55) if n == 2 else rng.uniform(.29, .36))
            spans = [first] + [(depth - first - (n-1)*t) / (n-1)] * (n-1)
            start = edge
            branch = None
            for j, span in enumerate(spans):
                end = start + sign * span
                lo, hi = sorted((start, end))
                if j < n - 1:
                    cross = partition(1, end + sign * t/2, x0, x1)
                a, b = x0, x1
                if short and j == 0:
                    sw = rng.uniform(1.65, 1.95)
                    west_side = i == 0 or (i == 1 and rng.random() < .5)
                    sx = x0 if west_side else x1 - sw
                    branch = room("corridor_short", sx, lo, sx+sw, hi)
                    if west_side:
                        a = branch.x_max + t
                        partition(0, a - t/2, lo, hi)
                    else:
                        b = branch.x_min - t
                        partition(0, b + t/2, lo, hi)
                    connect(spine, main, branch, branch.center_xy[0], sw)
                    scene.keepout_boxes_xy.append(rect(0, (lo+hi)/2, branch.center_xy[0], span, 1.))
                kind = "bar_lounge" if is_bar and j == 0 else "room"
                area = room(kind, a, lo, b, hi)
                if kind == "room":
                    ordinary.append(area)
                if j == 0 and (is_bar or short or rng.random() < .5):
                    connect(spine, main, area, a + 1.22, b-a)
                    if is_bar and count:
                        connect(spine, main, area, b - 2.55, b-a, slot=True)
                elif j == 1 and branch:
                    connect(cross, branch, area, branch.center_xy[0], branch.size_xy[0])
                else:
                    from_left = i == 2 or (i == 1 and rng.random() < .5)
                    lane, west, east = passages[i - 1 if from_left else i]
                    along = lo + span * rng.uniform(.34, .66)
                    connect(east if from_left else west, lane, area, along, span)
                start = end + sign * t

    # Use the deeper rooms first for workstations and conference tables.
    kinds = ["storage" if k == "storage_corridor" else k for k in room_types if k != "bar_lounge"]
    if not kinds:
        kinds = ["office_open", "meeting", "lounge", "storage"]
    rng.shuffle(ordinary)
    ordinary.sort(key=lambda r: r.size_xy[1] < 4.6)
    for i, area in enumerate(ordinary):
        area.kind = kinds[i % len(kinds)]
    _render_walls(scene, walls, h, t, rng, door.get("open_leaf_prob", .75))

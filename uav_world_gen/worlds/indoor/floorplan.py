"""Rectangular partitions in metres. Room bounds exclude the wall thickness."""
from dataclasses import dataclass, field
from random import Random
from typing import List, Tuple
from itertools import combinations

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
            if cut.kind == "passage":
                cursor = wall.end
                continue
            if mid - half < cursor or mid + half > wall.end:
                raise ValueError(f"Opening {cut.opening_id} crosses a wall junction")
            if mid - half > cursor:
                block(scene, "wall", wall.span(cursor, mid-half, t), 0, h, WALL)
            if cut.kind == "doorway":
                _door(scene, wall, cut, h, t, rng, probability)
            elif cut.kind != "bar_slot":
                _window(scene, wall, cut, h, t)
            cursor = mid + half
        if wall.end > cursor:
            block(scene, "wall", wall.span(cursor, wall.end, t), 0, h, WALL)


def _window(scene, wall, opening, h, t):
    mid = opening.center[1 - wall.axis]
    a, b = mid - opening.width / 2, mid + opening.width / 2
    low, high = opening.z_min, opening.z_max
    full = wall.span(a-.04, b+.04, t)
    block(scene, "wall", full, 0, low-.04, WALL)
    block(scene, "wall", full, high+.04, h, WALL)
    for z in (low-.04, high):
        block(scene, "window_frame", full, z, z+.04, TRIM)
    for offset in (a-.04, b):
        block(scene, "window_frame", wall.span(offset, offset+.04, t), low, high, TRIM)


def _tiles(scene, layout, rng, room_types):
    """Tile to wall centrelines. Each wing steps around two elbows at different depths."""
    width, length = layout.get("footprint_xy", (32., 28.))
    t = scene.metadata["wall_thickness"]
    large = width >= 45
    if width < 30 or length < 27:
        raise ValueError("The irregular plan needs a footprint of at least 30 x 27 m")
    widths = layout.get("corridor_widths", {})
    ranges = {"wide": (2.4, 3.2), "standard": (1.5, 2.), "narrow": (1., 1.35)}
    kinds = [("storage" if k == "storage_corridor" else k) for k in room_types if k != "bar_lounge"]
    kinds = kinds or ["office_open", "lounge", "meeting", "storage"]
    rng.shuffle(kinds)
    groups = scene.metadata["compound_rooms"] = []
    xs = [t/2, width*rng.uniform(.278, .322), width*rng.uniform(.678, .722), width-t/2]
    boundaries = []
    flip = rng.randrange(2)
    short_column = rng.choice((0, 2))
    ordinary = []

    def lane(name):
        return rng.uniform(*widths.get(name, ranges[name])) + t

    def tile(a, b, start, end, kind=""):
        c, d = sorted((start, end))
        room = RoomMeta(f"zone_{len(scene.rooms)}", kind, a+t/2, c+t/2, b-t/2, d-t/2,
                        0., scene.metadata["ceiling_height"])
        if min(room.size_xy) < .95:
            raise ValueError(f"Insufficient space for {room.room_id}")
        scene.rooms.append(room)
        if not kind:
            ordinary.append(room)
        return room

    for side in range(2):
        def y(depth):
            return depth if side == 0 else length - depth

        deep = [side == flip, side != flip, side == flip]
        depths = [length * rng.uniform(.282, .316) if deep[i] else
                  length * rng.uniform(.161, .188) for i in range(3)]
        edges = xs.copy()
        for i in (1, 2):
            sign = 1 if deep[i] else -1
            run = lane("standard")
            edges[i] += sign * run
            a, b = sorted((xs[i], edges[i]))
            tile(a, b, y(depths[i-1]), y(depths[i]), "corridor_elbow")
        inner = []
        for i in range(3):
            d = depths[i]
            name = "standard" if i == side*2 else "wide"
            inner.append(y(d + lane(name)))
            tile(xs[i], xs[i+1], y(d), inner[i], "corridor_" + name)
            a, b = edges[i:i+2]
            span = b-a
            if deep[i] and i == short_column:
                # A blind spur ends at a separate room behind a transverse wall.
                split = d - min(rng.uniform(*widths.get("short_len", (2.5, 4.5))) + t, d-3.3)
                sx = a + lane("standard")
                tile(a, sx, y(split), y(d), "corridor_short")
                tile(sx, b, y(split), y(d), "storage")
                tile(a, b, y(t/2), y(split))
            elif deep[i]:
                shape = "T" if i == 1 else "L"
                split = d * rng.uniform(.47, .55)
                left = a + span * rng.uniform(.26, .31) if shape == "T" else a
                right = b - span * rng.uniform(.26, .34)
                if shape == "L" and rng.random() < .5:
                    left, right = a + b-right, b
                # The head and stem share an entirely open edge, flanked by enclosed alcoves.
                head = tile(a, b, y(t/2), y(split), "office_open")
                stem = tile(left, right, y(split), y(d), "office_open")
                groups.append(dict(shape=shape, members=[head.room_id, stem.room_id]))
                for u, v in ((a, left), (right, b)):
                    if v > u:
                        tile(u, v, y(split), y(d), "storage" if v-u < 5 else "")
            else:
                n = max(1, int(span / 7.2))
                for j in range(n):
                    tile(a+span*j/n, a+span*(j+1)/n, y(t/2), y(d))
        boundaries.append(inner)

    # Vary the cross-links independently. Two or more produce complete walking loops.
    links = [0, 2]
    if large or rng.random() < .55:
        links.append(1)
    rng.shuffle(links)
    for i in range(3):
        a, b = xs[i:i+2]
        low, high = boundaries[0][i], boundaries[1][i]
        blocks = [(a, b)]
        if i in links:
            kind = "narrow" if i == links[0] else "standard"
            w = lane(kind)
            mid = a + (b-a-w)*rng.uniform(.43, .57)
            tile(mid, mid+w, low, high, "corridor_" + kind)
            blocks = [(a, mid), (mid+w, b)]
        for start, end in blocks:
            rows = 2 if high-low > 10.8 else 1
            if large and high-low > 16 and (i == 1 or rng.random() < .65):
                rows = 3
            breaks = [low] + [low+(high-low)*(j+rng.uniform(-.16, .16))/rows
                              for j in range(1, rows)] + [high]
            for j in range(rows):
                tile(start, end, breaks[j], breaks[j+1])
    rng.shuffle(ordinary)
    for i, r in enumerate(ordinary):
        r.kind = kinds[i % len(kinds)]
        if r.size_xy[0] < 5.1:
            r.kind = rng.choice(["meeting", "office_open", "storage"]) if r.size_xy[0] > 3.5 else "storage"


def _partitions(scene, t, h):
    """Each shared edge owns its wall, each unique T-junction owns one square post."""
    edges = []
    corners = set()
    for a, b in combinations(scene.rooms, 2):
        for axis in (0, 1):
            pos = (a.center_xy[axis] + a.size_xy[axis]/2 + t/2)
            if a.center_xy[axis] > b.center_xy[axis]:
                pos = a.center_xy[axis] - a.size_xy[axis]/2 - t/2
            gap = abs(a.center_xy[axis]-b.center_xy[axis]) - (a.size_xy[axis]+b.size_xy[axis])/2
            if abs(gap-t) > 1e-6:
                continue
            start = max((a.y_min, b.y_min) if axis == 0 else (a.x_min, b.x_min))
            end = min((a.y_max, b.y_max) if axis == 0 else (a.x_max, b.x_max))
            if end > start:
                edges.append((Wall(axis, pos, start, end), a, b))
                for v in (start-t/2, end+t/2):
                    xy = (pos, v) if axis == 0 else (v, pos)
                    corners.add(tuple(round(x, 8) for x in xy))
    width, length = scene.metadata["footprint_xy"]
    previous = {}
    for x, y in sorted(corners):
        if t < x < width-t and t < y < length-t:
            # Staggered T-junctions can lie less than one wall thickness apart.
            bottom = max(y-t/2, previous.get(x, 0))
            block(scene, "wall", (x-t/2, bottom, x+t/2, y+t/2), 0, h, WALL)
            previous[x] = y+t/2
    return edges


def _openings(scene, layout, rng, edges):
    t = scene.metadata["wall_thickness"]
    h = scene.metadata["ceiling_height"]
    bar = layout.get("bar_pass_through", {})
    door = layout.get("doorway", {})
    groups = [set(g["members"]) for g in scene.metadata["compound_rooms"]]

    def cut(wall, a, b, kind, mid, w, low, high):
        axis = wall.axis
        sign = 1 if b.center_xy[axis] > a.center_xy[axis] else -1
        xy = (wall.normal, mid) if axis == 0 else (mid, wall.normal)
        normal = (sign, 0) if axis == 0 else (0, sign)
        opening = OpeningMeta(f"{kind}_{len(scene.openings)}", kind, a.room_id, b.room_id,
                              (*xy, (low+high)/2), normal, w, low, high)
        scene.openings.append(opening)
        wall.cuts.append(opening)
        clear = min(w, 1.05) if kind == "passage" else w + .08
        depth = 3. if kind == "doorway" else 1.7
        scene.keepout_boxes_xy.append(rect(axis, mid, wall.normal, clear, depth+t))

    def hall(r):
        return r.kind.startswith("corridor")

    rng.shuffle(edges)
    doors = {}
    bars = []
    for wall, a, b in edges:
        span = wall.end-wall.start
        if (hall(a) and hall(b) and span >= .95) or {a.room_id, b.room_id} in groups:
            cut(wall, a, b, "passage", (wall.start+wall.end)/2, span, 0, h)
        elif hall(a) != hall(b):
            src, dst = (a, b) if hall(a) else (b, a)
            if src.kind == "corridor_short" and wall.axis != 1:
                continue
            if span >= 1.1:
                priority = (src.kind == "corridor_short", wall.axis == 1, span)
                if dst.room_id not in doors or priority > doors[dst.room_id][0]:
                    doors[dst.room_id] = (priority, wall, src, dst)
                if wall.axis == 1 and span > 6.05 and not any(dst.room_id in g for g in groups):
                    bars.append((wall, src, dst))
    count = bar.get("min_count", 2) if bar.get("enabled", True) else 0
    bars.sort(key=lambda item: item[0].end - item[0].start < 6.5)
    for wall, src, dst in bars:
        if not count:
            break
        if dst.kind == "bar_lounge":
            continue
        dst.kind = "bar_lounge"
        doors[dst.room_id] = ((), wall, src, dst)
        low = rng.uniform(*bar.get("lower_wall_height", (.95, 1.08)))
        cut(wall, src, dst, "bar_slot", wall.end - rng.uniform(2.2, 2.45), rng.uniform(1.75, 2.05),
            low, low + rng.uniform(*bar.get("slot_height", (.9, 1.15))))
        count -= 1
    if count:
        raise ValueError("Not enough long corridor frontages for bar_pass_through.min_count")
    for _, wall, src, dst in doors.values():
        span = wall.end - wall.start
        w = min(span-.1, rng.uniform(*door.get("width_range", (1., 1.35))))
        end = wall.end if not wall.cuts else wall.cuts[0].center[0] - COUNTER_WIDTH/2 - .10
        w = min(w, end-wall.start-.1)
        inset = w/2 + .05
        mid = rng.uniform(wall.start + inset, end - inset)
        cut(wall, src, dst, "doorway", mid, w, 0, rng.uniform(*door.get("height_range", (2.1, 2.25))))

    windows = layout.get("wall_openings", {})
    if not windows.get("enabled", True):
        return
    for kind, n, widths, levels, heights in (
        ("window_slot", 5, (1.05, 1.85), (.92, 1.15), (.95, 1.20)),
        ("high_transom", 4, (1., 1.75), (1.85, 2.08), (.72, .92)),
    ):
        cfg = windows.get(kind, {})
        remaining = cfg.get("min_count", n)
        rng.shuffle(edges)
        for wall, a, b in edges:
            if not remaining:
                break
            if any(o.kind != "doorway" for o in wall.cuts):
                continue
            w = rng.uniform(*cfg.get("width_range", widths))
            margin = w/2 + .18
            intervals = [(wall.start+margin, wall.end-margin)]
            if wall.cuts:
                o = wall.cuts[0]
                mid = o.center[1-wall.axis]
                intervals = [(wall.start+margin, mid-o.width/2-margin),
                             (mid+o.width/2+margin, wall.end-margin)]
            lo, hi = max(intervals, key=lambda pair: pair[1]-pair[0])
            if lo >= hi:
                continue
            low_min, low_max = cfg.get("z_min_range", levels)
            high_min, high_max = cfg.get("height_range", heights)
            low = rng.uniform(low_min, min(low_max, h-high_min-.06))
            high = low + rng.uniform(high_min, min(high_max, h-low-.06))
            cut(wall, a, b, kind, rng.uniform(lo, hi), w, low, high)
            remaining -= 1
        if remaining:
            raise ValueError(f"Not enough wall space for {kind}")


def build_floorplan(scene: WorldScene, layout: dict, rng: Random, room_types=()) -> None:
    width, length = layout.get("footprint_xy", (32., 28.))
    t = layout.get("wall_thickness", .16)
    h = rng.uniform(*layout.get("ceiling_height_range", (2.8, 3.2)))
    scene.metadata.update(ceiling_height=h, wall_thickness=t, footprint_xy=(width, length))
    footprint = (0., 0., width, length)
    block(scene, "floor", footprint, -.12, 0, (.69, .65, .58))
    block(scene, "ceiling", footprint, h, h + .12, (.94, .93, .90))
    for x in (0, width - t):
        block(scene, "wall", (x, 0, x + t, length), 0, h, WALL)
    for y in (0, length - t):
        block(scene, "wall", (t, y, width - t, y + t), 0, h, WALL)
    _tiles(scene, layout, rng, room_types)
    for room in scene.rooms:
        if room.kind.startswith("corridor"):
            axis = int(room.size_xy[0] > room.size_xy[1])
            x, y = room.center_xy
            scene.keepout_boxes_xy.append(rect(axis, (y, x)[axis], (x, y)[axis],
                                               max(room.size_xy), .95))
    edges = _partitions(scene, t, h)
    _openings(scene, layout, rng, edges)
    probability = layout.get("doorway", {}).get("open_leaf_prob", .75)
    _render_walls(scene, [e[0] for e in edges], h, t, rng, probability)

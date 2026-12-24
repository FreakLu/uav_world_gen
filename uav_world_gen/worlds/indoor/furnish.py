"""Room-specific placement with shared collision and support checks."""
from math import pi
from random import Random
from typing import Optional

import numpy as np

from uav_world_gen.assets import AssetCatalog
from uav_world_gen.core import PlacedMesh, RoomMeta, WorldScene
from uav_world_gen.core.geometry import aabb_overlaps_2d, box_mesh, prism_mesh

from .clutter import obstacle

CHAIRS = ("proc_office_swivel_chair", "dining_chair_02", "SchoolChair_01", "proc_four_leg_chair")
DESKS = ("metal_office_desk", "proc_workstation_desk", "wooden_table_02")
SHELVES = ("steel_frame_shelves_01", "wooden_display_shelves_01", "wooden_bookshelf_worn",
           "proc_fallback_bookshelf")
DRINKS = ("proc_coffee_mug", "multi_cleaner_bottle", "ceramic_vase_03", "potted_plant_04",
          "proc_bar_bottle_set")


def bounds(mesh: PlacedMesh):
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    return (*lo.tolist(), *hi.tolist())


def overlaps(a, b):
    """Faces may touch, notably at the floor and supporting tabletops."""
    return (a[0] < b[3] - 1e-7 and a[3] > b[0] + 1e-7 and
            a[1] < b[4] - 1e-7 and a[4] > b[1] + 1e-7 and
            a[2] < b[5] - 1e-7 and a[5] > b[2] + 1e-7)


def round_fallback(name, role, x, y):
    """The offline catalog has no round tables or high stools."""
    radius = .41 if role == "round_table" else .18
    parts = [prism_mesh(16, r, h, (x, y), z) for r, h, z in
             ((radius * .8, .04, 0), (.045, .66, .04), (radius, .05, .70))]
    vertices = np.vstack([v for v, _ in parts])
    triangles = np.vstack([f + i * len(v) for i, (v, f) in enumerate(parts)])
    return PlacedMesh(name, "furniture", vertices, triangles, (.46, .37, .28),
                      metadata={"source": "procedural", "asset_id": "proc_" + role})


class UnreachableRoom(ValueError):
    """A populated layout has no clearance-preserving route to a room."""


class Furnisher:
    def __init__(self, scene: WorldScene, catalog: AssetCatalog, cfg: dict, rng: Random):
        self.scene = scene
        self.catalog = catalog
        self.ids = {e.asset_id for k in catalog.categories for e in catalog.entries(k)}
        self.cfg = cfg
        self.rng = rng
        self.boxes = [bounds(m) for m in scene.meshes]
        self.real = self.unknown = 0
        self.density = cfg.get("density_scale", 1.)
        self.people = cfg.get("people", {})
        real = cfg.get("real_asset_ratio", .8)
        unknown = cfg.get("unknown_clutter_ratio", .2)
        if real <= 0 or unknown < 0:
            raise ValueError("Semantic furniture needs a positive real_asset_ratio and nonnegative clutter")
        self.odds = unknown / real

    def choose(self, options):
        return self.rng.choice([key for key in options if key in self.ids])

    def accept(self, room: RoomMeta, mesh: PlacedMesh, role: str,
               support: Optional[PlacedMesh] = None) -> bool:
        """Check the transformed geometry, including the mesh's actual bottom and XY extents."""
        x0, y0, z0, x1, y1, z1 = box = bounds(mesh)
        if not (room.x_min <= x0 and x1 <= room.x_max and room.y_min <= y0 and y1 <= room.y_max):
            return False
        if z0 < -1e-7 or z1 > room.z_ceil:
            return False
        if aabb_overlaps_2d((x0, y0, x1, y1), self.scene.keepout_boxes_xy, .01):
            return False
        if support:
            a, b, _, c, d, top = bounds(support)
            if not (a <= x0 and x1 <= c and b <= y0 and y1 <= d and abs(z0 - top) < 1e-6):
                return False
            mesh.metadata["support"] = support.name
        seat = mesh.metadata.get("seat")
        if any(overlaps(box, other) and self.scene.meshes[i].name != seat
               for i, other in enumerate(self.boxes)):
            return False
        mesh.metadata.update(room_id=room.room_id, role=role)
        self.boxes.append(box)
        self.scene.meshes.append(mesh)
        if mesh.category == "clutter":
            self.unknown += 1
        else:
            self.real += 1
        return True

    def place(self, room: RoomMeta, key: str, role: str, x: float, y: float, yaw: float = 0.,
              support: Optional[PlacedMesh] = None, scale: float = 1.) -> Optional[PlacedMesh]:
        z = bounds(support)[5] if support else 0.
        name = f"{role}_{len(self.scene.meshes)}"
        if key == "unknown":
            mesh = obstacle(name, self.rng, x, y, z, room.room_id, support.name if support else "")
        elif key == "round_fallback":
            mesh = round_fallback(name, role, x, y)
        elif key == "crate":
            mesh = PlacedMesh(name, "furniture", *box_mesh(x-.23, y-.19, z, x+.23, y+.19, z+.36),
                              (.67, .51, .34), metadata={"source": "procedural", "asset_id": "proc_crate"})
        else:
            category = "tabletop" if support else "furniture"
            mesh = self.catalog.instantiate(key, name, category, (x, y, z), yaw, scale)
            if mesh.metadata["asset_category"] == "people":
                mesh.category = "people"
            # Some offline chair/monitor origins are offset from the AABB center.
            x0, y0, bottom, x1, y1, _ = bounds(mesh)
            mesh.vertices += (x - (x0+x1)/2, y - (y0+y1)/2, z - bottom)
        return mesh if self.accept(room, mesh, role, support) else None

    def parallel(self, key, along_x=True):
        """Point the long dimension along the wall or row, regardless of source orientation."""
        dx, dy, _ = self.catalog.get_entry(key).size_xyz
        return 0. if (dx >= dy) == along_x else pi/2

    def tabletop(self, room, table, count, role):
        x0, y0, _, x1, y1, _ = bounds(table)
        cx, cy = (x0+x1)/2, (y0+y1)/2
        if role == "counter":
            # The solid returns leave two separate shelves on the room side of the wall.
            sign = 1 if room.center_xy[1] > cy else -1
            for i in range(count):
                x = cx + (-1 if i % 2 else 1) * (1.23 + .18 * (i // 2))
                y = cy + sign * self.rng.uniform(.06, .15)
                if not self.place(room, self.choose(DRINKS), "drink", x, y, support=table):
                    self.place(room, "proc_coffee_mug", "drink", x, y, pi/2, table)
            return

        if count and role == "desk":
            screen = self.choose(("proc_office_monitor", "classic_laptop"))
            if self.place(room, screen, "computer", cx, cy + .09, -pi/2, table):
                count -= 1
        options = DRINKS + (("desk_lamp_arm_01", "stationery_supplies") if role == "desk"
                            else ("classic_laptop",))
        for _ in range(count):
            unknown = self.unknown < self.real * self.odds and self.rng.random() < .32
            for attempt in range(32):
                key = "unknown" if unknown else self.choose(options)
                if attempt >= 12:
                    key = "proc_coffee_mug"
                x = self.rng.uniform(x0 + .08, x1 - .08)
                y = self.rng.uniform(y0 + .08, y1 - .08)
                if self.place(room, key, "desk_item", x, y, self.rng.choice((0., pi/2)), table):
                    break

    def along_wall(self, room, key, role):
        for wall in self.rng.sample(range(4), 4):
            along_x = wall < 2
            yaw = self.parallel(key, along_x)
            length, depth = sorted(self.catalog.get_entry(key).size_xyz[:2], reverse=True)
            a, b = (room.x_min, room.x_max) if along_x else (room.y_min, room.y_max)
            c, d = (room.y_min, room.y_max) if along_x else (room.x_min, room.x_max)
            near = wall % 2 == 0
            normal = c + depth/2 + .04 if near else d - depth/2 - .04
            for _ in range(5):
                tangent = self.rng.uniform(a + length/2 + .04, b - length/2 - .04)
                x, y = (tangent, normal) if along_x else (normal, tangent)
                if self.place(room, key, role, x, y, yaw if near else yaw + pi):
                    return

    def office(self, room):
        desks = [k for k in DESKS if k in self.ids and
                 (self.catalog.get_under_clearance(k) or 0) >= self.cfg.get("desk_clearance_min", .65)]
        if not desks:
            raise ValueError("No catalog desk satisfies desk_clearance_min")
        self.along_wall(room, self.choose(SHELVES), "shelf")
        width, depth = room.size_xy
        cols = max(1, int(width / max(1.68, 2.12 / self.density**.5)))
        rows = max(1, int(depth / max(1.78, 2.05 / self.density**.5)))
        start = len(self.scene.meshes)
        for j in range(rows):
            for i in range(cols):
                x = room.x_min + width * (i + .5) / cols
                y = room.y_min + depth * (j + .5) / rows + .32
                desk = self.rng.choice(desks)
                if not self.workstation(room, desk, x, y):
                    # A shelf can consume the outer edge of a cell in a small office.
                    compact = min(desks, key=lambda k: max(self.catalog.get_entry(k).size_xyz[:2]))
                    shift = .27 if x < room.center_xy[0] else -.27
                    self.workstation(room, compact, x + shift, y)
        if len(self.scene.meshes) == start:
            for _ in range(60):
                x = self.rng.uniform(room.x_min+.76, room.x_max-.76)
                y = self.rng.uniform(room.y_min+1.22, room.y_max-.40)
                if self.workstation(room, "proc_workstation_desk", x, y):
                    break
        self.along_wall(room, "proc_office_trash_bin", "bin")
        self.along_wall(room, "proc_tall_floor_plant", "plant")

    def workstation(self, room, key, x, y):
        desk = self.place(room, key, "desk", x, y, self.parallel(key))
        if not desk:
            return False
        chair = self.place(room, self.choose(CHAIRS), "desk_chair", x, y - .91, pi/2)
        if not chair:
            # Treat a workstation as an indivisible desk/chair pair.
            self.scene.meshes.pop()
            self.boxes.pop()
            self.real -= 1
            return False
        chair.metadata["desk"] = desk.name
        low, high = self.cfg.get("tabletop_items_per_desk", (2, 5))
        count = min(high, round(self.rng.randint(low, high) * self.density**.5))
        self.tabletop(room, desk, count, "desk")
        return True

    def centers(self, room):
        x, y = room.center_xy
        width, length = room.size_xy
        nx = 2 if width >= 8.6 and self.density > 1.2 else 1
        ny = 2 if length >= 7.2 and self.density > 1.2 else 1
        for i in range(nx):
            for j in range(ny):
                yield x + width*((i+.5)/nx-.5), y + length*((j+.5)/ny-.5)

    def meeting(self, room):
        for x, y in self.centers(room):
            self.conference_table(room, x, y)
        self.along_wall(room, self.choose(SHELVES), "shelf")
        self.along_wall(room, "proc_tall_floor_plant", "plant")

    def conference_table(self, room, x, y):
        key = "dining_table" if "dining_table" in self.ids else "proc_workstation_desk"
        table = self.place(room, key, "meeting_table", x, y, self.parallel(key), scale=1.1)
        if not table:
            for dx, dy in ((0, 1.), (0, -1.), (.9, 0), (-.9, 0)):
                table = self.place(room, key, "meeting_table", x+dx, y+dy, self.parallel(key))
                if table:
                    x, y = x+dx, y+dy
                    break
        if table:
            x0, y0, _, x1, y1, _ = bounds(table)
            for side in (-1, 1):
                for dx in (-.52, .52):
                    self.place(room, self.choose(CHAIRS), "chair", x + dx,
                               y + side * ((y1-y0)/2 + .47), -side*pi/2)
                self.place(room, self.choose(CHAIRS), "chair", x + side * ((x1-x0)/2 + .47),
                           y, pi if side > 0 else 0.)
            self.tabletop(room, table, round(5*self.density), "meeting")

    def lounge(self, room):
        for x, y in self.centers(room):
            self.seating_area(room, x, y)

    def seating_area(self, room, x, y):
        sofa = self.choose(("Sofa_01", "sofa_02", "sofa_03", "proc_fallback_sofa"))
        # Mirror the seating group if a doorway approach occupies the west side.
        for side in (-1, 1):
            yaw = self.parallel(sofa, False) + (pi if side > 0 else 0.)
            if self.place(room, sofa, "sofa", x + side * 1.45, y, yaw):
                break
        coffee = "modern_coffee_table_01"
        if coffee in self.ids:
            table = self.place(room, coffee, "coffee_table", x, y, self.parallel(coffee, False))
        else:
            table = self.place(room, "proc_workstation_desk", "coffee_table", x, y, scale=.7)
        if table:
            self.tabletop(room, table, 2, "coffee")
        chair = "modern_arm_chair_01" if "modern_arm_chair_01" in self.ids else "proc_four_leg_chair"
        for offset in (-.55, .55):
            for distance in (1.25, .95):
                if self.place(room, chair, "armchair", x - side * distance, y + offset,
                              pi if side < 0 else 0.):
                    break
        self.along_wall(room, "proc_tall_floor_plant", "plant")
        self.along_wall(room, self.choose(SHELVES), "shelf")

    def bar(self, room):
        x, y = room.center_xy
        stools = [k for k in ("metal_stool_01", "bar_chair_round_01") if k in self.ids]
        for counter in list(self.scene.meshes):
            if counter.metadata.get("role") != "countertop" or counter.metadata["room_id"] != room.room_id:
                continue
            count = self.rng.randint(*self.cfg.get("bar_items_per_counter", (3, 6)))
            self.tabletop(room, counter, count, "counter")
            x0, y0, _, x1, y1, _ = bounds(counter)
            sign = 1 if y > y1 else -1
            front = y1 if sign > 0 else y0
            for side in (-1, 1):
                for delta in (1.4, 1.85):
                    self.place(room, self.rng.choice(stools or ["round_fallback"]), "bar_stool",
                               (x0+x1)/2 + side * delta, front + sign * .34, -sign*pi/2)
            y += sign * .5
        key = "round_wooden_table_02" if "round_wooden_table_02" in self.ids else "round_fallback"
        for dx in (-1.55, 1.55):
            if self.place(room, key, "round_table", x + dx, y):
                for side in (-1, 1):
                    self.place(room, self.rng.choice(stools or ["round_fallback"]), "stool",
                               x + dx + side * .78, y, pi if side > 0 else 0.)
        self.along_wall(room, "proc_tall_floor_plant", "plant")

    def storage(self, room):
        self.along_wall(room, self.choose(SHELVES), "shelf")
        crates = [k for k in ("cardboard_box_01", "plastic_crate_02") if k in self.ids]
        x, y = room.center_xy
        for dx in (-1.85, -.98, .98, 1.85, 0.):
            for dy in np.linspace(-.84, .84, 3) if self.density > 1.3 else (-.42, .42, 0.):
                self.place(room, self.rng.choice(crates or ["crate"]), "crate", x + dx, y + dy)

        if min(room.size_xy) < 3.5:
            for _ in range(25):
                cx = self.rng.uniform(room.x_min+.3, room.x_max-.3)
                cy = self.rng.uniform(room.y_min+.3, room.y_max-.3)
                if self.place(room, self.rng.choice(crates or ["crate"]), "crate", cx, cy):
                    break
        for _ in range(round(5*self.density)):
            self.along_wall(room, self.choose(SHELVES), "shelf")

    def populate(self):
        rooms = {r.room_id: r for r in self.scene.rooms}
        for chair in list(self.scene.meshes):
            if chair.metadata.get("role") not in ("chair", "desk_chair"):
                continue
            if self.rng.random() >= self.people.get("seated_prob", .4):
                continue
            yaw = chair.metadata["yaw_rad"]
            center = (chair.vertices.min(0) + chair.vertices.max(0)) / 2
            # The normalized model's hip anchor is 14 cm behind its XY midpoint.
            origin = (center[0]+.14*np.cos(yaw), center[1]+.14*np.sin(yaw), 0.)
            person = self.catalog.instantiate("proc_human_seated", f"seated_{len(self.boxes)}",
                                              "people", origin, yaw, extra_metadata={"seat": chair.name})
            self.accept(rooms[chair.metadata["room_id"]], person, "seated")

        standing = ("proc_human_standing_a", "proc_human_standing_b")
        wide = []
        for room in rooms.values():
            if room.kind.startswith("corridor"):
                if room.kind == "corridor_wide":
                    wide.append(room)
                continue
            count = self.rng.randint(*self.people.get("standing_per_room", (1, 2)))
            for _ in range(count):
                for _ in range(50):
                    x = self.rng.uniform(room.x_min+.38, room.x_max-.38)
                    y = self.rng.uniform(room.y_min+.38, room.y_max-.38)
                    yaw = np.arctan2(room.center_xy[1]-y, room.center_xy[0]-x)
                    if self.place(room, self.choose(standing), "standing", x, y, float(yaw)):
                        break
        # Only the shoulder of a wide lane is eligible. The reserved 95 cm strip stays clear.
        for i in range(self.people.get("corridor_people_count", 6)):
            for _ in range(100):
                room = self.rng.choice(wide)
                x = self.rng.uniform(room.x_min+.5, room.x_max-.5)
                y = self.rng.choice((room.y_min+.33, room.y_max-.33))
                key = self.choose(standing) if i % 3 == 0 else "proc_human_walking"
                if self.place(room, key, "corridor_person", x, y, self.rng.choice((0., pi))):
                    break

    def floor_clutter(self):
        rooms = [r for r in self.scene.rooms if not r.kind.startswith("corridor")]
        storage = [r for r in rooms if r.kind == "storage"]
        rooms += storage * 2
        target = round(self.real * self.odds)
        for room in storage:
            for edge in (room.x_min + 1., room.x_max - 1., room.center_xy[0]):
                if self.unknown >= target or self.place(room, "unknown", "floor_clutter", edge,
                                                        room.center_xy[1]):
                    break
        for _ in range(target * 12):
            if self.unknown >= target:
                break
            room = self.rng.choice(rooms)
            x = self.rng.uniform(room.x_min + .33, room.x_max - .33)
            y = self.rng.uniform(room.y_min + .33, room.y_max - .33)
            if room.kind != "storage":
                if self.rng.random() < .5:
                    x = self.rng.choice((room.x_min + .34, room.x_max - .34))
                else:
                    y = self.rng.choice((room.y_min + .34, room.y_max - .34))
            self.place(room, "unknown", "floor_clutter", x, y)

    def flight_component(self):
        """Flood the inflated horizontal slice once. Reject free but isolated seed pockets."""
        width, length = self.scene.metadata["footprint_xy"]
        clear = np.ones((round(width*10)+1, round(length*10)+1), dtype=bool)
        for x, y, z, a, b, c in self.boxes:
            if z < 1.68 and c > 1.12:
                i, j = np.maximum(0, np.ceil([(x-.28)*10, (y-.28)*10]).astype(int))
                clear[i:int((a+.28)*10)+1, j:int((b+.28)*10)+1] = False
        start = next(r for r in self.scene.rooms if r.kind == "corridor_wide")
        pending = [tuple(round(v*10) for v in start.center_xy)]
        reachable = np.zeros_like(clear)
        while pending:
            i, j = pending.pop()
            if clear[i, j] and not reachable[i, j]:
                reachable[i, j] = True
                pending.extend([(i-1, j), (i+1, j), (i, j-1), (i, j+1)])
        return reachable

    def seed_point(self, room: RoomMeta, reachable):
        """Reserve a 0.3 m envelope on all axes, using the same bounds as placement."""
        x, y = room.center_xy
        for i in range(500):
            if i:
                x = self.rng.uniform(room.x_min + .31, room.x_max - .31)
                y = self.rng.uniform(room.y_min + .31, room.y_max - .31)
            if not reachable[round(x*10), round(y*10)]:
                continue
            box = (x-.3, y-.3, 1.1, x+.3, y+.3, 1.7)
            if not any(overlaps(box, b) for b in self.boxes):
                self.scene.seed_points_xyz.append((x, y, 1.4))
                return
        raise UnreachableRoom(f"No free seed point in {room.room_id}")

    def run(self) -> None:
        builders = {"office_open": self.office, "meeting": self.meeting, "lounge": self.lounge,
                    "storage": self.storage, "bar_lounge": self.bar}
        for room in self.scene.rooms:
            if room.kind in builders:
                builders[room.kind](room)
        if self.people.get("enabled", True):
            self.populate()
        self.floor_clutter()
        reachable = self.flight_component()
        for room in self.scene.rooms:
            self.seed_point(room, reachable)
        self.scene.metadata.update(asset_count=self.real, unknown_count=self.unknown)
        self.scene.metadata["people"] = [
            dict(name=m.name, asset_id=m.metadata["asset_id"], role=m.metadata["role"],
                 room_id=m.metadata["room_id"], xy=((m.vertices.min(0)+m.vertices.max(0))[:2]/2).tolist())
            for m in self.scene.meshes if m.category == "people"
        ]

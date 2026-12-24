"""Semantic camera placement and presentation of the public WorldScene geometry."""
import os
import sys
import warnings
from pathlib import Path

import numpy as np

from uav_world_gen.core import WorldScene

WIDTH, HEIGHT = 1600, 1200
VIEWS = ("01_topdown_cutaway", "02_iso_cutaway", "03_corridor_doorway",
         "04_bar_slot_closeup", "05_desk_legs_tabletop", "06_wall_cabinets_3d",
         "08_windows_and_people")
COLORS = ("#bad9f2", "#e5cdee", "#f4dca7", "#bce4d8", "#f7bdb0",
          "#d6daed", "#a7c1c9", "#d7e9ae", "#f5c592", "#b5cfed")


def _reachable(scene):
    links = {r.room_id: set() for r in scene.rooms}
    for o in scene.openings:
        if o.room_a in links and o.room_b in links:
            links[o.room_a].add(o.room_b)
            links[o.room_b].add(o.room_a)
    pending = list(links)[:1]
    seen = set()
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(links[node] - seen)
    return seen


def draw_connectivity_map(scene: WorldScene, path: Path):
    from PIL import Image, ImageDraw, ImageFont

    def font(size, bold=False):
        filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        for name in (filename, "/System/Library/Fonts/Supplemental/Arial.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
        return ImageFont.load_default()

    image = Image.new("RGB", (1800, 1320), "#f6f7f9")
    draw = ImageDraw.Draw(image)
    dark = "#183047"
    title, label, small = font(42, True), font(22, True), font(18)
    reachable = _reachable(scene)
    kinds = sorted({r.kind for r in scene.rooms})
    colors = {k: COLORS[i % len(COLORS)] for i, k in enumerate(kinds)}
    draw.text((60, 38), "Connectivity   /   " + scene.world_type.replace("_", " ").title(), dark, title)
    draw.text((1370, 54), f"SEED   {scene.seed:03d}", dark, label)
    draw.line((60, 113, 1740, 113), "#bac8d4", 2)
    lo, hi = scene.bounds()
    if scene.rooms:
        lo = np.array([min(r.x_min for r in scene.rooms), min(r.y_min for r in scene.rooms)])
        hi = np.array([max(r.x_max for r in scene.rooms), max(r.y_max for r in scene.rooms)])
    scale = min(1240 / max(.1, hi[0]-lo[0]), 1080 / max(.1, hi[1]-lo[1]))
    cx, cy = (lo[:2] + hi[:2]) / 2

    def project(x, y):
        return (680 + (x-cx)*scale, 710 - (y-cy)*scale)

    compounds = {member: f"{g['shape']}{i+1}" for i, g in enumerate(
        scene.metadata.get("compound_rooms", [])) for member in g["members"]}
    rooms = {r.room_id: r for r in scene.rooms}
    for i, r in enumerate(scene.rooms):
        status = dark if r.room_id in reachable else "#d93839"
        draw.rectangle([project(r.x_min, r.y_max), project(r.x_max, r.y_min)], colors[r.kind], status, 3)
        x, y = project(*r.center_xy)
        text = compounds.get(r.room_id, f"{i+1:02d}")
        if min(r.size_xy) * scale > 87 and r.size_xy[0] * scale > 200:
            text += "  " + r.kind.replace("_", " ").title()
        if r.size_xy[0] > r.size_xy[1] and r.size_xy[1] * scale < 64:
            x -= 32
        else:
            y -= 20
        draw.text((x, y), text, status, small, anchor="mm")
    accents = {"doorway": "#008449", "bar_slot": "#e76500",
               "window_slot": "#0475ee", "high_transom": "#8b28bd"}
    for o in scene.openings:
        x, y = o.center[:2]
        dx, dy = np.array([-o.normal_xy[1], o.normal_xy[0]]) * o.width / 2
        ends = [project(x-dx, y-dy), project(x+dx, y+dy)]
        if o.kind == "passage":
            draw.line(ends, colors[rooms[o.room_a].kind], round(10+scale*.16))
            continue
        draw.line(ends, "white", 13)
        draw.line(ends, accents.get(o.kind, dark), 9)
    people = [m for m in scene.meshes if m.category == "people"]
    for person in people:
        u, v = project(*person.vertices[:, :2].mean(0))
        draw.ellipse((u-4, v-4, u+4, v+4), "#97264c", "white", 1)
    for x, y, _ in scene.seed_points_xyz:
        u, v = project(x, y)
        draw.ellipse((u-5, v-5, u+5, v+5), "#2343af", "white", 2)
    x = 1360
    ok = len(reachable) == len(scene.rooms)
    draw.text((x, 170), "REACHABILITY", dark, label)
    status = f"{len(reachable)} / {len(scene.rooms)} reachable" if scene.rooms else "No room graph"
    draw.text((x, 214), status, "#087051" if ok else "#d93839", label)
    draw.text((x, 306), "SPACES", dark, label)
    for i, kind in enumerate(kinds):
        y = 356 + i * min(46, 465 // len(kinds))
        draw.rectangle((x, y, x+32, y+24), colors[kind], dark)
        draw.text((x+54, y+12), kind.replace("_", " ").title(), dark, small, anchor="lm")
    draw.text((x, 852), "CONNECTIONS", dark, label)
    for i, (kind, color) in enumerate(accents.items()):
        y = 912 + i*47
        draw.line((x, y, x+36, y), color, 9)
        count = sum(o.kind == kind for o in scene.openings)
        draw.text((x+54, y), f"{kind.replace('_', ' ').title()}   {count}", dark, small, anchor="lm")
    draw.ellipse((x+10, 1124, x+26, 1140), "#2343af")
    draw.text((x+54, 1132), f"Seed points   {len(scene.seed_points_xyz)}", dark, small, anchor="lm")
    draw.ellipse((x+10, 1167, x+26, 1183), "#97264c")
    draw.text((x+54, 1175), f"People   {len(people)}", dark, small, anchor="lm")
    draw.text((x, 1220), "L / T labels group connected subrooms", dark, small)
    draw.text((x, 1250), "Red outlines mark unreachable rooms", dark, small)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def _candidates(scene, view):
    """Yield eye, subject, framing width and points to check for occlusion."""
    rooms = {r.room_id: r for r in scene.rooms}
    if view == 6:
        people = [m for m in scene.meshes if m.category == "people"]
        for opening in scene.openings:
            if opening.kind not in ("window_slot", "high_transom"):
                continue
            center = np.array(opening.center)
            normal = np.array([*opening.normal_xy, 0.])
            tangent = np.array([-normal[1], normal[0], 0.])
            for person in people:
                if person.metadata.get("room_id") not in (opening.room_a, opening.room_b):
                    continue
                head = person.vertices.mean(0)
                head[2] = person.vertices[:, 2].max() - .18
                side = (head-center) @ tangent
                if abs(side) > 2.4 or abs((head-center) @ normal) > 2.5:
                    continue
                sign = 1 if person.metadata["room_id"] == opening.room_b else -1
                for d in (3.1, 4.1, -2.6):
                    eye = center + normal * d * sign - tangent * np.sign(side)*.65
                    eye[2] = 1.52
                    aim = center + tangent * side * .35
                    aim[2] = .5 * center[2] + .56
                    yield eye, aim, 5., [center, head, head-[0, 0, .58], center-.35*sign*normal]
        return
    if view in (2, 3):
        for o in scene.openings:
            if o.kind != ("doorway" if view == 2 else "bar_slot"):
                continue
            normal = np.array([*o.normal_xy, 0.])
            tangent = np.array([-normal[1], normal[0], 0.])
            center = np.array(o.center)
            if view == 2:
                a, b = rooms.get(o.room_a), rooms.get(o.room_b)
                if not a or not b or b.kind.startswith("corridor"):
                    continue
                span = np.dot(np.abs(normal[:2]), a.size_xy)
                if span < 2.3:
                    continue
                for sign in (-1, 1):
                    eye = center - normal * (span - .42) + sign * tangent * 1.65
                    eye[2] = 1.25
                    yield eye, center, 5., [center + normal * .55, center + normal * 1.45]
            else:
                for d in (3.35, 2.95, 3.85):
                    for offset in (1.38, -1.38, .72, -.72):
                        eye = center + normal * d + tangent * offset
                        eye[2] = 1.62
                        checks = [center + tangent*i + normal*.6 for i in (-1.65, 0, 1.65)]
                        yield eye, center - [0, 0, .27], 6.15, checks
    else:
        for m in scene.meshes:
            if view == 4 and m.metadata.get("role") != "desk":
                continue
            if view == 5 and m.category != "wall_cabinet":
                continue
            lo, hi = m.vertices.min(0), m.vertices.max(0)
            target = (lo + hi) / 2
            if view == 4:
                target[2] = hi[2] - .10
                offsets = [(dx, -1.85) for dx in (1.65, -1.65, 1.2, -1.2)]
                checks = [target + [0, 0, .30], target + [0, 0, -.35]]
                checks += [target + [dx, -.3, .1] for dx in (-.52, .52)]
            else:
                room = rooms.get(m.metadata.get("room_id"))
                if room is None:
                    continue
                inward = np.asarray(room.center_xy) - target[:2]
                inward /= max(np.linalg.norm(inward), 1.e-6)
                offsets = [inward * 2.9 + s * np.array([-inward[1], inward[0]]) for s in (1.1, -1.1, 0)]
                checks = [target.copy(), target - [0, 0, .75], target - [0, 0, 1.55]]
                target[2] -= .65
            for dx, dy in offsets:
                eye = np.array([target[0]+dx, target[1]+dy, .85 if view == 4 else 1.38])
                yield eye, target, 3.55 if view == 4 else 4.65, checks


def _camera(scene, rays, view):
    candidates = list(_candidates(scene, view))
    if candidates:
        eyes = np.asarray([c[0] for c in candidates], dtype=np.float32)
        vectors = np.asarray([c[3] for c in candidates]) - eyes[:, None, :]
        origins = np.broadcast_to(eyes[:, None, :], vectors.shape)
        batch = np.concatenate((origins, vectors), axis=2).astype(np.float32)
        hits = rays.cast_rays(batch)["t_hit"].numpy()
        distances = rays.compute_distance(eyes).numpy()
        scores = np.minimum(hits, 1.).mean(axis=1) + .12 * np.minimum(distances, .65)
        targets = np.array([c[1] for c in candidates])
        forward = targets - eyes
        if view == 4:
            # Prefer a well-equipped workstation, but not through a nearby chair back.
            desks = [m for m in scene.meshes if m.metadata.get("role") == "desk"]
            items = [m for m in scene.meshes if m.metadata.get("support")]
            richness = []
            for desk in desks:
                # A modesty panel may hide the central clearance from the selected side.
                below = desk.vertices[desk.vertices[:, 2] < .55, 0]
                x = desk.vertices[:, 0]
                open_legs = not np.any(abs(below - (x.min()+x.max())/2) < np.ptp(x)*.35)
                props = [m for m in items if m.metadata["support"] == desk.name]
                lamp = any("lamp" in m.metadata.get("asset_id", "") for m in props)
                richness.append(len(props) + 3*open_legs + 2*lamp + min(2., np.ptp(x)))
            scores += .055 * np.repeat(richness, len(candidates) // len(desks))
        if view == 6:
            # Keep the person and the aperture in frame, including at oblique angles.
            sight = forward / np.linalg.norm(forward, axis=1, keepdims=True)
            angles = (vectors * sight[:, None]).sum(2) / np.linalg.norm(vectors, axis=2)
            scores -= (angles.min(1) < .88) * .45
            # Alternate sill-height and high openings across the preview set.
            high = vectors[:, 0, 2] > .55
            scores += .17 * (high == bool(scene.seed % 2))
        if view in (3, 5):
            # An oblique view shows the thickness of the opening or the floating cabinet.
            scores += .045 * np.min(np.abs(forward[:, :2]), axis=1)
        # Inspect a grid across the frame for obstructions in the immediate foreground.
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right, axis=1, keepdims=True)
        up = np.cross(right, forward)
        up /= np.linalg.norm(up, axis=1, keepdims=True)
        span = np.array([c[2] for c in candidates])[:, None, None]
        dx, dy = np.meshgrid(np.linspace(-.4, .4, 7), np.linspace(-.3, .3, 5))
        offsets = right[:, None] * dx.reshape(1, -1, 1) + up[:, None] * dy.reshape(1, -1, 1)
        grid = forward[:, None] + offsets * span
        test = np.concatenate((np.broadcast_to(eyes[:, None], grid.shape), grid), axis=2)
        foreground = rays.cast_rays(test.astype(np.float32))["t_hit"].numpy() < .50
        scores -= foreground.mean(axis=1)
        scores[distances < .19] = -1
        if scores.max() > .45:
            return candidates[int(scores.argmax())][:3]
    # Worlds without these semantic features still get views from navigable points.
    lo, hi = scene.bounds()
    center = (lo+hi)/2
    if scene.seed_points_xyz:
        eye = np.array(scene.seed_points_xyz[view % len(scene.seed_points_xyz)])
        direction = np.array([np.cos(view), np.sin(view), 0.])
        return eye, eye + direction * 3., 5.
    radius = max(np.linalg.norm(hi-lo), 1.)
    return center + np.array([np.cos(view), np.sin(view), .4]) * radius, center, radius * 1.4


def _geometry(o3d, meshes):
    """Batch by visibility. Duplicate box corners so architectural edges stay sharp."""
    vertices, faces, colors = [], [], []
    offset = 0
    for m in meshes:
        v, f = m.vertices, m.triangles
        rgb = m.vertex_colors if m.vertex_colors is not None else np.broadcast_to(m.color_rgb, v.shape)
        if len(v) == 8 and len(f) == 12:
            v, rgb = v[f.ravel()], rgb[f.ravel()]
            f = np.arange(len(v)).reshape(-1, 3)
        vertices.append(v)
        faces.append(f + offset)
        # The catalog stores sRGB values. The lit shader expects linear vertex colors.
        colors.append(np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4))
        offset += len(v)
    geometry = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.vstack(vertices)),
                                         o3d.utility.Vector3iVector(np.vstack(faces)))
    geometry.vertex_colors = o3d.utility.Vector3dVector(np.vstack(colors))
    geometry.compute_vertex_normals()
    return geometry


def _overview(camera, projection, scene, view):
    lo, hi = scene.bounds()
    center = (lo + hi) / 2
    radius = max(np.linalg.norm(hi - lo), 1.)
    direction = np.array([0., 0., 1.] if view == 0 else [.48, -.76, 1.15])
    up = np.array([0., 1., 0.] if view == 0 else [0., 0., 1.])
    direction /= np.linalg.norm(direction)
    right = np.cross(up, direction)
    right /= np.linalg.norm(right)
    vertical = np.cross(direction, right)
    aspect = WIDTH / HEIGHT
    half = .54 * max(abs(right) @ (hi-lo) / aspect, abs(vertical) @ (hi-lo))
    camera.look_at(center, center + direction * radius, up)
    camera.set_projection(projection, -half*aspect, half*aspect, -half, half, .05, radius*3)


def render_previews(scene: WorldScene, directory: Path):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    draw_connectivity_map(scene, directory / "07_connectivity_map.png")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    try:
        import open3d as o3d
    except (ImportError, OSError) as exc:
        warnings.warn(f"Open3D unavailable, skipped 3D previews ({exc})")
        return
    from .yopo_dataset import build_raycast_scene

    rendering = o3d.visualization.rendering
    renderer = rendering.OffscreenRenderer(WIDTH, HEIGHT)
    world = renderer.scene
    world.set_background([.86, .89, .92, 1.])
    world.view.set_ambient_occlusion(True)
    material = rendering.MaterialRecord()
    material.shader = "defaultLit"
    material.base_roughness = .78
    for group, ceiling in (("world", False), ("roof", True)):
        meshes = [m for m in scene.meshes if (m.category == "ceiling") == ceiling]
        if meshes:
            world.add_geometry(group, _geometry(o3d, meshes), material)
    lights = world.scene
    lights.enable_sun_light(False)
    lights.set_indirect_light_intensity(34500.)
    lights.add_directional_light("key", [1., .96, .91], [.55, .35, -1.], 34500., False)
    lights.add_directional_light("fill", [.90, .95, 1.], [-.7, -.55, -.45], 18500., False)
    rays = build_raycast_scene(scene)
    for view, name in enumerate(VIEWS):
        # Cast shadows only in roofless views. A closed roof would black out the interior.
        lights.enable_light_shadow("key", view < 2)
        if world.has_geometry("roof"):
            world.show_geometry("roof", view >= 2)
        if view < 2:
            _overview(world.camera, rendering.Camera.Projection.Ortho, scene, view)
        else:
            eye, target, span = _camera(scene, rays, view)
            fov = 2 * np.degrees(np.arctan(span * HEIGHT / (2 * WIDTH * np.linalg.norm(target-eye))))
            renderer.setup_camera(float(np.clip(fov, 36, 85)), target, eye, [0., 0., 1.])
            if view == 3:
                # Light the far side so a pale wall beyond the slot does not match the lintel.
                beyond = target + (target - eye) * .38
                beyond[2] = 1.9
                lights.add_point_light("reveal", [1., .94, .80], beyond, 1350000., 5.2, False)
        image = renderer.render_to_image()
        if view == 3:
            lights.remove_light("reveal")
        if not o3d.io.write_image(str(directory / f"{name}.png"), image):
            raise OSError(f"Failed to write {name}")

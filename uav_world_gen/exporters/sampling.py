"""Allocate exact frame quotas, then target visible semantic features in NWU."""
from dataclasses import dataclass

import numpy as np


KINDS = ("general_free", "under_desk", "tabletop_clutter", "opening_approach", "crowd_corridor")


@dataclass
class Pose:
    kind: str
    position: np.ndarray
    yaw: float
    pitch: float
    clearance: float
    target: str = ""


def quotas(settings):
    weights = settings.get("sampling_weights") or {"general_free": 1.}
    if set(weights) - set(KINDS):
        raise ValueError("Unknown sampling category")
    values = np.array([weights.get(k, 0.) for k in KINDS], dtype=float)
    count = settings.get("samples", 2000)
    if not np.isfinite(values).all() or np.any(values < 0) or not values.sum() or count <= 0:
        raise ValueError("Invalid sampling weights or frame count")
    exact = count * values / values.sum()
    whole = np.floor(exact).astype(int)
    for i in np.argsort(whole - exact)[:count-whole.sum()]:
        whole[i] += 1
    return dict(zip(KINDS, whole.tolist()))


def _candidates(scene, kind, rng):
    rooms = {room.room_id: room for room in scene.rooms}
    by_name = {m.name: m for m in scene.meshes}
    items = {}
    for mesh in scene.meshes:
        if mesh.metadata.get("support"):
            items.setdefault(mesh.metadata["support"], []).append(mesh)
    sources = []
    if kind == "opening_approach":
        sources = [o for o in scene.openings
                   if o.kind in ("doorway", "window_slot", "bar_slot", "high_transom")]
    else:
        for mesh in scene.meshes:
            role = mesh.metadata.get("role")
            if kind == "under_desk" and role == "desk":
                sources.append(mesh)
            if kind == "tabletop_clutter" and role in ("desk", "countertop") and mesh.name in items:
                sources.append(mesh)
            if kind == "crowd_corridor" and (role == "corridor_person" or mesh.category == "wall_cabinet"):
                sources.append(mesh)
    if not sources:
        raise ValueError(f"No eligible targets for {kind}")
    bounds = {m.name: (m.vertices.min(0), m.vertices.max(0))
              for m in by_name.values() if m.metadata.get("role") or m.category == "wall_cabinet"}
    while True:
        target = sources[rng.integers(len(sources))]
        angle = rng.uniform(-np.pi, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle), 0.])
        if kind == "opening_approach":
            aim = np.asarray(target.center)
            sign = rng.choice((-1, 1))
            eye = aim + np.array([*target.normal_xy, 0.]) * sign * rng.uniform(.6, 2.2)
            room = rooms.get(target.room_b if sign > 0 else target.room_a)
            name = target.opening_id
        else:
            name = target.name
            low, high = bounds[name]
            center = (low + high) / 2
            room = rooms.get(target.metadata.get("room_id"))
            if kind == "under_desk":
                eye = center + rng.uniform(-.19, .19, 3) * (high-low)
                eye[2] = rng.uniform(.22, .58)
                # Exit via the nearest long side, aiming past the front or rear legs.
                axis = np.argmin((high-low)[:2])
                aim = eye.copy()
                aim[axis] += np.sign(eye[axis]-center[axis]) * 1.3
                aim[1-axis] += rng.uniform(-.45, .45)
            elif kind == "tabletop_clutter":
                props = items[name]
                prop = props[rng.integers(len(props))]
                aim = (prop.vertices.min(0)+prop.vertices.max(0))/2
                eye = aim + direction * rng.uniform(.32, .72)
                eye[2] = high[2] + rng.uniform(.14, .45)
                if np.any(eye[:2] < low[:2]) or np.any(eye[:2] > high[:2]):
                    yield None
                    continue
            else:
                aim = center
                eye = center + direction * rng.uniform(.6, 1.94)
                eye[2] += rng.uniform(-.38, .35)
        if room and not (room.x_min < eye[0] < room.x_max and room.y_min < eye[1] < room.y_max
                         and room.z_floor < eye[2] < room.z_ceil):
            yield None
            continue
        yield eye, aim, name


def targeted(scene, rays, settings, rng, kind, count):
    safe = settings.get("safe_dist", .28)
    stream = _candidates(scene, kind, rng)
    accepted = []
    for _ in range(60):
        batch = [next(stream) for _ in range(max(128, (count-len(accepted))*6))]
        valid = [c for c in batch if c is not None]
        if not valid:
            continue
        points, aims, names = zip(*valid)
        xyz = np.asarray(points, dtype=np.float32)
        delta = np.asarray(aims, dtype=np.float32) - xyz
        distances = rays.compute_distance(xyz).numpy()
        free = (distances >= safe) & (rays.compute_occupancy(xyz, nsamples=3).numpy() == 0)
        hit = rays.cast_rays(np.column_stack((xyz, delta)))["t_hit"].numpy()
        # A target may itself be solid. Openings, however, must be visible through the centre.
        free &= hit >= (1. if kind == "opening_approach" else .52)
        for i in np.flatnonzero(free):
            x, y, z = delta[i]
            yaw = float(np.arctan2(y, x))
            pitch = float(-np.arctan2(z, np.hypot(x, y)))
            accepted.append(Pose(kind, xyz[i], yaw, pitch, float(distances[i]), names[i]))
            if len(accepted) == count:
                return accepted
    raise ValueError(f"Only {len(accepted)} safe {kind} samples for quota {count}")

"""Closed, irregular obstacles with a bounded indoor scale."""
from math import pi
from random import Random

from uav_world_gen.core import PlacedMesh
from uav_world_gen.core.geometry import box_mesh, prism_mesh


def obstacle(name: str, rng: Random, x: float, y: float, z: float, room_id: str,
             support: str = "") -> PlacedMesh:
    """Use the support plane as z=0 locally, even for slanted boxes and prisms."""
    low, high = (.06, .28) if support else (.22, .65)
    width, depth, height = (rng.uniform(low, high) for _ in range(3))
    if rng.random() < .45:
        vertices, triangles = box_mesh(0, 0, 0, 1, 1, 1)
    else:
        vertices, triangles = prism_mesh(rng.randint(4, 8), 1, 1, yaw_rad=rng.uniform(0, pi))
    if rng.random() < .5:
        vertices[:, 0] += rng.uniform(-.35, .35) * vertices[:, 2]
    # Normalize after shearing so the final AABB still obeys all three size limits.
    vertices -= vertices.min(axis=0)
    vertices *= (width, depth, height) / vertices.max(axis=0)
    vertices += (x - width / 2, y - depth / 2, z)
    color = rng.choice([(.58, .42, .27), (.33, .41, .45), (.68, .59, .48), (.44, .48, .36)])
    return PlacedMesh(name, "clutter", vertices, triangles, color,
                      metadata={"room_id": room_id, "support": support, "unknown": True})

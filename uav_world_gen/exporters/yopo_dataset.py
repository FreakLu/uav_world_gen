"""YOPO poses use forward/left/up axes in NWU. PNGs store normalized axial depth."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from uav_world_gen.core import WorldScene

from .sampling import Pose, quotas, targeted


def build_raycast_scene(scene):
    import open3d as o3d

    rays = o3d.t.geometry.RaycastingScene()
    for mesh in scene.meshes:
        rays.add_triangles(np.ascontiguousarray(mesh.vertices, dtype=np.float32),
                           np.ascontiguousarray(mesh.triangles, dtype=np.uint32))
    return rays


def _surface_cloud(scene, voxel):
    """Stratify by mesh so even the smallest objects contribute before voxel filtering."""
    import open3d as o3d

    o3d.utility.random.seed(int(scene.seed))
    cloud = o3d.geometry.PointCloud()
    for mesh in scene.meshes:
        geo = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                        o3d.utility.Vector3iVector(mesh.triangles))
        n = max(64, int(np.ceil(6 * geo.get_surface_area() / voxel**2)))
        cloud += geo.sample_points_uniformly(n).voxel_down_sample(voxel)
    return cloud.voxel_down_sample(voxel)


def _sample_positions(scene, rays, settings, rng):
    count = settings.get("samples", 2000)
    safe = settings.get("safe_dist", .28)
    step = settings.get("grid_step", .08)
    if count < 1 or safe <= 0 or step <= 0:
        raise ValueError("samples, safe_dist and grid_step must be positive")
    boxes = [[r.x_min, r.y_min, r.z_floor + .55, r.x_max, r.y_max, r.z_ceil - .45]
             for r in scene.rooms]
    if not boxes:
        lower, upper = scene.bounds()
        boxes = [[*lower[:2], lower[2] + .55, *upper[:2], upper[2] - .45]]
    regions = np.asarray(boxes, dtype=float)
    regions = regions[(regions[:, 3:] > regions[:, :3]).all(1)]
    if not len(regions):
        raise ValueError("No sampling region within the camera height limits")
    seeds = np.asarray(scene.seed_points_xyz, dtype=float).reshape(-1, 3)
    seeds = [p for p in seeds if ((p >= regions[:, :3]) & (p <= regions[:, 3:])).all(1).any()]
    accepted = []
    for attempt in range(50):
        selected = regions[rng.integers(len(regions), size=max(128, count * 2))]
        start = selected[:, :3]
        offsets = rng.random(start.shape) * (selected[:, 3:] - start)
        xyz = start + np.floor(offsets / step) * step
        if not attempt and seeds:
            xyz = np.vstack((rng.permutation(seeds), xyz))
        xyz = xyz.astype(np.float32)
        distances = rays.compute_distance(xyz).numpy()
        # Distance alone would also admit the interior of a solid obstacle.
        free = (distances >= safe) & (rays.compute_occupancy(xyz, nsamples=3).numpy() == 0)
        accepted.extend(zip(xyz[free], distances[free]))
        if len(accepted) >= count:
            return accepted[:count]
    raise ValueError(f"Only {len(accepted)} safe camera positions found for {count} frames")


def sample_poses(scene, rays, settings, rng):
    poses = []
    for kind, count in quotas(settings).items():
        if not count:
            continue
        if kind == "general_free":
            positions = _sample_positions(scene, rays, dict(settings, samples=count), rng)
            poses.extend(Pose(kind, point, rng.uniform(-np.pi, np.pi), rng.uniform(-.23, .23),
                              float(dist)) for point, dist in positions)
        else:
            poses.extend(targeted(scene, rays, settings, rng, kind, count))
    rng.shuffle(poses)
    return poses


def _encode_depth(depth, limit):
    """Positive infinity from missed rays saturates at the camera range."""
    return np.rint(np.clip(depth, 0.0, limit) * (65535.0 / limit)).astype(np.uint16)


def _write_depths(directory, index, rays, positions, camera):
    from PIL import Image
    from scipy.spatial.transform import Rotation

    w, h = camera["width"], camera["height"]
    limit = camera["max_depth"]
    v, u = np.indices((h, w), dtype=np.float32)
    # Do not unit-normalize. A ray parameter of one is one metre along optical Z.
    directions = np.stack((np.ones_like(u), (camera["cx"] - u) / camera["fx"],
                           (camera["cy"] - v) / camera["fy"]), axis=-1)
    batch = np.empty((h, w, 6), dtype=np.float32)
    with (directory / f"pose-{index}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("px", "py", "pz", "qw", "qx", "qy", "qz"))
        for i, pose in enumerate(positions):
            position = pose.position
            rot = Rotation.from_euler("ZY", [pose.yaw, pose.pitch])
            qx, qy, qz, qw = rot.as_quat()
            writer.writerow((*position, qw, qx, qy, qz))
            batch[:, :, :3] = position
            batch[:, :, 3:] = directions @ rot.as_matrix().astype(np.float32).T
            depth = rays.cast_rays(batch)["t_hit"].numpy()
            raw = _encode_depth(depth, limit)
            Image.fromarray(raw).save(directory / str(index) / f"img_{i}.png")


def check_alignment(directory, index, camera):
    """Reopen all three formats. Compare sampled valid pixels to the serialized point cloud."""
    import open3d as o3d
    from PIL import Image
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    cloud = o3d.io.read_point_cloud(str(directory / f"pointcloud-{index}.ply"))
    tree = cKDTree(np.asarray(cloud.points))
    poses = np.loadtxt(directory / f"pose-{index}.csv", delimiter=",", skiprows=1, ndmin=2)
    limit = camera["max_depth"]
    errors = []
    for i in np.unique(np.linspace(0, len(poses)-1, min(16, len(poses)), dtype=int)):
        pose = poses[i]
        with Image.open(directory / str(index) / f"img_{i}.png") as image:
            raw = np.asarray(image, dtype=np.uint16)
        # Saturated rays carry no surface location for the nearest-neighbour test.
        v, u = np.nonzero((raw > 0) & (raw < 65535))
        if not len(v):
            continue
        stride = max(1, len(v) // 4096)
        v, u = v[::stride], u[::stride]
        z = raw[v, u] * (limit / 65535.0)
        local = np.column_stack((z, -(u - camera["cx"]) * z / camera["fx"],
                                 -(v - camera["cy"]) * z / camera["fy"]))
        world = Rotation.from_quat(pose[[4, 5, 6, 3]]).apply(local) + pose[:3]
        errors.append(tree.query(world)[0])
    if not errors:
        raise ValueError("No valid depth pixels for alignment verification")
    return np.concatenate(errors)


def export_yopo_dataset(scene: WorldScene, directory: Path, cfg: dict) -> dict:
    import open3d as o3d

    settings = cfg.get("yopo_export", {})
    camera = dict(width=640, height=480, fx=385.8895263671875, fy=385.8895263671875,
                  cx=325.74346923828125, cy=235.4197235107422, max_depth=20.)
    camera.update(cfg.get("camera", {}))
    limit = camera["max_depth"]
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("max_depth must be finite and positive")
    index = int(settings.get("index", 0))
    voxel = settings.get("voxel_size", .05)
    if index < 0 or voxel <= 0:
        raise ValueError("Expected nonnegative index and positive voxel_size")
    directory = Path(directory)
    frames = directory / str(index)
    frames.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(scene.seed)
    rays = build_raycast_scene(scene)
    positions = sample_poses(scene, rays, settings, rng)
    cloud = _surface_cloud(scene, voxel)
    path = directory / f"pointcloud-{index}.ply"
    compact = settings.get("compact_xyz_ply", False)
    if compact:
        header = ("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {len(cloud.points)}\n"
                  "property float x\nproperty float y\nproperty float z\nend_header\n")
        with path.open("wb") as f:
            f.write(header.encode("ascii"))
            np.asarray(cloud.points, dtype="<f4").tofile(f)
    elif not o3d.io.write_point_cloud(str(path), cloud):
        raise OSError("Failed to write point cloud")
    _write_depths(directory, index, rays, positions, camera)
    errors = check_alignment(directory, index, camera)
    median = float(np.median(errors))
    report = dict(seed=scene.seed, index=index, samples=len(positions), camera=camera,
                  depth_encoding="uint16_norm_0_max_depth", max_depth=limit,
                  voxel_size=voxel, points=len(cloud.points), pixels_checked=len(errors),
                  min_clearance_m=min(p.clearance for p in positions), median_error_m=median,
                  sampling_counts=Counter(p.kind for p in positions), compact_xyz_ply=compact,
                  ply_bytes=path.stat().st_size,
                  frames=[dict(kind=p.kind, target=p.target, xyz=p.position.tolist(),
                               clearance_m=p.clearance) for p in positions],
                  median_error_mm=1000 * median, passed=median < .03)
    payload = json.dumps(report, indent=2)
    for filename in (f"export_report-{index}.json", "export_report.json"):
        (directory / filename).write_text(payload, encoding="utf-8")
    if not report["passed"]:
        raise AssertionError(f"Depth/cloud alignment median {median:.5f} m exceeds the 0.03 m limit")
    print(f"YOPO {len(positions)} frames, median alignment error {1000*median:.2f} mm")
    return report

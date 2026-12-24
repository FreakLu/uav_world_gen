"""Download CC0 Poly Haven models + export normalized NWU .npz/.glb assets and catalog.json."""
import argparse
import concurrent.futures
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from ruamel.yaml import YAML

from uav_world_gen.assets.gltf_loader import load_and_normalize_gltf
from uav_world_gen.assets.procedural import PROCEDURAL_SPECS
from uav_world_gen.core.glb import write_meshes_glb

USER_AGENT = "uav-world-gen/0.1 (CC0 UAV simulation dataset builder)"


def _http_get_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = _http_get_bytes(url)
    dst.write_bytes(data)


def fetch_polyhaven_asset(
    asset_spec: dict,
    assets_root: Path,
    resolution: str = "1k",
    max_triangles: int = 6500,
) -> Optional[dict]:
    asset_id = asset_spec["id"]
    category = asset_spec["category"]
    raw_dir = assets_root / "raw" / category / asset_id
    norm_dir = assets_root / "normalized" / category
    norm_npz = norm_dir / f"{asset_id}.npz"
    norm_glb = norm_dir / f"{asset_id}.glb"

    try:
        files_json = json.loads(_http_get_bytes(f"https://api.polyhaven.com/files/{asset_id}").decode("utf-8"))
        gltf_res = files_json.get("gltf", {})
        res_key = resolution if resolution in gltf_res else (next(iter(gltf_res.keys())) if gltf_res else None)
        if not res_key:
            print(f"[SKIP] {asset_id}: no glTF files available")
            return None
        entry = gltf_res[res_key]["gltf"]
        gltf_url = entry["url"]
        gltf_name = Path(gltf_url).name
        gltf_path = raw_dir / gltf_name
        _download_file(gltf_url, gltf_path)

        # Download .bin + diffuse texture (skip heavy normal/arm maps if not needed for vertex color baking)
        for rel_path, info in entry.get("include", {}).items():
            low = rel_path.lower()
            if low.endswith(".bin") or "diff" in low or "albedo" in low or "col" in low or not low.startswith("textures/"):
                _download_file(info["url"], raw_dir / rel_path)

        verts, tris, cols = load_and_normalize_gltf(
            gltf_path,
            target_height_m=asset_spec.get("target_height_m"),
            max_triangles=max_triangles,
        )
        norm_dir.mkdir(parents=True, exist_ok=True)
        mean_rgb = tuple(float(x) for x in cols.mean(axis=0))
        np.savez_compressed(norm_npz, vertices=verts, triangles=tris, vertex_colors=cols, default_rgb=np.array(mean_rgb, dtype=np.float32))
        write_meshes_glb([(asset_id, verts, tris, cols, mean_rgb)], norm_glb)

        size_xyz = [float(x) for x in (verts.max(axis=0) - verts.min(axis=0))]
        print(f"[OK]   {category}/{asset_id:28s} | tris={len(tris):5d} | size={size_xyz[0]:.2f}x{size_xyz[1]:.2f}x{size_xyz[2]:.2f}m")
        return {
            "asset_id": asset_id,
            "category": category,
            "subkind": asset_spec.get("subkind", category),
            "path": str(norm_npz.relative_to(assets_root)),
            "glb_path": str(norm_glb.relative_to(assets_root)),
            "size_xyz": size_xyz,
            "under_clearance_z": asset_spec.get("under_clearance_z"),
            "triangles": int(len(tris)),
            "source": "polyhaven",
            "license": "CC0",
            "tags": list(asset_spec.get("tags", [])),
        }
    except Exception as exc:
        print(f"[WARN] {asset_id} failed: {exc}")
        return None


def export_procedural_staples(assets_root: Path) -> List[dict]:
    records: List[dict] = []
    for spec in PROCEDURAL_SPECS:
        asset_id = spec["asset_id"]
        category = spec["category"]
        verts, tris, cols = spec["builder"]()
        norm_dir = assets_root / "normalized" / category
        norm_dir.mkdir(parents=True, exist_ok=True)
        norm_npz = norm_dir / f"{asset_id}.npz"
        norm_glb = norm_dir / f"{asset_id}.glb"
        mean_rgb = tuple(float(x) for x in cols.mean(axis=0))
        np.savez_compressed(norm_npz, vertices=verts, triangles=tris, vertex_colors=cols, default_rgb=np.array(mean_rgb, dtype=np.float32))
        write_meshes_glb([(asset_id, verts, tris, cols, mean_rgb)], norm_glb)
        size_xyz = [float(x) for x in (verts.max(axis=0) - verts.min(axis=0))]
        print(f"[PROC] {category}/{asset_id:28s} | tris={len(tris):5d} | size={size_xyz[0]:.2f}x{size_xyz[1]:.2f}x{size_xyz[2]:.2f}m")
        records.append(
            {
                "asset_id": asset_id,
                "category": category,
                "subkind": spec["subkind"],
                "path": str(norm_npz.relative_to(assets_root)),
                "glb_path": str(norm_glb.relative_to(assets_root)),
                "size_xyz": size_xyz,
                "under_clearance_z": spec.get("under_clearance_z"),
                "triangles": int(len(tris)),
                "source": "procedural",
                "license": "CC0",
                "tags": list(spec.get("tags", [])),
            }
        )
    return records


def render_catalog_contact_sheet(assets_root: Path, out_png: Path) -> Optional[Path]:
    """Render a grid contact sheet of all normalized assets using Open3D OffscreenRenderer."""
    try:
        import open3d as o3d
        from PIL import Image, ImageDraw
    except Exception as exc:
        print(f"[INFO] Skipping contact sheet render (requires open3d + PIL): {exc}")
        return None

    catalog_path = assets_root / "catalog.json"
    entries = json.loads(catalog_path.read_text(encoding="utf-8"))["assets"]
    if not entries:
        return None

    tile_w, tile_h = 320, 260
    cols_n = 6
    rows_n = (len(entries) + cols_n - 1) // cols_n
    sheet = Image.new("RGB", (cols_n * tile_w, rows_n * tile_h), (242, 244, 248))

    renderer = o3d.visualization.rendering.OffscreenRenderer(tile_w, tile_h)
    renderer.scene.set_background([0.95, 0.96, 0.98, 1.0])
    renderer.scene.scene.set_sun_light([-0.6, -0.4, -0.8], [1.0, 1.0, 0.98], 95000.0)
    renderer.scene.scene.enable_sun_light(True)
    renderer.scene.set_lighting(o3d.visualization.rendering.Open3DScene.LightingProfile.SOFT_SHADOWS, [-0.5, -0.4, -0.8])

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_roughness = 0.72

    for idx, entry in enumerate(entries):
        data = np.load(assets_root / entry["path"])
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(data["vertices"].astype(np.float64))
        mesh.triangles = o3d.utility.Vector3iVector(data["triangles"].astype(np.int32))
        mesh.vertex_colors = o3d.utility.Vector3dVector(data["vertex_colors"].astype(np.float64))
        mesh.compute_vertex_normals()

        renderer.scene.clear_geometry()
        renderer.scene.add_geometry("asset", mesh, mat)

        sx, sy, sz = entry["size_xyz"]
        radius = max(sx, sy, sz, 0.15)
        center = np.array([0.0, 0.0, sz * 0.45], dtype=np.float32)
        eye = center + np.array([1.45 * radius, -1.25 * radius, 0.95 * radius], dtype=np.float32)
        renderer.setup_camera(42.0, center, eye, np.array([0.0, 0.0, 1.0], dtype=np.float32))

        img = np.asarray(renderer.render_to_image())
        tile = Image.fromarray(img)
        draw = ImageDraw.Draw(tile)
        label = f"{entry['category']}/{entry['asset_id']}"
        dims = f"{sx:.2f}x{sy:.2f}x{sz:.2f}m ({entry['source'][:4]})"
        draw.rectangle([0, tile_h - 38, tile_w, tile_h], fill=(28, 32, 40))
        draw.text((8, tile_h - 34), label[:36], fill=(245, 247, 250))
        draw.text((8, tile_h - 18), dims, fill=(175, 210, 255))

        r, c = divmod(idx, cols_n)
        sheet.paste(tile, (c * tile_w, r * tile_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    print(f"[SHEET] Saved catalog contact sheet -> {out_png} ({len(entries)} assets)")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & normalize CC0 indoor furniture assets")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.yaml"))
    parser.add_argument("--assets-dir", type=Path, default=Path("~/uav_assets"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-download", action="store_true", help="Only build procedural staples")
    parser.add_argument("--contact-sheet", type=Path, default=None, help="Optional PNG path for visual catalog sheet")
    args = parser.parse_args()

    assets_root = args.assets_dir.expanduser().resolve()
    assets_root.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("r", encoding="utf-8") as f:
        manifest = YAML(typ="safe").load(f)

    resolution = manifest.get("polyhaven_resolution", "1k")
    max_tris = int(manifest.get("max_triangles_per_asset", 6500))
    records: List[dict] = []

    if not args.skip_download:
        specs = manifest.get("assets", [])
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(fetch_polyhaven_asset, s, assets_root, resolution, max_tris) for s in specs]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    records.append(rec)

    records.extend(export_procedural_staples(assets_root))
    records.sort(key=lambda r: (r["category"], r["asset_id"]))

    catalog = {"version": 1, "coordinate_frame": "NWU_metres_zmin0", "assets": records}
    catalog_path = assets_root / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    by_cat: Dict[str, int] = {}
    for r in records:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    print(f"[DONE] Wrote {catalog_path} with {len(records)} assets: {by_cat}")

    if args.contact_sheet is not None:
        render_catalog_contact_sheet(assets_root, args.contact_sheet.expanduser())


if __name__ == "__main__":
    main()

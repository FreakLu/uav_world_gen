"""Unified CLI entry point for uav_world_gen."""
import argparse
from pathlib import Path

from ruamel.yaml import YAML

from uav_world_gen.core import get_world, list_worlds


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal procedural 3D world generator for UAVs")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-worlds", help="List registered procedural world generators")

    gen = sub.add_parser("generate", help="Generate a 3D world from a YAML config")
    gen.add_argument("--config", type=Path, required=True, help="World YAML config path")
    gen.add_argument("--seed", type=int, default=None, help="Override random seed")
    gen.add_argument("--output", type=Path, default=None, help="Override output directory")
    gen.add_argument("--yopo-dataset", type=Path, default=None, help="Optional YOPO dataset output directory")
    gen.add_argument("--no-glb", action="store_true", help="Skip both GLB files")
    gen.add_argument("--no-previews", action="store_true", help="Skip preview image rendering")

    args = parser.parse_args()
    # Import built-in worlds so they self-register
    import uav_world_gen.worlds.indoor  # noqa: F401

    if args.command == "list-worlds":
        print("Registered worlds:", ", ".join(list_worlds()) or "(none)")
        return

    with args.config.open("r", encoding="utf-8") as f:
        cfg = YAML(typ="safe").load(f)
    seed = cfg.get("seed", 0) if args.seed is None else args.seed
    world_type = cfg.get("world_type", "indoor")
    builder = get_world(world_type)
    scene = builder(cfg, seed)
    out_dir = (args.output or Path(cfg.get("output_dir", f"outputs/{world_type}_seed{seed}"))).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Built {scene.world_type} seed={seed}: {len(scene.rooms)} rooms, "
          f"{len(scene.openings)} openings, {len(scene.meshes)} meshes -> {out_dir}")

    from uav_world_gen.exporters import export_world
    export_world(
        scene,
        out_dir=out_dir,
        cfg=cfg,
        render_previews=not args.no_previews,
        yopo_dataset_dir=args.yopo_dataset,
        no_glb=args.no_glb,
    )


if __name__ == "__main__":
    main()

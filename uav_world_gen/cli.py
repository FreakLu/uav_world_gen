"""Unified CLI entry point for uav_world_gen."""
import argparse
import json
from pathlib import Path

from ruamel.yaml import YAML

from uav_world_gen.core import get_world, list_worlds


def _generate_yopo(args, cfg, builder):
    """Keep training files in one directory and optional visualizations per map."""
    from uav_world_gen.exporters import export_world
    from uav_world_gen.exporters.yopo_dataset import export_yopo_dataset

    root = args.output.expanduser()
    root.mkdir(parents=True, exist_ok=True)
    settings = dict(cfg.get("yopo_export", {}))
    if args.samples is not None:
        settings["samples"] = args.samples

    maps = []
    for offset in range(args.num_maps):
        index = args.start_index + offset
        seed = args.start_seed + offset
        map_cfg = dict(cfg, seed=seed, yopo_export=dict(settings, index=index))
        print(f"Generating YOPO map {index} with seed {seed} ({offset+1}/{args.num_maps})")
        scene = builder(map_cfg, seed)
        if args.previews or args.glb:
            report = export_world(scene, root / "visuals" / str(index), map_cfg,
                                  render_previews=args.previews, no_glb=not args.glb,
                                  yopo_dataset_dir=root)
        else:
            report = export_yopo_dataset(scene, root, map_cfg)
        # Keep per-frame data in the indexed report, not in the batch summary.
        maps.append({k: v for k, v in report.items() if k != "frames"})
        del scene

    summary = dict(num_maps=len(maps), start_seed=args.start_seed, start_index=args.start_index,
                   total_samples=sum(m["samples"] for m in maps), maps=maps)
    (root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Exported {len(maps)} maps, {summary['total_samples']} frames to {root}")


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

    yopo = sub.add_parser("generate-yopo", help="Generate a batch of indexed YOPO training maps")
    yopo.add_argument("--config", type=Path, required=True, help="World YAML config path")
    yopo.add_argument("--output", type=Path, required=True, help="Shared dataset directory")
    yopo.add_argument("--num-maps", type=int, default=1, help="Number of maps (default: 1)")
    yopo.add_argument("--start-seed", type=int, default=0, help="First world seed (default: 0)")
    yopo.add_argument("--start-index", type=int, default=0, help="First map index (default: 0)")
    yopo.add_argument("--samples", type=int, help="Override yopo_export.samples per map")
    yopo.add_argument("--previews", action="store_true", help="Render previews for every map")
    yopo.add_argument("--glb", action="store_true", help="Write full and cutaway GLBs for every map")

    args = parser.parse_args()
    # Import built-in worlds so they self-register
    import uav_world_gen.worlds.indoor  # noqa: F401

    if args.command == "list-worlds":
        print("Registered worlds:", ", ".join(list_worlds()) or "(none)")
        return

    with args.config.open("r", encoding="utf-8") as f:
        cfg = YAML(typ="safe").load(f)
    world_type = cfg.get("world_type", "indoor")
    builder = get_world(world_type)
    if args.command == "generate-yopo":
        if args.num_maps < 1 or (args.samples is not None and args.samples < 1):
            yopo.error("--num-maps and --samples must be positive")
        if args.start_seed < 0 or args.start_index < 0:
            yopo.error("--start-seed and --start-index must be nonnegative")
        _generate_yopo(args, cfg, builder)
        return

    seed = cfg.get("seed", 0) if args.seed is None else args.seed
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

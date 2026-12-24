"""Shared exporters. Heavy rendering dependencies are imported on demand."""
from pathlib import Path

from uav_world_gen.core import WorldScene

from .glb_export import export_glb, write_scene_meta


def export_world(scene: WorldScene, out_dir, cfg, render_previews=True, yopo_dataset_dir=None,
                 no_glb=False):
    root = Path(out_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    if not no_glb:
        export_glb(scene, root / "world.glb")
        export_glb(scene, root / "world_cutaway.glb", exclude_categories=("ceiling",))
    write_scene_meta(scene, root / "scene_meta.json")
    if render_previews:
        from .preview import render_previews as render
        render(scene, root / "previews")
    if yopo_dataset_dir is not None:
        from .yopo_dataset import export_yopo_dataset
        return export_yopo_dataset(scene, Path(yopo_dataset_dir).expanduser(), cfg)

"""Fully connected indoor office generator."""
from pathlib import Path
from random import Random

from uav_world_gen.assets import AssetCatalog
from uav_world_gen.core import WorldScene, register_world

from .features import build_features
from .floorplan import build_floorplan
from .furnish import Furnisher


def build_indoor_world(cfg: dict, seed: int) -> WorldScene:
    rng = Random(seed)
    scene = WorldScene("indoor", seed)
    layout = cfg.get("layout", {})
    furnishing = cfg.get("furnishing", {})
    build_floorplan(scene, layout, rng, furnishing.get("room_types", ()))
    build_features(scene, layout, rng)
    catalog = AssetCatalog(Path(cfg.get("assets_dir", "~/uav_assets")))
    Furnisher(scene, catalog, furnishing, rng).run()
    return scene


register_world("indoor", build_indoor_world)

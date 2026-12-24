"""Core shared types, geometry helpers, and extensible world registry."""
from .registry import get_world, list_worlds, register_world
from .types import AssetEntry, OpeningMeta, PlacedMesh, RoomMeta, WorldScene

__all__ = [
    "AssetEntry",
    "OpeningMeta",
    "PlacedMesh",
    "RoomMeta",
    "WorldScene",
    "get_world",
    "list_worlds",
    "register_world",
]

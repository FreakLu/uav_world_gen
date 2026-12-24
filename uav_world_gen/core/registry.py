"""Plugin registry allowing indoor, forest, greenhouse, and custom worlds to share one pipeline."""
from typing import Callable, Dict, List

from .types import WorldScene

WorldBuilder = Callable[[dict, int], WorldScene]
_REGISTRY: Dict[str, WorldBuilder] = {}


def register_world(name: str, builder: WorldBuilder) -> None:
    if not name or not callable(builder):
        raise ValueError(f"Invalid world registration: {name!r}")
    _REGISTRY[name] = builder


def get_world(name: str) -> WorldBuilder:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown world type {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_worlds() -> List[str]:
    return sorted(_REGISTRY)

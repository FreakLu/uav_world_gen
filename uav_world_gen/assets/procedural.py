"""Detailed multi-part procedural indoor furniture & office staples (NWU metres, z_min=0, centered XY).

Used both alongside Poly Haven CC0 models (for modern office monitor, swivel chair,
thin-legged workstation desk, mugs, bar bottles) and as an offline fallback when
~/uav_assets has not yet been fetched.
"""
from typing import Dict, List, Tuple

import numpy as np

from uav_world_gen.core.geometry import box_mesh, prism_mesh

Part = Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]


def _merge_parts(parts: List[Part]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts_list, tris_list, cols_list = [], [], []
    v_offset = 0
    for v, t, rgb in parts:
        v = np.asarray(v, dtype=np.float64)
        t = np.asarray(t, dtype=np.int32)
        c = np.tile(np.asarray(rgb, dtype=np.float32), (len(v), 1))
        verts_list.append(v)
        tris_list.append(t + v_offset)
        cols_list.append(c)
        v_offset += len(v)
    verts = np.vstack(verts_list)
    tris = np.vstack(tris_list)
    cols = np.vstack(cols_list)
    # Center XY and ground z_min=0
    cx = 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    cy = 0.5 * (verts[:, 1].min() + verts[:, 1].max())
    z0 = verts[:, 2].min()
    verts[:, 0] -= cx
    verts[:, 1] -= cy
    verts[:, 2] -= z0
    return verts.astype(np.float32), tris.astype(np.int32), cols.astype(np.float32)


def make_workstation_desk(length: float = 1.50, depth: float = 0.76, height: float = 0.75) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Modern thin-legged workstation desk with open 0.70m passable under-table clearance."""
    wood = (0.72, 0.56, 0.39)
    steel = (0.24, 0.26, 0.29)
    top_t = 0.04
    leg = 0.045
    hx, hy = depth * 0.5, length * 0.5
    parts: List[Part] = []
    # Tabletop
    parts.append((*box_mesh(-hx, -hy, height - top_t, hx, hy, height), wood))
    # Subtle under-top steel apron beam (leaves >= 0.68m clear underneath)
    parts.append((*box_mesh(-hx + 0.06, -hy + 0.06, height - top_t - 0.03, hx - 0.06, hy - 0.06, height - top_t), steel))
    # 4 slender corner legs
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            lx = sx * (hx - 0.05)
            ly = sy * (hy - 0.05)
            parts.append((*box_mesh(lx - leg * 0.5, ly - leg * 0.5, 0.0, lx + leg * 0.5, ly + leg * 0.5, height - top_t), steel))
    return _merge_parts(parts)


def make_office_swivel_chair() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ergonomic 5-star caster swivel office chair with backrest and armrests."""
    fabric = (0.22, 0.27, 0.34)
    frame = (0.16, 0.17, 0.19)
    parts: List[Part] = []
    # 5-star caster base
    parts.append((*prism_mesh(12, 0.032, 0.36, (0.0, 0.0), 0.09), frame))
    for k in range(5):
        ang = 2.0 * np.pi * k / 5.0
        ca, sa = np.cos(ang), np.sin(ang)
        # Spoke via rotated small boxes along arm
        for r in (0.08, 0.16, 0.24):
            parts.append((*box_mesh(r * ca - 0.03, r * sa - 0.03, 0.07, r * ca + 0.03, r * sa + 0.03, 0.10), frame))
        # Caster wheel
        parts.append((*prism_mesh(8, 0.028, 0.065, (0.27 * ca, 0.27 * sa), 0.0), frame))
    # Seat cushion (facing +X)
    parts.append((*box_mesh(-0.24, -0.25, 0.44, 0.24, 0.25, 0.50), fabric))
    # Backrest spine + mesh back
    parts.append((*box_mesh(-0.27, -0.05, 0.44, -0.22, 0.05, 0.80), frame))
    parts.append((*box_mesh(-0.26, -0.23, 0.56, -0.20, 0.23, 1.00), fabric))
    # Left & right armrests
    for sy in (-1.0, 1.0):
        parts.append((*box_mesh(-0.04, sy * 0.25 - 0.02, 0.46, 0.04, sy * 0.25 + 0.02, 0.67), frame))
        parts.append((*box_mesh(-0.18, sy * 0.25 - 0.03, 0.66, 0.16, sy * 0.25 + 0.03, 0.70), frame))
    return _merge_parts(parts)


def make_four_leg_chair() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean 4-legged dining/meeting chair with open legs and slatted back."""
    wood = (0.58, 0.42, 0.28)
    pad = (0.34, 0.36, 0.40)
    parts: List[Part] = []
    # 4 legs
    for sx in (-0.19, 0.19):
        for sy in (-0.20, 0.20):
            h = 0.88 if sx < 0 else 0.45
            parts.append((*box_mesh(sx - 0.02, sy - 0.02, 0.0, sx + 0.02, sy + 0.02, h), wood))
    # Seat & pad
    parts.append((*box_mesh(-0.21, -0.22, 0.44, 0.21, 0.22, 0.48), wood))
    parts.append((*box_mesh(-0.19, -0.20, 0.48, 0.19, 0.20, 0.51), pad))
    # Back slats
    for zb in (0.62, 0.78):
        parts.append((*box_mesh(-0.21, -0.20, zb, -0.17, 0.20, zb + 0.08), wood))
    return _merge_parts(parts)


def make_office_monitor() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """27-inch widescreen office monitor on stand + slim keyboard & mouse."""
    bezel = (0.14, 0.15, 0.17)
    screen = (0.18, 0.29, 0.42)
    keys = (0.24, 0.25, 0.27)
    parts: List[Part] = []
    # Stand base & neck
    parts.append((*box_mesh(-0.11, -0.12, 0.0, 0.07, 0.12, 0.014), bezel))
    parts.append((*box_mesh(-0.08, -0.025, 0.014, -0.04, 0.025, 0.28), bezel))
    # Monitor body & screen face (+X)
    parts.append((*box_mesh(-0.04, -0.31, 0.13, -0.01, 0.31, 0.47), bezel))
    parts.append((*box_mesh(-0.01, -0.295, 0.145, -0.002, 0.295, 0.455), screen))
    # Keyboard & mouse in front (+X)
    parts.append((*box_mesh(0.09, -0.21, 0.0, 0.23, 0.13, 0.018), keys))
    parts.append((*box_mesh(0.11, 0.18, 0.0, 0.21, 0.24, 0.028), keys))
    return _merge_parts(parts)


def make_coffee_mug() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ceramic coffee mug with handle (realistic tabletop/bar prop)."""
    ceramic = (0.86, 0.84, 0.80)
    coffee = (0.24, 0.14, 0.08)
    parts: List[Part] = [
        (*prism_mesh(16, 0.042, 0.105, (0.0, 0.0), 0.0), ceramic),
        (*prism_mesh(14, 0.036, 0.006, (0.0, 0.0), 0.101), coffee),
        # Handle C-shape
        (*box_mesh(0.038, -0.008, 0.075, 0.072, 0.008, 0.090), ceramic),
        (*box_mesh(0.038, -0.008, 0.022, 0.072, 0.008, 0.036), ceramic),
        (*box_mesh(0.060, -0.008, 0.022, 0.074, 0.008, 0.090), ceramic),
    ]
    return _merge_parts(parts)


def make_bar_bottle_set() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Glass bottle + drinking glass pair for bar counters and meeting tables."""
    bottle = (0.16, 0.42, 0.28)
    cap = (0.76, 0.62, 0.34)
    glass = (0.72, 0.82, 0.88)
    parts: List[Part] = [
        # Bottle body + shoulder + neck + cap
        (*prism_mesh(16, 0.040, 0.19, (-0.04, 0.0), 0.0), bottle),
        (*prism_mesh(14, 0.028, 0.035, (-0.04, 0.0), 0.19), bottle),
        (*prism_mesh(12, 0.015, 0.065, (-0.04, 0.0), 0.225), bottle),
        (*prism_mesh(12, 0.017, 0.018, (-0.04, 0.0), 0.29), cap),
        # Companion tumbler glass
        (*prism_mesh(14, 0.034, 0.115, (0.075, 0.02), 0.0), glass),
    ]
    return _merge_parts(parts)


def make_tall_floor_plant() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indoor potted office plant with pot, trunk, and layered foliage canopy."""
    pot = (0.74, 0.50, 0.36)
    soil = (0.28, 0.20, 0.14)
    stem = (0.36, 0.27, 0.18)
    leaf1 = (0.22, 0.48, 0.24)
    leaf2 = (0.28, 0.56, 0.28)
    parts: List[Part] = [
        (*prism_mesh(14, 0.18, 0.34, (0.0, 0.0), 0.0), pot),
        (*prism_mesh(14, 0.165, 0.02, (0.0, 0.0), 0.33), soil),
        (*prism_mesh(8, 0.025, 0.65, (0.0, 0.0), 0.34), stem),
        (*prism_mesh(9, 0.22, 0.26, (0.04, 0.02), 0.72, yaw_rad=0.2), leaf1),
        (*prism_mesh(9, 0.20, 0.24, (-0.05, -0.04), 0.88, yaw_rad=0.7), leaf2),
        (*prism_mesh(8, 0.16, 0.22, (0.02, -0.03), 1.06, yaw_rad=1.2), leaf1),
    ]
    return _merge_parts(parts)


def make_office_trash_bin() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compact office mesh trash bin."""
    metal = (0.26, 0.28, 0.31)
    rim = (0.35, 0.37, 0.40)
    parts: List[Part] = [
        (*prism_mesh(14, 0.135, 0.32, (0.0, 0.0), 0.0), metal),
        (*prism_mesh(14, 0.145, 0.025, (0.0, 0.0), 0.31), rim),
    ]
    return _merge_parts(parts)


def make_human_standing(
    height: float = 1.72,
    shirt_rgb: Tuple[float, float, float] = (0.26, 0.42, 0.62),
    pants_rgb: Tuple[float, float, float] = (0.20, 0.22, 0.26),
    holding_tablet: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Articulated low-poly standing office worker facing +X (NWU metres, z_min=0)."""
    s = height / 1.72
    skin = (0.85, 0.70, 0.58)
    hair = (0.18, 0.14, 0.12)
    shoe = (0.14, 0.13, 0.12)
    parts: List[Part] = []
    # Shoes & legs
    for sy in (-0.095, 0.095):
        parts.append((*box_mesh(-0.06 * s, (sy - 0.045) * s, 0.0, 0.12 * s, (sy + 0.045) * s, 0.07 * s), shoe))
        parts.append((*prism_mesh(10, 0.052 * s, 0.40 * s, (0.0, sy * s), 0.07 * s), pants_rgb))
        parts.append((*prism_mesh(10, 0.064 * s, 0.40 * s, (0.0, sy * s), 0.45 * s), pants_rgb))
    # Pelvis & torso
    parts.append((*box_mesh(-0.10 * s, -0.16 * s, 0.82 * s, 0.10 * s, 0.16 * s, 0.96 * s), pants_rgb))
    parts.append((*box_mesh(-0.11 * s, -0.19 * s, 0.96 * s, 0.11 * s, 0.19 * s, 1.43 * s), shirt_rgb))
    # Neck, head, hair
    parts.append((*prism_mesh(10, 0.045 * s, 0.08 * s, (0.0, 0.0), 1.43 * s), skin))
    parts.append((*prism_mesh(12, 0.098 * s, 0.19 * s, (0.0, 0.0), 1.50 * s), skin))
    parts.append((*prism_mesh(12, 0.102 * s, 0.06 * s, (-0.01 * s, 0.0), 1.66 * s), hair))
    # Arms
    for sy in (-0.235, 0.235):
        parts.append((*prism_mesh(8, 0.044 * s, 0.28 * s, (0.0, sy * s), 1.13 * s), shirt_rgb))
        if holding_tablet and sy > 0:
            # Forearm bent forward holding tablet
            parts.append((*box_mesh(-0.03 * s, (sy - 0.04) * s, 1.07 * s, 0.25 * s, (sy + 0.04) * s, 1.15 * s), skin))
        else:
            parts.append((*prism_mesh(8, 0.036 * s, 0.27 * s, (0.02 * s, sy * s), 0.86 * s), skin))
    if holding_tablet:
        parts.append((*box_mesh(0.20 * s, -0.05 * s, 1.08 * s, 0.30 * s, 0.18 * s, 1.26 * s), (0.22, 0.25, 0.30)))
    return _merge_parts(parts)


def make_human_walking() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mid-stride walking office figure facing +X for corridors & open areas."""
    shirt = (0.64, 0.34, 0.26)
    pants = (0.22, 0.26, 0.32)
    skin = (0.84, 0.69, 0.56)
    hair = (0.20, 0.15, 0.11)
    shoe = (0.15, 0.15, 0.16)
    parts: List[Part] = [
        # Front stride leg (+Y left forward)
        (*box_mesh(0.14, 0.05, 0.0, 0.32, 0.14, 0.07), shoe),
        (*prism_mesh(10, 0.052, 0.40, (0.18, 0.095), 0.07), pants),
        (*prism_mesh(10, 0.064, 0.42, (0.09, 0.095), 0.44), pants),
        # Back stride leg (-Y right back)
        (*box_mesh(-0.28, -0.14, 0.0, -0.10, -0.05, 0.07), shoe),
        (*prism_mesh(10, 0.052, 0.40, (-0.18, -0.095), 0.07), pants),
        (*prism_mesh(10, 0.064, 0.42, (-0.09, -0.095), 0.44), pants),
        # Pelvis & torso
        (*box_mesh(-0.10, -0.16, 0.82, 0.10, 0.16, 0.96), pants),
        (*box_mesh(-0.11, -0.19, 0.96, 0.11, 0.19, 1.44), shirt),
        # Neck, head, hair
        (*prism_mesh(10, 0.045, 0.08, (0.0, 0.0), 1.44), skin),
        (*prism_mesh(12, 0.098, 0.19, (0.0, 0.0), 1.51), skin),
        (*prism_mesh(12, 0.102, 0.06, (-0.01, 0.0), 1.67), hair),
        # Swinging arms (right forward, left back)
        (*prism_mesh(8, 0.044, 0.28, (0.06, -0.235), 1.14), shirt),
        (*prism_mesh(8, 0.036, 0.26, (0.14, -0.235), 0.89), skin),
        (*prism_mesh(8, 0.044, 0.28, (-0.06, 0.235), 1.14), shirt),
        (*prism_mesh(8, 0.036, 0.26, (-0.12, 0.235), 0.89), skin),
    ]
    return _merge_parts(parts)


def make_human_seated() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seated office worker facing +X (seat hips around z=0.47m, feet at z=0)."""
    shirt = (0.28, 0.48, 0.40)
    pants = (0.19, 0.21, 0.25)
    skin = (0.86, 0.71, 0.59)
    hair = (0.16, 0.13, 0.11)
    shoe = (0.14, 0.14, 0.15)
    parts: List[Part] = []
    for sy in (-0.095, 0.095):
        # Feet & lower legs vertical in front (+X)
        parts.append((*box_mesh(0.24, sy - 0.045, 0.0, 0.42, sy + 0.045, 0.07), shoe))
        parts.append((*prism_mesh(10, 0.050, 0.42, (0.30, sy), 0.07), pants))
        # Horizontal thighs from hips to knees
        parts.append((*box_mesh(-0.08, sy - 0.065, 0.46, 0.34, sy + 0.065, 0.58), pants))
    # Hips & upright torso
    parts.append((*box_mesh(-0.14, -0.17, 0.46, 0.06, 0.17, 0.60), pants))
    parts.append((*box_mesh(-0.14, -0.185, 0.60, 0.06, 0.185, 1.03), shirt))
    # Neck, head, hair
    parts.append((*prism_mesh(10, 0.044, 0.07, (-0.03, 0.0), 1.03), skin))
    parts.append((*prism_mesh(12, 0.095, 0.185, (-0.02, 0.0), 1.09), skin))
    parts.append((*prism_mesh(12, 0.099, 0.055, (-0.03, 0.0), 1.245), hair))
    # Arms resting forward toward desk keyboard
    for sy in (-0.225, 0.225):
        parts.append((*prism_mesh(8, 0.042, 0.25, (-0.02, sy), 0.76), shirt))
        parts.append((*box_mesh(-0.02, sy - 0.036, 0.73, 0.28, sy + 0.036, 0.80), skin))
    return _merge_parts(parts)


def make_human_standing_a() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return make_human_standing(height=1.73, shirt_rgb=(0.25, 0.42, 0.64), pants_rgb=(0.20, 0.22, 0.26), holding_tablet=False)


def make_human_standing_b() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return make_human_standing(height=1.64, shirt_rgb=(0.56, 0.36, 0.52), pants_rgb=(0.24, 0.24, 0.27), holding_tablet=True)


def make_procedural_sofa() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offline fallback 2-seat lounge sofa."""
    fabric = (0.38, 0.44, 0.50)
    leg = (0.25, 0.20, 0.16)
    parts: List[Part] = []
    for sx in (-0.34, 0.34):
        for sy in (-0.76, 0.76):
            parts.append((*box_mesh(sx - 0.03, sy - 0.03, 0.0, sx + 0.03, sy + 0.03, 0.12), leg))
    parts.append((*box_mesh(-0.40, -0.82, 0.12, 0.40, 0.82, 0.42), fabric))
    parts.append((*box_mesh(-0.40, -0.82, 0.42, -0.18, 0.82, 0.82), fabric))
    for sy in (-1.0, 1.0):
        parts.append((*box_mesh(-0.40, sy * 0.74 - 0.08, 0.42, 0.40, sy * 0.74 + 0.08, 0.62), fabric))
    return _merge_parts(parts)


def make_procedural_bookshelf() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offline fallback open bookshelf with 5 shelves."""
    wood = (0.56, 0.42, 0.28)
    parts: List[Part] = [
        (*box_mesh(-0.18, -0.55, 0.0, 0.18, -0.51, 1.90), wood),
        (*box_mesh(-0.18, 0.51, 0.0, 0.18, 0.55, 1.90), wood),
        (*box_mesh(-0.18, -0.55, 0.0, -0.15, 0.55, 1.90), wood),
    ]
    for z in (0.04, 0.48, 0.92, 1.36, 1.86):
        parts.append((*box_mesh(-0.18, -0.51, z, 0.18, 0.51, z + 0.035), wood))
    return _merge_parts(parts)


PROCEDURAL_SPECS: List[Dict] = [
    {
        "asset_id": "proc_workstation_desk",
        "category": "desks",
        "subkind": "office_desk",
        "under_clearance_z": 0.68,
        "tags": ["office", "desk", "four_legs", "procedural"],
        "builder": make_workstation_desk,
    },
    {
        "asset_id": "proc_office_swivel_chair",
        "category": "chairs",
        "subkind": "swivel_chair",
        "tags": ["office", "swivel", "chair", "procedural"],
        "builder": make_office_swivel_chair,
    },
    {
        "asset_id": "proc_four_leg_chair",
        "category": "chairs",
        "subkind": "dining_chair",
        "tags": ["office", "dining", "four_legs", "procedural"],
        "builder": make_four_leg_chair,
    },
    {
        "asset_id": "proc_office_monitor",
        "category": "tabletop",
        "subkind": "monitor",
        "tags": ["desk", "computer", "monitor", "procedural"],
        "builder": make_office_monitor,
    },
    {
        "asset_id": "proc_coffee_mug",
        "category": "tabletop",
        "subkind": "mug",
        "tags": ["desk", "bar", "mug", "cup", "procedural"],
        "builder": make_coffee_mug,
    },
    {
        "asset_id": "proc_bar_bottle_set",
        "category": "tabletop",
        "subkind": "bar_bottle",
        "tags": ["bar", "desk", "bottle", "glass", "procedural"],
        "builder": make_bar_bottle_set,
    },
    {
        "asset_id": "proc_tall_floor_plant",
        "category": "decor",
        "subkind": "tall_plant",
        "tags": ["office", "lounge", "corridor", "plant", "procedural"],
        "builder": make_tall_floor_plant,
    },
    {
        "asset_id": "proc_office_trash_bin",
        "category": "decor",
        "subkind": "trash_bin",
        "tags": ["office", "bin", "procedural"],
        "builder": make_office_trash_bin,
    },
    {
        "asset_id": "proc_human_standing_a",
        "category": "people",
        "subkind": "standing",
        "tags": ["person", "standing", "corridor", "office", "lounge", "procedural"],
        "builder": make_human_standing_a,
    },
    {
        "asset_id": "proc_human_standing_b",
        "category": "people",
        "subkind": "standing",
        "tags": ["person", "standing", "bar", "lounge", "office", "procedural"],
        "builder": make_human_standing_b,
    },
    {
        "asset_id": "proc_human_walking",
        "category": "people",
        "subkind": "walking",
        "tags": ["person", "walking", "corridor", "procedural"],
        "builder": make_human_walking,
    },
    {
        "asset_id": "proc_human_seated",
        "category": "people",
        "subkind": "seated",
        "tags": ["person", "seated", "office", "meeting", "procedural"],
        "builder": make_human_seated,
    },
]

OFFLINE_EXTRA_SPECS: List[Dict] = [
    {
        "asset_id": "proc_fallback_sofa",
        "category": "sofas",
        "subkind": "sofa_2seat",
        "tags": ["lounge", "sofa", "procedural"],
        "builder": make_procedural_sofa,
    },
    {
        "asset_id": "proc_fallback_bookshelf",
        "category": "cabinets",
        "subkind": "bookshelf",
        "tags": ["office", "bookshelf", "procedural"],
        "builder": make_procedural_bookshelf,
    },
]

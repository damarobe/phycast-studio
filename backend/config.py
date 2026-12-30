"""Orchard configuration, species metadata, phenological GDD thresholds, and constants.

Matches the experimental mixed home orchard in Domeikava, Lithuania
(54.968 N, 23.924 E; 18m x 12m; 15 trees across 5 fruit species).
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import math


ORCHARD_META = {
    "name": "Domeikava Experimental Mixed Orchard",
    "location": "Domeikava, Lithuania",
    "latitude": 54.968,
    "longitude": 23.924,
    "climate_zone": "Köppen Dfb (Humid Continental)",
    "mean_annual_temp_c": 7.0,
    "width_m": 18.0,   # East-West (x: 0..18)
    "depth_m": 12.0,   # South-North (y: 0..12)
    "base_elevation_m": 68.5,  # EU-DEM v1.1 approximate elevation in Domeikava
    "slope_deg": 2.0,  # Gentle south-easterly slope (~2 deg)
    "slope_azimuth_deg": 135.0,  # SE
    "nwp_model": "LHMS HARMONIE-AROME (2.5 km -> 64x64 10x10 km)",
    "dem_source": "EU-DEM v1.1 (25 m)",
    "primary_sensor": {
        "name": "Bosch BME690 + SenseCAP S2100/S2110",
        "x": 9.0,
        "y": 6.0,
        "z_mast": 2.0,
        "packet_loss_pct": 8.2,
    },
    "reference_station": {
        "name": "SenseCAP S2120 8-in-1 Weather Station",
        "x": 14.66,  # ~8m NE of center (9 + 8*cos(45), 6 + 8*sin(45))
        "y": 11.66,
        "z_mast": 3.0,
    },
    "wetness_sensor": {
        "name": "Decagon LWS-1 Leaf Wetness Sensor",
        "x": 9.25,
        "y": 6.0,
        "z_mast": 1.6,
    },
}

SPECIES_LIST = ["Apple", "Pear", "Cherry", "Plum", "Apricot"]
SPECIES_TO_IDX = {s: i for i, s in enumerate(SPECIES_LIST)}

SPECIES_INFO: Dict[str, dict] = {
    "Apple": {
        "id": 0,
        "cultivars": ["Auksis", "Ligol"],
        "color": "#ef4444",
        "rgb": [0.94, 0.27, 0.27],
        "t_base_c": 4.5,
        "vpd_threshold_hpa": 18.5,
        "canopy_height_m": 3.4,
        "canopy_radius_m": 1.45,
        "count": 6,
    },
    "Pear": {
        "id": 1,
        "cultivars": ["Mramornaja"],
        "color": "#eab308",
        "rgb": [0.92, 0.70, 0.03],
        "t_base_c": 4.0,
        "vpd_threshold_hpa": 17.0,
        "canopy_height_m": 3.8,
        "canopy_radius_m": 1.30,
        "count": 3,
    },
    "Cherry": {
        "id": 2,
        "cultivars": ["Vytenu Geltonoji"],
        "color": "#ec4899",
        "rgb": [0.93, 0.28, 0.60],
        "t_base_c": 5.0,
        "vpd_threshold_hpa": 16.0,
        "canopy_height_m": 3.6,
        "canopy_radius_m": 1.35,
        "count": 2,
    },
    "Plum": {
        "id": 3,
        "cultivars": ["Stanley"],
        "color": "#a855f7",
        "rgb": [0.66, 0.33, 0.97],
        "t_base_c": 4.5,
        "vpd_threshold_hpa": 15.5,
        "canopy_height_m": 3.1,
        "canopy_radius_m": 1.25,
        "count": 2,
    },
    "Apricot": {
        "id": 4,
        "cultivars": ["Harcot"],
        "color": "#f97316",
        "rgb": [0.98, 0.45, 0.09],
        "t_base_c": 3.5,
        "vpd_threshold_hpa": 14.5,
        "canopy_height_m": 2.9,
        "canopy_radius_m": 1.20,
        "count": 2,
    },
}

PHENOPHASES = [
    "Dormant",
    "Silver Tip",
    "Green Tip",
    "Pink / White Bud",
    "Full Bloom",
    "Petal Fall",
    "Fruit Set",
]

# GDD upper boundaries and lethal frost temperatures (C, Proebsting & Mills 1978 style)
# Per species: list of (gdd_min, lethal_temp_c) for the 7 phenophases
PHENOLOGY_TABLE: Dict[str, List[Tuple[float, float]]] = {
    "Apple": [
        (0.0, -15.0),
        (45.0, -8.5),
        (95.0, -5.6),
        (160.0, -3.5),
        (225.0, -2.2),
        (295.0, -1.9),
        (370.0, -1.5),
    ],
    "Pear": [
        (0.0, -14.0),
        (40.0, -7.8),
        (88.0, -4.8),
        (148.0, -3.2),
        (210.0, -2.2),
        (280.0, -1.8),
        (355.0, -1.4),
    ],
    "Cherry": [
        (0.0, -13.5),
        (38.0, -7.2),
        (85.0, -4.5),
        (140.0, -2.8),
        (195.0, -2.0),
        (260.0, -1.6),
        (335.0, -1.2),
    ],
    "Plum": [
        (0.0, -13.0),
        (35.0, -6.8),
        (80.0, -4.2),
        (135.0, -2.6),
        (190.0, -1.9),
        (255.0, -1.5),
        (330.0, -1.2),
    ],
    "Apricot": [
        (0.0, -11.5),
        (25.0, -5.5),
        (60.0, -3.6),
        (105.0, -2.2),
        (150.0, -1.6),
        (210.0, -1.2),
        (280.0, -0.9),
    ],
}


@dataclass
class TreeSpec:
    id: int
    code: str
    species: str
    species_idx: int
    cultivar: str
    x: float
    y: float
    elevation_m: float
    slope_deg: float
    aspect_deg: float
    twi: float
    height_m: float
    canopy_radius_m: float
    is_central: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def compute_dem_features(x: float, y: float) -> Tuple[float, float, float, float]:
    """Compute realistic elevation, slope, aspect, and TWI for Domeikava orchard.

    Gentle ~2 deg south-easterly slope (higher NW, lower SE where cold air pools),
    plus subtle micro-topographic undulation.
    """
    slope_rad = math.radians(ORCHARD_META["slope_deg"])
    # SE direction unit vector: (+cos45, -sin45) -> elevation drops toward +x, -y
    dx = x - 9.0
    dy = y - 6.0
    se_proj = (dx * 0.7071 - dy * 0.7071)
    undulation = 0.08 * math.sin(0.35 * x) * math.cos(0.4 * y)
    elev = ORCHARD_META["base_elevation_m"] - se_proj * math.tan(slope_rad) + undulation

    # Local slope & aspect with micro-variation
    local_slope = max(0.4, ORCHARD_META["slope_deg"] + 0.35 * math.cos(0.35 * x))
    local_aspect = (135.0 + 12.0 * math.sin(0.25 * y)) % 360.0

    # Topographic Wetness Index: higher in low-lying SE depression
    twi = 6.2 + 0.22 * se_proj + 0.35 * math.cos(0.3 * y)
    return round(elev, 3), round(local_slope, 2), round(local_aspect, 1), round(twi, 2)


def build_orchard_trees() -> List[TreeSpec]:
    """Construct the 15-tree Domeikava orchard layout.

    - 6 Apple (west/central rows, including central tree near BME690 mast)
    - 3 Pear (north-central & central-west)
    - 2 Cherry (north-east)
    - 2 Plum (low-lying eastern zone where cold-air pooling occurs)
    - 2 Apricot (exposed southern/south-eastern edge)
    """
    raw_layout = [
        # (code, species, cultivar, x, y, height_scale, radius_scale, is_central)
        ("T01", "Apple",   "Auksis",           2.4,  9.6, 1.04, 1.05, False),
        ("T02", "Apple",   "Auksis",           2.6,  5.8, 0.98, 1.00, False),
        ("T03", "Apple",   "Ligol",            2.8,  2.3, 0.96, 0.95, False),
        ("T04", "Apple",   "Ligol",            6.2,  9.4, 1.05, 1.02, False),
        ("T05", "Apple",   "Auksis",           8.6,  6.1, 1.02, 1.04, True),   # Central tree co-located with LWS-1 & BME690
        ("T06", "Apple",   "Ligol",            6.4,  2.6, 0.95, 0.96, False),
        ("T07", "Pear",    "Mramornaja",      10.2,  9.8, 1.06, 1.00, False),
        ("T08", "Pear",    "Mramornaja",      12.4,  6.4, 1.00, 0.98, False),
        ("T09", "Pear",    "Mramornaja",       9.8,  2.4, 0.94, 0.95, False),
        ("T10", "Cherry",  "Vytenu Geltonoji",13.8,  9.7, 1.03, 1.02, False),
        ("T11", "Cherry",  "Vytenu Geltonoji",16.0,  9.2, 0.98, 0.96, False),
        ("T12", "Plum",    "Stanley",         15.4,  5.9, 0.97, 0.98, False),  # Low-lying eastern plum
        ("T13", "Plum",    "Stanley",         16.4,  3.1, 0.95, 0.94, False),  # Low-lying eastern plum (cold air pooling)
        ("T14", "Apricot", "Harcot",          13.2,  2.2, 0.96, 0.96, False),  # Exposed south-east apricot
        ("T15", "Apricot", "Harcot",          11.4,  4.4, 1.00, 1.00, False),
    ]
    trees: List[TreeSpec] = []
    for idx, (code, sp, cv, x, y, h_sc, r_sc, is_c) in enumerate(raw_layout):
        info = SPECIES_INFO[sp]
        elev, slope, aspect, twi = compute_dem_features(x, y)
        trees.append(
            TreeSpec(
                id=idx,
                code=code,
                species=sp,
                species_idx=info["id"],
                cultivar=cv,
                x=x,
                y=y,
                elevation_m=elev,
                slope_deg=slope,
                aspect_deg=aspect,
                twi=twi,
                height_m=round(info["canopy_height_m"] * h_sc, 2),
                canopy_radius_m=round(info["canopy_radius_m"] * r_sc, 2),
                is_central=is_c,
            )
        )
    return trees


ORCHARD_TREES: List[TreeSpec] = build_orchard_trees()

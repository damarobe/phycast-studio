"""NumPy & SciPy 3D geometric processing for the Domeikava orchard digital twin.

Generates:
- Procedural 3D recursive tree skeletons (trunks, scaffold limbs, secondary twigs)
- GPU-ready volumetric 3D canopy point clouds (~1,100 points/tree -> ~16,500 points)
- DEM terrain surface mesh (gentle 2 deg SE slope + northern shelterbelt)
- Dynamic wind-directed k-NN graph adjacency A_ij (Eq. 10-11) via SciPy cKDTree
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import math
import numpy as np
from scipy.spatial import cKDTree

from .config import ORCHARD_META, ORCHARD_TREES, SPECIES_INFO, compute_dem_features


def _generate_tree_skeleton_and_cloud(
    tree_id: int,
    base_x: float,
    base_y: float,
    base_z: float,
    height_m: float,
    radius_m: float,
    species: str,
    points_per_tree: int = 1050,
) -> Tuple[List[float], List[float], List[float], List[float], List[int]]:
    """Create procedural 3D skeleton segments and canopy point cloud for one tree.

    Returns:
      skel_verts: flat [x0,y0,z0, x1,y1,z1, ...] line segments (in WebGL coords: X=East, Y=Up, Z=South)
      skel_radii: flat [r0, r1, ...] branch thickness normalized [0..1]
      cloud_pos:  flat [x, y, z, ...] canopy point coordinates
      cloud_meta: flat [crown_height_norm, radial_norm, phase_seed, ...] for GPU wind sway & vertical thermal shading
      cloud_tree_ids: [tree_id, ...]
    """
    rng = np.random.default_rng(seed=1000 + tree_id * 37)

    # Coordinate convention for WebGL:
    # world_x = orchard_x - 9.0 (centered, -9..+9 m, East is +X)
    # world_y = relative elevation + height_above_ground (Up is +Y)
    # world_z = -(orchard_y - 6.0) (North is -Z, South is +Z)
    wx0 = base_x - 9.0
    wy0 = base_z
    wz0 = -(base_y - 6.0)

    skel_verts: List[float] = []
    skel_radii: List[float] = []
    branch_tips: List[np.ndarray] = []

    trunk_h = height_m * (0.34 if species in ("Apple", "Plum", "Apricot") else 0.39)

    def add_seg(p0: np.ndarray, p1: np.ndarray, thick: float) -> None:
        skel_verts.extend([
            round(float(p0[0]), 3), round(float(p0[1]), 3), round(float(p0[2]), 3),
            round(float(p1[0]), 3), round(float(p1[1]), 3), round(float(p1[2]), 3),
        ])
        skel_radii.extend([round(thick, 2), round(thick * 0.78, 2)])

    # Segmented trunk with slight organic bend
    p_cur = np.array([wx0, wy0, wz0], dtype=float)
    for step in range(3):
        frac = (step + 1) / 3.0
        jitter = rng.normal(0.0, 0.035, size=3)
        jitter[1] = 0.0
        p_next = np.array([wx0, wy0 + trunk_h * frac, wz0], dtype=float) + jitter * frac
        add_seg(p_cur, p_next, 1.0 - 0.15 * step)
        p_cur = p_next

    crown_base = p_cur.copy()

    # Recursive branching
    n_primary = 5 if species in ("Apple", "Cherry") else 4
    base_az = rng.uniform(0, 2 * math.pi)

    def grow_branch(origin: np.ndarray, direction: np.ndarray, length: float, depth: int, thick: float) -> None:
        end = origin + direction * length
        add_seg(origin, end, thick)
        if depth <= 1:
            branch_tips.append(end)
            # Also add midpoint for denser natural foliage clustering
            branch_tips.append(0.5 * (origin + end))
            return

        branch_tips.append(end)
        n_children = 3 if depth == 3 else 2
        for c in range(n_children):
            # Create orthogonal frame around direction
            d_norm = direction / (np.linalg.norm(direction) + 1e-8)
            up = np.array([0.0, 1.0, 0.0])
            if abs(np.dot(d_norm, up)) > 0.92:
                up = np.array([1.0, 0.0, 0.0])
            u_vec = np.cross(d_norm, up)
            u_vec /= (np.linalg.norm(u_vec) + 1e-8)
            v_vec = np.cross(d_norm, u_vec)

            az = (2.0 * math.pi * c / n_children) + rng.uniform(-0.45, 0.45)
            spread = rng.uniform(0.38, 0.68)
            child_dir = (
                d_norm * math.cos(spread)
                + (u_vec * math.cos(az) + v_vec * math.sin(az)) * math.sin(spread)
            )
            # Slight upward phototropism
            child_dir[1] += 0.18
            child_dir /= (np.linalg.norm(child_dir) + 1e-8)

            sub_origin = origin + direction * (length * rng.uniform(0.68, 1.0))
            grow_branch(
                sub_origin,
                child_dir,
                length * rng.uniform(0.60, 0.76),
                depth - 1,
                thick * 0.62,
            )

    # Central leader + primary scaffold limbs
    leader_dir = np.array([rng.uniform(-0.08, 0.08), 1.0, rng.uniform(-0.08, 0.08)])
    leader_dir /= np.linalg.norm(leader_dir)
    grow_branch(crown_base, leader_dir, (height_m - trunk_h) * 0.48, depth=3, thick=0.65)

    for b in range(n_primary):
        az = base_az + (2.0 * math.pi * b / n_primary) + rng.uniform(-0.22, 0.22)
        elev_ang = rng.uniform(0.45, 0.82) if species != "Pear" else rng.uniform(0.65, 0.95)
        b_dir = np.array([
            math.cos(az) * math.cos(elev_ang),
            math.sin(elev_ang),
            math.sin(az) * math.cos(elev_ang),
        ])
        b_dir /= np.linalg.norm(b_dir)
        b_len = radius_m * rng.uniform(0.55, 0.74)
        grow_branch(crown_base, b_dir, b_len, depth=3, thick=0.58)

    # Generate volumetric canopy point cloud clustered around branch tips
    tips_arr = np.array(branch_tips, dtype=float)
    n_tips = len(tips_arr)
    chosen_idx = rng.integers(0, n_tips, size=points_per_tree)
    centers = tips_arr[chosen_idx]

    # Volumetric spherical leaf clusters around branch tips
    u = rng.uniform(0.0, 1.0, size=points_per_tree)
    cos_theta = rng.uniform(-1.0, 1.0, size=points_per_tree)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
    phi = rng.uniform(0.0, 2.0 * math.pi, size=points_per_tree)
    rad = (u ** (1.0 / 3.0)) * (radius_m * 0.34)

    offsets = np.stack([
        rad * sin_theta * np.cos(phi),
        rad * cos_theta * 0.85,
        rad * sin_theta * np.sin(phi),
    ], axis=1)

    pts = centers + offsets
    # Clip points to remain above lower canopy clearance
    pts[:, 1] = np.maximum(pts[:, 1], wy0 + trunk_h * 0.65)

    # Normalized height & radial distance within crown for GPU shader gradients and sway
    y_min = wy0 + trunk_h * 0.65
    y_max = max(float(np.max(pts[:, 1])), wy0 + height_m)
    h_norm = np.clip((pts[:, 1] - y_min) / (y_max - y_min + 1e-6), 0.0, 1.0)
    r_horiz = np.sqrt((pts[:, 0] - wx0) ** 2 + (pts[:, 2] - wz0) ** 2)
    r_norm = np.clip(r_horiz / (radius_m * 1.25 + 1e-6), 0.0, 1.0)
    phase = rng.uniform(0.0, 6.283, size=points_per_tree)

    cloud_pos = np.round(pts, 3).reshape(-1).tolist()
    cloud_meta = np.round(np.stack([h_norm, r_norm, phase], axis=1), 3).reshape(-1).tolist()
    cloud_tree_ids = [tree_id] * points_per_tree

    return skel_verts, skel_radii, cloud_pos, cloud_meta, cloud_tree_ids


def build_orchard_3d_scene(points_per_tree: int = 1050) -> Dict[str, object]:
    """Generate complete WebGL-ready 3D orchard geometry payload."""
    base_elev = ORCHARD_META["base_elevation_m"]

    all_skel_verts: List[float] = []
    all_skel_radii: List[float] = []
    all_skel_tree_ids: List[int] = []

    all_cloud_pos: List[float] = []
    all_cloud_meta: List[float] = []
    all_cloud_tree_ids: List[int] = []

    tree_anchors: List[dict] = []

    for tree in ORCHARD_TREES:
        rel_z = tree.elevation_m - base_elev
        sv, sr, cp, cm, ct = _generate_tree_skeleton_and_cloud(
            tree_id=tree.id,
            base_x=tree.x,
            base_y=tree.y,
            base_z=rel_z,
            height_m=tree.height_m,
            radius_m=tree.canopy_radius_m,
            species=tree.species,
            points_per_tree=points_per_tree,
        )
        n_skel_verts = len(sv) // 3
        all_skel_verts.extend(sv)
        all_skel_radii.extend(sr)
        all_skel_tree_ids.extend([tree.id] * n_skel_verts)

        all_cloud_pos.extend(cp)
        all_cloud_meta.extend(cm)
        all_cloud_tree_ids.extend(ct)

        tree_anchors.append({
            "id": tree.id,
            "code": tree.code,
            "species": tree.species,
            "cultivar": tree.cultivar,
            "species_color": SPECIES_INFO[tree.species]["rgb"],
            "species_hex": SPECIES_INFO[tree.species]["color"],
            "orchard_xy": [tree.x, tree.y],
            "world_pos": [round(tree.x - 9.0, 3), round(rel_z, 3), round(-(tree.y - 6.0), 3)],
            "canopy_center": [
                round(tree.x - 9.0, 3),
                round(rel_z + tree.height_m * 0.62, 3),
                round(-(tree.y - 6.0), 3),
            ],
            "height_m": tree.height_m,
            "canopy_radius_m": tree.canopy_radius_m,
            "elevation_m": tree.elevation_m,
            "twi": tree.twi,
            "is_central": tree.is_central,
        })

    # Build DEM terrain grid lines (19 x 13 vertices covering 18m x 12m)
    nx, ny = 19, 13
    xs = np.linspace(0.0, 18.0, nx)
    ys = np.linspace(0.0, 12.0, ny)
    grid_pts = np.zeros((nx, ny, 3), dtype=float)
    for i, xv in enumerate(xs):
        for j, yv in enumerate(ys):
            elev, _, _, _ = compute_dem_features(float(xv), float(yv))
            grid_pts[i, j] = [xv - 9.0, elev - base_elev, -(yv - 6.0)]

    terrain_lines: List[float] = []
    for i in range(nx):
        for j in range(ny - 1):
            terrain_lines.extend(np.round(grid_pts[i, j], 3).tolist())
            terrain_lines.extend(np.round(grid_pts[i, j + 1], 3).tolist())
    for j in range(ny):
        for i in range(nx - 1):
            terrain_lines.extend(np.round(grid_pts[i, j], 3).tolist())
            terrain_lines.extend(np.round(grid_pts[i + 1, j], 3).tolist())

    # Sensors in 3D world space
    sensors = {}
    for key in ("primary_sensor", "reference_station", "wetness_sensor"):
        s = ORCHARD_META[key]
        elev, _, _, _ = compute_dem_features(s["x"], s["y"])
        rel_y = elev - base_elev
        sensors[key] = {
            "name": s["name"],
            "base_pos": [round(s["x"] - 9.0, 3), round(rel_y, 3), round(-(s["y"] - 6.0), 3)],
            "top_pos": [round(s["x"] - 9.0, 3), round(rel_y + s["z_mast"], 3), round(-(s["y"] - 6.0), 3)],
        }

    # Northern deciduous shelterbelt point cloud (along y = 12.6 m -> world_z = -6.6)
    rng_sb = np.random.default_rng(777)
    sb_count = 1600
    sb_x = rng_sb.uniform(-9.4, 9.4, size=sb_count)
    sb_y_orch = rng_sb.uniform(12.2, 13.5, size=sb_count)
    sb_z = -(sb_y_orch - 6.0)
    sb_elev = np.array([compute_dem_features(float(xv + 9.0), float(yv))[0] - base_elev for xv, yv in zip(sb_x, sb_y_orch)])
    sb_h = rng_sb.uniform(0.6, 4.3, size=sb_count)
    shelterbelt_pos = np.round(np.stack([sb_x, sb_elev + sb_h, sb_z], axis=1), 3).reshape(-1).tolist()

    return {
        "meta": ORCHARD_META,
        "trees": tree_anchors,
        "sensors": sensors,
        "terrain_lines": terrain_lines,
        "shelterbelt_points": shelterbelt_pos,
        "skeleton": {
            "vertices": all_skel_verts,
            "radii": all_skel_radii,
            "tree_ids": all_skel_tree_ids,
            "segment_count": len(all_skel_verts) // 6,
        },
        "point_cloud": {
            "positions": all_cloud_pos,
            "meta": all_cloud_meta,
            "tree_ids": all_cloud_tree_ids,
            "point_count": len(all_cloud_tree_ids),
        },
    }


def compute_wind_directed_adjacency(
    wind_u: np.ndarray | float,
    wind_v: np.ndarray | float,
    k_neighbors: int = 4,
    sigma_m: float = 5.5,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, List[dict]]:
    """Compute wind-directed orchard graph adjacency matrix A_ij (Eq. 10-11).

    Message flows j -> i when j is UPWIND of i:
      WindAlign_{j->i} = max(0, ((p_i - p_j) . w_bar_ij) / (||p_i - p_j|| ||w_bar_ij|| + eps))
      A_ij = exp(-||p_i - p_j||^2 / (2 sigma^2)) * WindAlign_{j->i}
    Self-loops are included with weight 1.0 to guarantee non-empty neighborhoods.
    """
    n = len(ORCHARD_TREES)
    coords = np.array([[t.x, t.y] for t in ORCHARD_TREES], dtype=float)
    tree = cKDTree(coords)
    _, knn_indices = tree.query(coords, k=min(k_neighbors + 1, n))

    u_arr = np.full(n, float(wind_u)) if np.ndim(wind_u) == 0 else np.asarray(wind_u, dtype=float)
    v_arr = np.full(n, float(wind_v)) if np.ndim(wind_v) == 0 else np.asarray(wind_v, dtype=float)
    w_vec = np.stack([u_arr, v_arr], axis=1)

    A = np.eye(n, dtype=float)
    edges: List[dict] = []

    for i in range(n):
        for j in knn_indices[i]:
            j = int(j)
            if j == i:
                continue
            disp = coords[i] - coords[j]  # vector from upwind j to target i
            dist = float(np.linalg.norm(disp))
            w_bar = 0.5 * (w_vec[i] + w_vec[j])
            w_mag = float(np.linalg.norm(w_bar))
            align = max(0.0, float(np.dot(disp, w_bar)) / (dist * w_mag + eps))
            spatial = math.exp(-(dist ** 2) / (2.0 * sigma_m ** 2))
            weight = spatial * align
            A[i, j] = weight
            if weight > 0.04:
                edges.append({
                    "source": j,
                    "target": i,
                    "weight": round(weight, 4),
                    "wind_align": round(align, 4),
                    "distance_m": round(dist, 2),
                })

    return A, edges

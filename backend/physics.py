"""Thermodynamic, agronomic, and microclimate physics equations for PhyCAST.

Implements:
- Magnus dew-point and VPD formulation (Alduchov & Eskridge, 1996: a=17.625, b=243.04 C)
- Hydrostatic barometric pressure equation (g=9.81 m/s^2, R_d=287.05 J/(kg K))
- Physics-informed FNO regularization terms (Eq. 7-8)
- Species-specific Growing Degree Days (GDD), phenophase mapping, and lethal frost thresholds
- Mills table apple scab infection risk curve
- Vertical canopy temperature and humidity profiles (Sunny vs Cloudy diurnal regimes)
"""

from __future__ import annotations
from typing import Dict, Tuple, Union
import numpy as np
from scipy.special import expit

from .config import PHENOPHASES, PHENOLOGY_TABLE, SPECIES_INFO

# Physical constants
MAGNUS_A = 17.625
MAGNUS_B = 243.04
GRAVITY_G = 9.81
R_DRY_AIR = 287.05

ArrayLike = Union[float, np.ndarray]


def saturation_vapor_pressure(temp_c: ArrayLike) -> ArrayLike:
    """Saturation vapor pressure e_s(T) in hPa (Alduchov & Eskridge)."""
    return 6.1094 * np.exp((MAGNUS_A * temp_c) / (MAGNUS_B + temp_c))


def compute_dew_point(temp_c: ArrayLike, rh_pct: ArrayLike) -> ArrayLike:
    """Compute dew point temperature T_d (deg C) via Magnus formula."""
    rh_safe = np.clip(rh_pct, 1e-3, 100.0)
    gamma = np.log(rh_safe / 100.0) + (MAGNUS_A * temp_c) / (MAGNUS_B + temp_c)
    return (MAGNUS_B * gamma) / (MAGNUS_A - gamma)


def compute_vpd(temp_c: ArrayLike, rh_pct: ArrayLike) -> ArrayLike:
    """Compute Vapour Pressure Deficit (hPa)."""
    rh_safe = np.clip(rh_pct, 0.0, 100.0)
    es = saturation_vapor_pressure(temp_c)
    return es * (1.0 - rh_safe / 100.0)


def compute_hydrostatic_pressure(
    mslp_hpa: ArrayLike, elevation_m: ArrayLike, temp_c: ArrayLike
) -> ArrayLike:
    """Compute hydrostatic surface pressure P_hyd (hPa) at elevation z_i (Eq. 8)."""
    temp_k = np.clip(temp_c + 273.15, 200.0, 340.0)
    return mslp_hpa * np.exp(-(GRAVITY_G * elevation_m) / (R_DRY_AIR * temp_k))


def evaluate_physics_penalties(
    t_hat: np.ndarray,
    rh_hat: np.ndarray,
    p_hat: np.ndarray,
    td_nwp: np.ndarray,
    mslp_nwp: np.ndarray,
    elevation_m: np.ndarray,
    delta_d: float = 0.8,
    lambda1: float = 1.0,
    lambda2: float = 0.5,
    lambda3: float = 0.25,
) -> Dict[str, float]:
    """Evaluate the three thermodynamic penalty terms of L_phys (Eq. 7)."""
    td_hat = compute_dew_point(t_hat, rh_hat)
    p_hyd = compute_hydrostatic_pressure(mslp_nwp, elevation_m, t_hat)

    term1 = float(np.mean(np.maximum(0.0, td_hat - t_hat) ** 2))
    term2 = float(np.mean(np.maximum(0.0, td_hat - td_nwp - delta_d) ** 2))
    term3 = float(np.mean((p_hat - p_hyd) ** 2))
    total = lambda1 * term1 + lambda2 * term2 + lambda3 * term3
    return {
        "td_hat_mean": float(np.mean(td_hat)),
        "p_hyd_mean": float(np.mean(p_hyd)),
        "term1_supersaturation": round(term1, 6),
        "term2_dewpoint_excess": round(term2, 6),
        "term3_hydrostatic": round(term3, 6),
        "total_l_phys": round(total, 6),
    }


def get_phenophase(species: str, gdd: float) -> Tuple[int, str, float]:
    """Map species and cumulative GDD to (phenophase_idx, label, lethal_frost_temp_c)."""
    table = PHENOLOGY_TABLE[species]
    idx = 0
    for i, (gdd_min, _) in enumerate(table):
        if gdd >= gdd_min:
            idx = i
    return idx, PHENOPHASES[idx], table[idx][1]


def mills_required_wetness_hours(temp_c: ArrayLike) -> ArrayLike:
    """Approximate Mills (1944) / MacHardy & Gadoury (1989) wetness hours required for
    primary apple scab (Venturia inaequalis) infection as a smooth function of T (C).

    Minimum (~9 h) near 17-22 C; rises sharply below 8 C or above 26 C.
    """
    t = np.asarray(temp_c, dtype=float)
    # Smooth empirical fit to revised Mills table (hours needed for light infection)
    # Optimal around 18.5 C (~8.5-9h), 10 C (~14h), 6 C (~25h), 26 C (~15h)
    req = 8.6 + 0.068 * (t - 18.5) ** 2 + 12.0 * expit(-(t - 5.5) * 0.9) + 10.0 * expit((t - 26.5) * 1.1)
    return np.clip(req, 8.5, 48.0)


def compute_mills_scab_score(wetness_hours: ArrayLike, temp_c: ArrayLike) -> ArrayLike:
    """Continuous scab risk score on [0, 24] h scale modulated by Mills thermal suitability."""
    req = mills_required_wetness_hours(temp_c)
    thermal_factor = np.clip(9.0 / req, 0.05, 1.15)
    return np.clip(wetness_hours * thermal_factor, 0.0, 24.0)


def simulate_bme690_gas_resistance(
    temp_c: ArrayLike,
    rh_pct: ArrayLike,
    pressure_hpa: ArrayLike,
    wind_speed: ArrayLike,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Physically realistic nonlinear metal-oxide BME690 raw gas resistance (Ohms).

    Captures boundary-layer atmospheric coupling (humidity-temperature-pressure-mixing)
    without specious VOC attribution, matching Sec. 3.2 & 3.5.
    """
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(rh_pct, dtype=float)
    p = np.asarray(pressure_hpa, dtype=float)
    ws = np.asarray(wind_speed, dtype=float)

    # Log10(R_gas) typically ranges ~4.2 to 5.8 (15 kOhm to 600 kOhm)
    # High humidity lowers MOx surface resistance; cold stagnant inversion raises/modulates it
    log_r = (
        5.15
        - 0.0115 * (rh - 60.0)
        - 0.014 * (t - 10.0)
        + 0.0045 * (p - 1013.25)
        + 0.045 * np.log1p(ws)
        - 0.00018 * (rh - 60.0) * (t - 10.0)
    )
    if rng is not None:
        log_r = log_r + rng.normal(0.0, 0.045, size=np.shape(log_r))
    log_r = np.clip(log_r, 3.2, 6.5)
    return np.power(10.0, log_r)


def generate_vertical_microclimate_contours(
    weather_regime: str = "sunny",
    time_of_day: str = "midday",
) -> Dict[str, object]:
    """Generate 2D vertical canopy temperature (C) and relative humidity (%) contours
    across orchard span (0..18 m) and height (0..4.0 m) replicating Figs. 9 & 10.

    Sunny conditions produce pronounced vertical thermal stratification (>10-15 C
    gradient at midday/afternoon) and drier near-ground / exposed regions.
    Cloudy conditions produce lower temperatures and weaker, homogenized gradients.
    """
    x = np.linspace(0.0, 18.0, 46)
    z = np.linspace(0.0, 4.0, 28)
    X, Z = np.meshgrid(x, z)

    # Canopy density profile across orchard span (3 dense tree clusters along x)
    canopy_mask = (
        np.exp(-((X - 3.2) ** 2) / 5.5)
        + 1.15 * np.exp(-((X - 9.0) ** 2) / 7.5)
        + 0.9 * np.exp(-((X - 14.8) ** 2) / 5.0)
    )
    canopy_vert = np.exp(-((Z - 2.1) ** 2) / 1.45)
    canopy = canopy_mask * canopy_vert

    regime = weather_regime.lower()
    slot = time_of_day.lower()

    if regime == "sunny":
        profiles = {
            "morning":   {"t_base": 12.2, "t_grad": 4.8,  "t_canopy": -1.4, "rh_base": 83.0, "rh_grad": -9.5,  "rh_canopy": 5.5},
            "midday":    {"t_base": 21.8, "t_grad": 12.4, "t_canopy": -3.1, "rh_base": 46.0, "rh_grad": 11.0,  "rh_canopy": 12.5},
            "afternoon": {"t_base": 23.4, "t_grad": 11.6, "t_canopy": -2.6, "rh_base": 44.0, "rh_grad": 10.0,  "rh_canopy": 11.0},
            "evening":   {"t_base": 16.5, "t_grad": 5.2,  "t_canopy": -1.2, "rh_base": 68.0, "rh_grad": -6.0,  "rh_canopy": 6.5},
        }
    else:
        profiles = {
            "morning":   {"t_base": 11.4, "t_grad": 1.4,  "t_canopy": -0.5, "rh_base": 88.0, "rh_grad": -2.5,  "rh_canopy": 2.5},
            "midday":    {"t_base": 15.8, "t_grad": 2.6,  "t_canopy": -0.8, "rh_base": 79.0, "rh_grad": 2.0,   "rh_canopy": 3.5},
            "afternoon": {"t_base": 16.4, "t_grad": 2.3,  "t_canopy": -0.7, "rh_base": 78.0, "rh_grad": 1.8,   "rh_canopy": 3.2},
            "evening":   {"t_base": 13.6, "t_grad": 1.3,  "t_canopy": -0.4, "rh_base": 85.0, "rh_grad": -1.8,  "rh_canopy": 2.2},
        }

    p = profiles.get(slot, profiles["midday"])
    z_norm = Z / 4.0
    # Slight SE slope cooling effect near eastern low ground (x -> 18)
    slope_cool = -0.09 * (X - 9.0) * (1.0 - z_norm)

    temp = (
        p["t_base"]
        + p["t_grad"] * (z_norm ** 1.15)
        + p["t_canopy"] * canopy
        + slope_cool
        + 0.45 * np.sin(0.45 * X) * np.cos(0.9 * Z)
    )
    rh = (
        p["rh_base"]
        + p["rh_grad"] * (z_norm ** 0.9)
        + p["rh_canopy"] * canopy
        + 0.35 * (X - 9.0) * (1.0 - z_norm)
        - 1.2 * np.sin(0.4 * X) * np.sin(0.7 * Z)
    )
    rh = np.clip(rh, 28.0, 99.0)

    return {
        "weather_regime": regime,
        "time_of_day": slot,
        "x_m": np.round(x, 2).tolist(),
        "z_m": np.round(z, 2).tolist(),
        "temperature_c": np.round(temp, 2).tolist(),
        "relative_humidity_pct": np.round(rh, 2).tolist(),
        "temp_span_c": round(float(np.max(temp) - np.min(temp)), 2),
        "rh_span_pct": round(float(np.max(rh) - np.min(rh)), 2),
    }

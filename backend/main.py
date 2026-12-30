"""FastAPI REST API and static frontend server for PhyCAST Interactive Studio."""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ORCHARD_META, ORCHARD_TREES, PHENOPHASES, SPECIES_INFO
from .geometry import build_orchard_3d_scene
from .physics import (
    compute_dew_point,
    compute_hydrostatic_pressure,
    compute_mills_scab_score,
    compute_vpd,
    evaluate_physics_penalties,
    generate_vertical_microclimate_contours,
    mills_required_wetness_hours,
    saturation_vapor_pressure,
    simulate_bme690_gas_resistance,
)
from .simulator import (
    compute_gmm_distribution_curve,
    compute_sensitivity_profiles,
    simulate_96h_forecast,
)
from .study_data import get_study_replication_payload
from .trainer import TRAINING_MANAGER


ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="PhyCAST Interactive Microclimate Studio",
    description=(
        "Physics-Aware Cross-Species Adaptive Spatiotemporal Transformer (PhyCAST) "
        "simulation, 3D WebGL orchard digital twin, PyTorch training lab, and study replication API."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache heavy 3D orchard procedural geometry once at startup
_CACHED_GEOMETRY: Optional[dict] = None


def _get_geometry() -> dict:
    global _CACHED_GEOMETRY
    if _CACHED_GEOMETRY is None:
        _CACHED_GEOMETRY = build_orchard_3d_scene(points_per_tree=1050)
    return _CACHED_GEOMETRY


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------

class ForecastRequest(BaseModel):
    scenario_id: str = Field(default="nov_radiative_frost")
    step_hours: int = Field(default=3, ge=1, le=12)
    base_temp_c: Optional[float] = None
    base_rh_pct: Optional[float] = None
    base_pressure_hpa: Optional[float] = None
    wind_speed_ms: Optional[float] = None
    wind_dir_deg: Optional[float] = None
    cloud_cover: Optional[float] = None
    gdd_offset: Optional[float] = None
    wetness_base_h: Optional[float] = None


class GMMCurveRequest(BaseModel):
    weights: List[float]
    means: List[float]
    stds: List[float]


class ThermoRequest(BaseModel):
    temp_c: float = Field(default=14.0, ge=-30.0, le=45.0)
    rh_pct: float = Field(default=84.0, ge=5.0, le=100.0)
    mslp_hpa: float = Field(default=1015.0, ge=950.0, le=1055.0)
    elevation_m: float = Field(default=68.5, ge=0.0, le=2000.0)
    wind_speed_ms: float = Field(default=2.2, ge=0.0, le=25.0)
    wetness_hours: float = Field(default=10.5, ge=0.0, le=24.0)
    nwp_td_c: float = Field(default=10.5, ge=-35.0, le=35.0)
    p_hat_offset_hpa: float = Field(default=0.35, ge=-10.0, le=10.0)


class TrainRequest(BaseModel):
    model_type: str = Field(default="phycast", pattern="^(phycast|lstm_mlp)$")
    epochs_stage1: int = Field(default=18, ge=3, le=80)
    epochs_stage2: int = Field(default=15, ge=3, le=80)
    epochs_stage3: int = Field(default=22, ge=5, le=100)
    learning_rate: float = Field(default=0.0025, gt=1e-5, le=0.05)
    d_model: int = Field(default=48, ge=16, le=128)
    mask_ratio: float = Field(default=0.25, ge=0.05, le=0.6)
    alpha_phys: float = Field(default=0.4, ge=0.0, le=3.0)
    beta_adv: float = Field(default=0.2, ge=0.0, le=2.0)
    gamma_aux: float = Field(default=0.15, ge=0.0, le=2.0)
    eta_max: float = Field(default=0.5, ge=0.0, le=2.0)
    use_mssm: bool = True
    use_physics: bool = True
    use_graph: bool = True
    use_adaln: bool = True
    use_adv: bool = True
    seed: int = 42


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "PhyCAST Studio",
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(TRAINING_MANAGER.device),
        "orchard_trees": len(ORCHARD_TREES),
    }


@app.get("/api/orchard/geometry")
def get_orchard_geometry() -> dict:
    return _get_geometry()


@app.get("/api/orchard/meta")
def get_orchard_meta() -> dict:
    return {
        "meta": ORCHARD_META,
        "species": SPECIES_INFO,
        "phenophases": PHENOPHASES,
        "trees": [t.to_dict() for t in ORCHARD_TREES],
    }


@app.post("/api/simulate/forecast")
def run_forecast_simulation(req: ForecastRequest) -> dict:
    overrides = {
        k: v
        for k, v in req.model_dump().items()
        if k not in ("scenario_id", "step_hours") and v is not None
    }
    return simulate_96h_forecast(
        scenario_id=req.scenario_id,
        overrides=overrides,
        step_hours=req.step_hours,
    )


@app.post("/api/simulate/gmm")
def run_gmm_curve(req: GMMCurveRequest) -> dict:
    return compute_gmm_distribution_curve(req.weights, req.means, req.stds)


@app.get("/api/study/replication")
def get_study_replication() -> dict:
    return get_study_replication_payload()


@app.get("/api/physics/sensitivity")
def get_sensitivity() -> dict:
    return compute_sensitivity_profiles()


@app.get("/api/physics/vertical")
def get_vertical_contours(
    regime: str = Query(default="sunny", pattern="^(sunny|cloudy)$"),
    time_of_day: str = Query(default="midday", pattern="^(morning|midday|afternoon|evening)$"),
) -> dict:
    return generate_vertical_microclimate_contours(weather_regime=regime, time_of_day=time_of_day)


@app.post("/api/physics/thermodynamics")
def evaluate_thermodynamics(req: ThermoRequest) -> dict:
    td = float(compute_dew_point(req.temp_c, req.rh_pct))
    es = float(saturation_vapor_pressure(req.temp_c))
    vpd = float(compute_vpd(req.temp_c, req.rh_pct))
    p_hyd = float(compute_hydrostatic_pressure(req.mslp_hpa, req.elevation_m, req.temp_c))
    p_hat = p_hyd + req.p_hat_offset_hpa
    rgas = float(simulate_bme690_gas_resistance(req.temp_c, req.rh_pct, p_hyd, req.wind_speed_ms))
    mills_req = float(mills_required_wetness_hours(req.temp_c))
    mills_score = float(compute_mills_scab_score(req.wetness_hours, req.temp_c))

    penalties = evaluate_physics_penalties(
        t_hat=np.array([req.temp_c]),
        rh_hat=np.array([req.rh_pct]),
        p_hat=np.array([p_hat]),
        td_nwp=np.array([req.nwp_td_c]),
        mslp_nwp=np.array([req.mslp_hpa]),
        elevation_m=np.array([req.elevation_m]),
    )
    return {
        "dew_point_c": round(td, 2),
        "saturation_vp_hpa": round(es, 2),
        "vpd_hpa": round(vpd, 2),
        "hydrostatic_p_hpa": round(p_hyd, 2),
        "simulated_p_hat_hpa": round(p_hat, 2),
        "bme690_rgas_ohm": round(rgas, 1),
        "bme690_log10_rgas": round(float(np.log10(rgas)), 3),
        "mills_required_wetness_h": round(mills_req, 2),
        "mills_scab_score_h": round(mills_score, 2),
        "scab_infection_triggered": bool(req.wetness_hours >= mills_req and req.temp_c > 10.0),
        "physics_penalties": penalties,
    }


@app.post("/api/train/start")
def start_training_job(req: TrainRequest) -> dict:
    return TRAINING_MANAGER.start_training(req.model_dump(), blocking=False)


@app.get("/api/train/status")
def get_training_status() -> dict:
    return TRAINING_MANAGER.get_state()


# ---------------------------------------------------------------------------
# Static Frontend Mounting
# ---------------------------------------------------------------------------

if (FRONTEND_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
if (FRONTEND_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))

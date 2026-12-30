"""Interactive 3-Stage PyTorch Training Engine for PhyCAST & LSTM+MLP Baseline.

Runs real PyTorch optimization on CPU or CUDA:
  Stage 1: MSSM Self-Supervised Pretraining (L_MSSM, masked MAE)
  Stage 2: FNO Physics-Informed Pretraining (L_aux + alpha * L_phys)
  Stage 3: End-to-End Fine-Tuning with GRL Domain Adaptation (L_task + alpha*L_phys + beta*L_adv + gamma*L_aux)

Tracks live training state, per-epoch loss curves, GRL schedule, MSSM reconstructions,
and computes post-training proper scoring rules (BSS, CRPSS, AUC-ROC, ECE, latency).
"""

from __future__ import annotations
import threading
import time
from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn.functional as F

from .config import ORCHARD_TREES
from .metrics import (
    auc_roc,
    brier_score,
    brier_skill_score,
    expected_calibration_error,
    gmm_crps,
)
from .models import (
    LSTMMLPBaseline,
    PhyCASTModel,
    PhysicsInformedFNO2d,
    count_parameters,
    gmm_nll_loss,
    grl_schedule,
)
from .simulator import generate_training_tensors


CENTRAL_TREE_IDX = next((t.id for t in ORCHARD_TREES if t.is_central), 4)


class TrainingManager:
    """Thread-safe manager for interactive browser-triggered PyTorch training jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status: str = "idle"  # idle | running | completed | error
        self.model_type: str = "phycast"
        self.stage: str = "Ready"
        self.progress_pct: float = 0.0
        self.error_message: Optional[str] = None
        self.config: Dict[str, Any] = {}
        self.history: Dict[str, list] = {
            "stage1_epoch": [],
            "stage1_mssm_loss": [],
            "stage2_epoch": [],
            "stage2_fno_recon": [],
            "stage2_phys_loss": [],
            "stage3_epoch": [],
            "stage3_task_loss": [],
            "stage3_phys_loss": [],
            "stage3_adv_loss": [],
            "stage3_total_loss": [],
            "stage3_grl_eta": [],
        }
        self.metrics: Optional[Dict[str, Any]] = None
        self.mssm_sample: Optional[Dict[str, Any]] = None
        self.trained_phycast: Optional[PhyCASTModel] = None
        self.trained_lstm: Optional[LSTMMLPBaseline] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "status": self.status,
                "model_type": self.model_type,
                "stage": self.stage,
                "progress_pct": round(self.progress_pct, 1),
                "device": str(self.device),
                "error_message": self.error_message,
                "config": self.config,
                "history": {k: list(v) for k, v in self.history.items()},
                "metrics": self.metrics,
                "mssm_sample": self.mssm_sample,
            }

    def start_training(self, params: Dict[str, Any], blocking: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self.status == "running":
                return {"accepted": False, "message": "A training job is already running."}
            self.status = "running"
            self.error_message = None
            self.progress_pct = 0.0
            self.model_type = params.get("model_type", "phycast")
            self.config = dict(params)
            for k in self.history:
                self.history[k] = []
            self.metrics = None
            self.mssm_sample = None

        if blocking:
            self._run_job(params)
            return {"accepted": True, "state": self.get_state()}

        t = threading.Thread(target=self._run_job, args=(params,), daemon=True)
        t.start()
        return {"accepted": True, "message": f"Started {self.model_type} PyTorch training on {self.device}."}

    def _run_job(self, params: Dict[str, Any]) -> None:
        try:
            torch.manual_seed(int(params.get("seed", 42)))
            model_type = params.get("model_type", "phycast")
            epochs_s1 = int(params.get("epochs_stage1", 18))
            epochs_s2 = int(params.get("epochs_stage2", 15))
            epochs_s3 = int(params.get("epochs_stage3", 22))
            lr = float(params.get("learning_rate", 2.5e-3))
            d_model = int(params.get("d_model", 48))
            mask_ratio = float(params.get("mask_ratio", 0.25))
            alpha_phys = float(params.get("alpha_phys", 0.4))
            beta_adv = float(params.get("beta_adv", 0.2))
            gamma_aux = float(params.get("gamma_aux", 0.15))
            eta_max = float(params.get("eta_max", 0.5))
            use_mssm = bool(params.get("use_mssm", True))
            use_physics = bool(params.get("use_physics", True))
            use_graph = bool(params.get("use_graph", True))
            use_adaln = bool(params.get("use_adaln", True))
            use_adv = bool(params.get("use_adv", True))

            # Generate synthetic train/test split (strict temporal/sample separation)
            raw = generate_training_tensors(n_samples=112, hist_len=12, forecast_steps=4, grid_size=16, seed=42)
            n_train = 80
            dev = self.device

            def to_t(arr, dtype=torch.float32):
                return torch.tensor(arr, dtype=dtype, device=dev)

            tr_sensor = to_t(raw["sensor_hist"][:n_train])
            te_sensor = to_t(raw["sensor_hist"][n_train:])
            tr_grid = to_t(raw["nwp_grid"][:n_train])
            te_grid = to_t(raw["nwp_grid"][n_train:])
            tr_base = to_t(raw["base_nwp"][:n_train])
            te_base = to_t(raw["base_nwp"][n_train:])
            tr_target_m = to_t(raw["target_micro"][:n_train])
            tr_td_nwp = to_t(raw["td_nwp"][:n_train])
            tr_mslp = to_t(raw["mslp_nwp"][:n_train])
            tr_pheno = to_t(raw["pheno_ids"][:n_train], torch.long)
            te_pheno = to_t(raw["pheno_ids"][n_train:], torch.long)
            tr_adj = to_t(raw["adjs"][:n_train])
            te_adj = to_t(raw["adjs"][n_train:])

            tr_yf = to_t(raw["y_frost"][:n_train])
            te_yf = to_t(raw["y_frost"][n_train:])
            tr_yw = to_t(raw["y_water"][:n_train])
            te_yw = to_t(raw["y_water"][n_train:])
            tr_ys = to_t(raw["y_scab"][:n_train])
            te_ys = to_t(raw["y_scab"][n_train:])

            coords = to_t(raw["tree_coords_norm"]).unsqueeze(0)
            dem = to_t(raw["dem_features"]).unsqueeze(0)
            sp_ids = to_t(raw["species_ids"], torch.long).unsqueeze(0)
            elevs = to_t(raw["elevs"]).unsqueeze(0).unsqueeze(-1)  # (1, N, 1)

            t_start = time.perf_counter()

            if model_type == "lstm_mlp":
                model = LSTMMLPBaseline(hidden_dim=d_model).to(dev)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                total_steps = max(1, epochs_s3)
                for ep in range(1, epochs_s3 + 1):
                    model.train()
                    opt.zero_grad()
                    out = model(tr_sensor, tr_base)
                    l_frost = F.binary_cross_entropy_with_logits(out["frost_logits"], tr_yf)
                    l_water = F.binary_cross_entropy_with_logits(out["water_logits"], tr_yw)
                    l_scab = gmm_nll_loss(
                        tr_ys[:, CENTRAL_TREE_IDX, :],
                        out["scab_pi"][:, CENTRAL_TREE_IDX, :, :],
                        out["scab_mu"][:, CENTRAL_TREE_IDX, :, :],
                        out["scab_sigma"][:, CENTRAL_TREE_IDX, :, :],
                    )
                    loss = l_frost + l_water + 0.35 * l_scab
                    loss.backward()
                    opt.step()
                    with self._lock:
                        self.stage = f"Training LSTM+MLP Baseline (Epoch {ep}/{epochs_s3})"
                        self.progress_pct = 100.0 * ep / total_steps
                        self.history["stage3_epoch"].append(ep)
                        self.history["stage3_task_loss"].append(round(float(loss.item()), 4))
                        self.history["stage3_total_loss"].append(round(float(loss.item()), 4))

                model.eval()
                t_inf0 = time.perf_counter()
                with torch.no_grad():
                    te_out = model(te_sensor, te_base)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, te_sensor.shape[0])
                self.trained_lstm = model
                eval_metrics = self._evaluate_outputs(te_out, te_yf, te_yw, te_ys, model, inf_ms, time.perf_counter() - t_start)

            else:
                model = PhyCASTModel(
                    d_model=d_model,
                    nhead=4,
                    num_blocks=2,
                    fno_width=24,
                    fno_modes=6,
                    fno_layers=3,
                    use_mssm=use_mssm,
                    use_graph=use_graph,
                    use_adaln=use_adaln,
                    use_physics=use_physics,
                    use_adv=use_adv,
                ).to(dev)

                total_ep = (epochs_s1 if use_mssm else 0) + epochs_s2 + epochs_s3
                done_ep = 0

                # ---------------- Stage 1: MSSM Pretraining ----------------
                if use_mssm:
                    opt1 = torch.optim.AdamW(model.mssm.parameters(), lr=lr * 1.4, weight_decay=1e-4)
                    for ep in range(1, epochs_s1 + 1):
                        model.train()
                        opt1.zero_grad()
                        l_mssm, recon, mask = model.mssm.compute_mssm_loss(tr_sensor, mask_ratio=mask_ratio)
                        l_mssm.backward()
                        opt1.step()
                        done_ep += 1
                        with self._lock:
                            self.stage = f"Stage 1/3: MSSM Pretraining (Epoch {ep}/{epochs_s1})"
                            self.progress_pct = 100.0 * done_ep / max(1, total_ep)
                            self.history["stage1_epoch"].append(ep)
                            self.history["stage1_mssm_loss"].append(round(float(l_mssm.item()), 4))

                    # Capture a clean reconstruction diagnostic sample
                    model.eval()
                    with torch.no_grad():
                        _, recon_te, mask_te = model.mssm.compute_mssm_loss(te_sensor[:1], mask_ratio=mask_ratio)
                        orig_np = te_sensor[0].cpu().numpy()
                        rec_np = recon_te[0].cpu().numpy()
                        msk_np = mask_te[0].cpu().numpy()
                        self.mssm_sample = {
                            "steps": list(range(1, orig_np.shape[0] + 1)),
                            "temp_orig": np.round(orig_np[:, 0] * 10.0 + 12.0, 2).tolist(),
                            "temp_recon": np.round(rec_np[:, 0] * 10.0 + 12.0, 2).tolist(),
                            "temp_masked": msk_np[:, 0].astype(bool).tolist(),
                            "rgas_orig": np.round(orig_np[:, 3] * 0.5 + 5.0, 3).tolist(),
                            "rgas_recon": np.round(rec_np[:, 3] * 0.5 + 5.0, 3).tolist(),
                            "rgas_masked": msk_np[:, 3].astype(bool).tolist(),
                        }

                # ---------------- Stage 2: FNO Pretraining ----------------
                opt2 = torch.optim.AdamW(model.fno.parameters(), lr=lr * 1.2, weight_decay=1e-4)
                coords_b = coords.expand(n_train, -1, -1)
                dem_b = dem.expand(n_train, -1, -1)
                for ep in range(1, epochs_s2 + 1):
                    model.train()
                    opt2.zero_grad()
                    m_hat = model.fno(tr_grid, coords_b, dem_b, tr_base[:, :, 0, :])
                    l_rec = F.mse_loss(m_hat[..., :5], tr_target_m[:, :, 0, :])
                    l_phys = PhysicsInformedFNO2d.compute_physics_loss(
                        m_hat, tr_td_nwp[:, :, 0], tr_mslp[:, :, 0], elevs.squeeze(-1).expand(n_train, -1)
                    )
                    loss2 = l_rec + (alpha_phys * l_phys if use_physics else 0.0)
                    loss2.backward()
                    opt2.step()
                    done_ep += 1
                    with self._lock:
                        self.stage = f"Stage 2/3: Physics-Informed FNO Pretraining (Epoch {ep}/{epochs_s2})"
                        self.progress_pct = 100.0 * done_ep / max(1, total_ep)
                        self.history["stage2_epoch"].append(ep)
                        self.history["stage2_fno_recon"].append(round(float(l_rec.item()), 4))
                        self.history["stage2_phys_loss"].append(round(float(l_phys.item()), 4))

                # ---------------- Stage 3: End-to-End Fine-Tuning + GRL ----------------
                opt3 = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                sp_b = sp_ids.expand(n_train, -1)
                for ep in range(1, epochs_s3 + 1):
                    model.train()
                    opt3.zero_grad()
                    q = ep / max(1, epochs_s3)
                    eta = grl_schedule(q, eta_max=eta_max) if use_adv else 0.0
                    out = model(
                        tr_sensor, tr_grid, coords_b, dem_b, tr_base, sp_b, tr_pheno, tr_adj,
                        grl_eta=eta, freeze_mssm=use_mssm
                    )
                    l_frost = F.binary_cross_entropy_with_logits(out["frost_logits"], tr_yf)
                    l_water = F.binary_cross_entropy_with_logits(out["water_logits"], tr_yw)
                    # Scab GMM loss evaluated ONLY on central tree (Sec. 3.7, Eq. 18)
                    l_scab = gmm_nll_loss(
                        tr_ys[:, CENTRAL_TREE_IDX, :],
                        out["scab_pi"][:, CENTRAL_TREE_IDX, :, :],
                        out["scab_mu"][:, CENTRAL_TREE_IDX, :, :],
                        out["scab_sigma"][:, CENTRAL_TREE_IDX, :, :],
                    )
                    l_task = l_frost + l_water + 0.35 * l_scab
                    l_phys = PhysicsInformedFNO2d.compute_physics_loss(
                        out["downscaled"], tr_td_nwp, tr_mslp, elevs.expand(n_train, -1, 4)
                    )
                    l_aux = F.mse_loss(out["downscaled"][..., :5], tr_target_m)
                    l_adv = F.cross_entropy(out["species_logits"].reshape(-1, 5), sp_b.reshape(-1))

                    total_loss = (
                        l_task
                        + (alpha_phys * l_phys if use_physics else 0.0)
                        + (beta_adv * l_adv if use_adv else 0.0)
                        + gamma_aux * l_aux
                    )
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt3.step()
                    done_ep += 1
                    with self._lock:
                        self.stage = f"Stage 3/3: End-to-End Fine-Tuning + GRL (Epoch {ep}/{epochs_s3})"
                        self.progress_pct = 100.0 * done_ep / max(1, total_ep)
                        self.history["stage3_epoch"].append(ep)
                        self.history["stage3_task_loss"].append(round(float(l_task.item()), 4))
                        self.history["stage3_phys_loss"].append(round(float(l_phys.item()), 4))
                        self.history["stage3_adv_loss"].append(round(float(l_adv.item()), 4))
                        self.history["stage3_total_loss"].append(round(float(total_loss.item()), 4))
                        self.history["stage3_grl_eta"].append(round(float(eta), 4))

                # Evaluate on held-out test split
                model.eval()
                n_test = te_sensor.shape[0]
                t_inf0 = time.perf_counter()
                with torch.no_grad():
                    te_out = model(
                        te_sensor,
                        te_grid,
                        coords.expand(n_test, -1, -1),
                        dem.expand(n_test, -1, -1),
                        te_base,
                        sp_ids.expand(n_test, -1),
                        te_pheno,
                        te_adj,
                        grl_eta=0.0,
                        freeze_mssm=use_mssm,
                    )
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, n_test)
                self.trained_phycast = model
                eval_metrics = self._evaluate_outputs(te_out, te_yf, te_yw, te_ys, model, inf_ms, time.perf_counter() - t_start)

            with self._lock:
                self.metrics = eval_metrics
                self.stage = "Completed"
                self.progress_pct = 100.0
                self.status = "completed"

        except Exception as exc:
            with self._lock:
                self.status = "error"
                self.error_message = str(exc)
                self.stage = "Error"

    @staticmethod
    def _evaluate_outputs(
        out: Dict[str, torch.Tensor],
        te_yf: torch.Tensor,
        te_yw: torch.Tensor,
        te_ys: torch.Tensor,
        model: torch.nn.Module,
        inf_ms: float,
        train_sec: float,
    ) -> Dict[str, Any]:
        pf = out["frost_prob"].cpu().numpy().reshape(-1)
        yf = te_yf.cpu().numpy().reshape(-1)
        pw = out["water_prob"].cpu().numpy().reshape(-1)
        yw = te_yw.cpu().numpy().reshape(-1)

        # Reference climatology / persistence baseline for skill scores
        bs_f = brier_score(yf, pf)
        bs_f_ref = brier_score(yf, np.full_like(yf, float(np.mean(yf))))
        bss_f = brier_skill_score(bs_f, bs_f_ref)
        auc_f = auc_roc(yf, pf)
        ece_f, rel_bins = expected_calibration_error(yf, pf, n_bins=8)

        bs_w = brier_score(yw, pw)
        bs_w_ref = brier_score(yw, np.full_like(yw, float(np.mean(yw))))
        bss_w = brier_skill_score(bs_w, bs_w_ref)
        auc_w = auc_roc(yw, pw)

        # Closed-form GMM CRPS on held-out scab targets
        ys = te_ys.cpu().numpy().reshape(-1)
        pi = out["scab_pi"].cpu().numpy().reshape(-1, out["scab_pi"].shape[-1])
        mu = out["scab_mu"].cpu().numpy().reshape(-1, out["scab_mu"].shape[-1])
        sd = out["scab_sigma"].cpu().numpy().reshape(-1, out["scab_sigma"].shape[-1])
        crps_val = float(np.mean(gmm_crps(ys, pi, mu, sd)))
        # Persistence-like reference CRPS (MAE around mean wetness)
        crps_ref = float(np.mean(np.abs(ys - np.mean(ys))))
        crpss = float(1.0 - crps_val / max(crps_ref, 1e-6))

        return {
            "bss_frost": round(bss_f, 4),
            "brier_frost": round(bs_f, 4),
            "auc_roc_frost": round(auc_f, 4),
            "ece_frost": round(ece_f, 4),
            "crps_scab_h": round(crps_val, 4),
            "crpss_scab": round(crpss, 4),
            "bss_water": round(bss_w, 4),
            "auc_roc_water": round(auc_w, 4),
            "params_count": int(count_parameters(model)),
            "inference_ms_per_orchard": round(inf_ms, 2),
            "training_seconds": round(train_sec, 2),
            "reliability_bins": rel_bins,
        }


TRAINING_MANAGER = TrainingManager()

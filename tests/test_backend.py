"""Verification suite for PhyCAST backend physics, geometry, metrics, PyTorch models, and training."""

import unittest
import numpy as np
import torch

from backend.config import ORCHARD_TREES
from backend.geometry import build_orchard_3d_scene, compute_wind_directed_adjacency
from backend.metrics import (
    auc_roc,
    brier_score,
    diebold_mariano_test,
    expected_calibration_error,
    gmm_crps,
)
from backend.models import (
    LSTMMLPBaseline,
    PhyCASTModel,
    PhysicsInformedFNO2d,
    grl_schedule,
)
from backend.physics import (
    compute_dew_point,
    compute_hydrostatic_pressure,
    compute_vpd,
    evaluate_physics_penalties,
    generate_vertical_microclimate_contours,
)
from backend.simulator import (
    compute_gmm_distribution_curve,
    compute_sensitivity_profiles,
    simulate_96h_forecast,
)
from backend.study_data import get_study_replication_payload
from backend.trainer import TrainingManager


class TestPhyCASTBackend(unittest.TestCase):
    def test_physics_thermodynamics(self):
        td = compute_dew_point(20.0, 100.0)
        self.assertAlmostEqual(float(td), 20.0, places=3)
        vpd_sat = compute_vpd(20.0, 100.0)
        self.assertAlmostEqual(float(vpd_sat), 0.0, places=5)
        p_hyd = compute_hydrostatic_pressure(1013.25, 68.5, 15.0)
        self.assertLess(float(p_hyd), 1013.25)
        self.assertGreater(float(p_hyd), 1000.0)

        pen = evaluate_physics_penalties(
            np.array([10.0]), np.array([85.0]), np.array([p_hyd]),
            np.array([8.0]), np.array([1013.25]), np.array([68.5]),
        )
        self.assertEqual(pen["term1_supersaturation"], 0.0)

    def test_geometry_and_wind_graph(self):
        scene = build_orchard_3d_scene(points_per_tree=200)
        self.assertEqual(len(scene["trees"]), 15)
        self.assertEqual(scene["point_cloud"]["point_count"], 15 * 200)
        self.assertGreater(scene["skeleton"]["segment_count"], 200)

        adj, edges = compute_wind_directed_adjacency(2.5, 1.2, k_neighbors=4)
        self.assertEqual(adj.shape, (15, 15))
        self.assertTrue(np.allclose(np.diag(adj), 1.0))
        self.assertGreater(len(edges), 5)

    def test_metrics_crps_and_dm(self):
        y = np.array([5.0, 12.0])
        w = np.array([[0.5, 0.5], [0.2, 0.8]])
        m = np.array([[4.5, 5.5], [10.0, 12.5]])
        s = np.array([[0.8, 0.8], [1.0, 1.0]])
        c = gmm_crps(y, w, m, s)
        self.assertEqual(c.shape, (2,))
        self.assertTrue(np.all(c >= 0.0))

        auc = auc_roc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]))
        self.assertAlmostEqual(auc, 1.0)
        ece, bins = expected_calibration_error(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), n_bins=5)
        self.assertGreaterEqual(ece, 0.0)
        self.assertEqual(len(bins), 5)

        rng = np.random.default_rng(7)
        l1 = rng.normal(0.10, 0.02, 200)
        l2 = rng.normal(0.16, 0.02, 200)
        dm = diebold_mariano_test(l1, l2)
        self.assertLess(dm["dm_stat"], -2.0)
        self.assertTrue(dm["significant_95"])

    def test_simulator_and_study_data(self):
        fc = simulate_96h_forecast("nov_radiative_frost", step_hours=6)
        self.assertEqual(len(fc["frames"]), 17)
        self.assertEqual(len(fc["frames"][0]["trees"]), 15)

        gmm_c = compute_gmm_distribution_curve([0.3, 0.5, 0.2], [4.0, 10.0, 15.0], [1.0, 1.2, 1.5])
        self.assertEqual(len(gmm_c["x_hours"]), 160)
        self.assertGreater(gmm_c["pi95_high"], gmm_c["pi95_low"])

        sens = compute_sensitivity_profiles()
        self.assertIn("temperature", sens["drivers"])
        self.assertIn("phenology", sens["drivers"])

        vert = generate_vertical_microclimate_contours("sunny", "midday")
        self.assertGreater(vert["temp_span_c"], 8.0)

        study = get_study_replication_payload()
        self.assertEqual(len(study["table2_overall"]), 4)
        self.assertEqual(len(study["table3_ablation"]), 6)

    def test_pytorch_phycast_and_lstm_training(self):
        self.assertAlmostEqual(grl_schedule(0.0, 0.5), 0.0, places=5)
        self.assertGreater(grl_schedule(1.0, 0.5), 0.49)

        mgr = TrainingManager()
        res_phy = mgr.start_training({
            "model_type": "phycast",
            "epochs_stage1": 3,
            "epochs_stage2": 3,
            "epochs_stage3": 4,
            "d_model": 32,
        }, blocking=True)
        st = res_phy["state"]
        self.assertEqual(st["status"], "completed", msg=st.get("error_message"))
        self.assertIsNotNone(st["metrics"])
        self.assertIsNotNone(st["mssm_sample"])
        self.assertEqual(len(st["history"]["stage3_total_loss"]), 4)

        res_lstm = mgr.start_training({
            "model_type": "lstm_mlp",
            "epochs_stage3": 4,
            "d_model": 32,
        }, blocking=True)
        st_l = res_lstm["state"]
        self.assertEqual(st_l["status"], "completed", msg=st_l.get("error_message"))
        self.assertIsNotNone(st_l["metrics"])


if __name__ == "__main__":
    unittest.main()

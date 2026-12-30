"""Full PyTorch implementation of PhyCAST and the LSTM+MLP baseline.

Implements:
1. MSSMEncoder: Self-supervised Masked Sensor Signal Modeling (Sec. 3.5)
2. PhysicsInformedFNO2d: 2D Fourier Neural Operator with DEM MLP & thermodynamic L_phys (Sec. 3.4)
3. AdaLN & GraphAwareTransformerBlock: Phenology-Adaptive LayerNorm + Wind-directed Graph Attention (Sec. 3.6)
4. GradientReversalLayer & SpeciesDiscriminator: Cross-Species Domain Adaptation (Sec. 3.8)
5. Probabilistic Risk Heads: Bernoulli (Frost, Water Stress) & M-component GMM (Apple Scab) (Sec. 3.7)
6. LSTMMLPBaseline: Pure temporal LSTM + MLP baseline for comparison (Sec. 4.6)
"""

from __future__ import annotations
import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SPECIES_LIST, PHENOPHASES


# ---------------------------------------------------------------------------
# Differentiable PyTorch Thermodynamic Utilities (Eq. 4, 7, 8)
# ---------------------------------------------------------------------------

def torch_magnus_td_vpd(temp_c: torch.Tensor, rh_pct: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Magnus dew point (C) and VPD (hPa)."""
    a, b = 17.625, 243.04
    rh_clamped = torch.clamp(rh_pct, 1.0, 100.0)
    gamma = torch.log(rh_clamped / 100.0) + (a * temp_c) / (b + temp_c + 1e-6)
    td = (b * gamma) / (a - gamma + 1e-6)
    es = 6.1094 * torch.exp((a * temp_c) / (b + temp_c + 1e-6))
    vpd = es * (1.0 - rh_clamped / 100.0)
    return td, vpd


def torch_hydrostatic_pressure(
    mslp_hpa: torch.Tensor, elevation_m: torch.Tensor, temp_c: torch.Tensor
) -> torch.Tensor:
    """Differentiable hydrostatic surface pressure (hPa), Eq. (8)."""
    g = 9.81
    r_d = 287.05
    temp_k = torch.clamp(temp_c + 273.15, 210.0, 340.0)
    return mslp_hpa * torch.exp(-(g * elevation_m) / (r_d * temp_k))


# ---------------------------------------------------------------------------
# Gradient Reversal Layer (Sec. 3.8, Ganin et al. 2016)
# ---------------------------------------------------------------------------

class _GRLFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eta: float) -> torch.Tensor:
        ctx.eta = eta
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.eta * grad_output, None


def grl_schedule(progress_q: float, eta_max: float = 0.5) -> float:
    """Eq. (16): eta(q) = eta_max * (2 / (1 + exp(-10 * q)) - 1)."""
    q = max(0.0, min(1.0, float(progress_q)))
    return float(eta_max * (2.0 / (1.0 + math.exp(-10.0 * q)) - 1.0))


class GradientReversalLayer(nn.Module):
    def forward(self, x: torch.Tensor, eta: float = 0.5) -> torch.Tensor:
        return _GRLFunction.apply(x, eta)


# ---------------------------------------------------------------------------
# Stage 1: Masked Sensor Signal Modeling (MSSM) Encoder (Sec. 3.5)
# ---------------------------------------------------------------------------

class MSSMEncoder(nn.Module):
    """Lightweight TinyML-compatible temporal Transformer encoder for BME690 streams.

    Input channels: [T, RH, P, log10(R_gas)] standardized.
    """

    def __init__(
        self,
        in_channels: int = 4,
        d_model: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
        max_len: int = 96,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.mask_token = nn.Parameter(torch.zeros(1, 1, in_channels))
        self.in_proj = nn.Linear(in_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.recon_head = nn.Linear(d_model, in_channels)

    def forward(
        self, x_norm: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode (B, H, 4) sensor sequence; returns (latent (B, H, d_model), recon (B, H, 4))."""
        B, H, C = x_norm.shape
        x_in = x_norm
        if mask is not None:
            # mask is boolean (B, H, C), True = masked
            tok = self.mask_token.expand(B, H, C)
            x_in = torch.where(mask, tok, x_norm)
        h = self.in_proj(x_in) + self.pos_emb[:, :H, :]
        latent = self.encoder(h)
        recon = self.recon_head(latent)
        return latent, recon

    def compute_mssm_loss(
        self, x_norm: torch.Tensor, mask_ratio: float = 0.25
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Randomly mask (step, channel) entries with probability rho=mask_ratio and compute MAE."""
        mask = torch.rand_like(x_norm) < mask_ratio
        # Ensure at least one masked entry per batch
        if not mask.any():
            mask[0, 0, 0] = True
        _, recon = self.forward(x_norm, mask=mask)
        loss = F.l1_loss(recon[mask], x_norm[mask])
        return loss, recon, mask


# ---------------------------------------------------------------------------
# Stage 2: Physics-Informed 2D Fourier Neural Operator (Sec. 3.4)
# ---------------------------------------------------------------------------

class SpectralConv2d(nn.Module):
    """2D Fourier integral kernel operator K_l parameterized in spectral space."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int = 8, modes2: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def _compl_mul2d(inp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inp, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)

        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m1, :m2] = self._compl_mul2d(
            x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2]
        )
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(
            x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2]
        )
        return torch.fft.irfft2(out_ft, s=(H, W))


class PhysicsInformedFNO2d(nn.Module):
    """FNO downscaling module mapping coarse NWP grids + DEM features to per-tree microclimate.

    Outputs m_i = [T_hat, RH_hat, P_hat, u_hat, v_hat, Td_hat, VPD_hat] (7 dims).
    """

    def __init__(
        self,
        in_channels: int = 6,
        width: int = 32,
        modes: int = 8,
        num_layers: int = 4,
        dem_dim: int = 6,
    ):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes, modes) for _ in range(num_layers)]
        )
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(num_layers)]
        )
        self.proj = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 5),  # delta [T, RH, P, u, v]
        )
        self.mlp_elev = nn.Sequential(
            nn.Linear(dem_dim, 32),
            nn.GELU(),
            nn.Linear(32, 5),
        )

    def forward(
        self,
        nwp_grid: torch.Tensor,
        tree_coords_norm: torch.Tensor,
        dem_features: torch.Tensor,
        base_nwp_at_trees: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
          nwp_grid:          (B, 6, H, W) coarse NWP field [T, Td, u, v, MSLP, cloud]
          tree_coords_norm:  (B, N, 2) normalized coordinates in [-1, 1] for grid_sample
          dem_features:      (B, N, 6) [x_norm, y_norm, elev_rel, slope, aspect_sin, twi]
          base_nwp_at_trees: (B, N, 5) bilinear NWP baseline [T, RH, P, u, v] for residual learning
        Returns:
          m_i: (B, N, 7) [T_hat, RH_hat, P_hat, u_hat, v_hat, Td_hat, VPD_hat]
        """
        v = self.lift(nwp_grid)
        for spec, pw in zip(self.spectral_layers, self.pointwise_layers):
            v = F.gelu(spec(v) + pw(v))

        # Query FNO field at arbitrary tree coordinates p_i via bilinear grid_sample
        grid = tree_coords_norm.unsqueeze(2)  # (B, N, 1, 2)
        sampled = F.grid_sample(v, grid, mode="bilinear", align_corners=True)  # (B, width, N, 1)
        sampled = sampled.squeeze(-1).permute(0, 2, 1)  # (B, N, width)

        delta = self.proj(sampled) + self.mlp_elev(dem_features)
        # Scale residual corrections smoothly
        t_hat = base_nwp_at_trees[..., 0] + delta[..., 0] * 3.0
        rh_hat = torch.clamp(base_nwp_at_trees[..., 1] + delta[..., 1] * 12.0, 5.0, 100.0)
        p_hat = base_nwp_at_trees[..., 2] + delta[..., 2] * 2.0
        u_hat = base_nwp_at_trees[..., 3] + delta[..., 3] * 1.5
        v_hat = base_nwp_at_trees[..., 4] + delta[..., 4] * 1.5

        td_hat, vpd_hat = torch_magnus_td_vpd(t_hat, rh_hat)
        return torch.stack([t_hat, rh_hat, p_hat, u_hat, v_hat, td_hat, vpd_hat], dim=-1)

    @staticmethod
    def compute_physics_loss(
        m_hat: torch.Tensor,
        td_nwp: torch.Tensor,
        mslp_nwp: torch.Tensor,
        elevation_m: torch.Tensor,
        delta_d: float = 0.8,
        lambda1: float = 1.0,
        lambda2: float = 0.5,
        lambda3: float = 0.25,
    ) -> torch.Tensor:
        """Eq. (7)-(8) thermodynamic regularization loss L_phys."""
        t_hat = m_hat[..., 0]
        p_hat = m_hat[..., 2]
        td_hat = m_hat[..., 5]
        p_hyd = torch_hydrostatic_pressure(mslp_nwp, elevation_m, t_hat)

        l1 = torch.mean(F.relu(td_hat - t_hat) ** 2)
        l2 = torch.mean(F.relu(td_hat - td_nwp - delta_d) ** 2)
        l3 = torch.mean((p_hat - p_hyd) ** 2)
        return lambda1 * l1 + lambda2 * l2 + lambda3 * l3


# ---------------------------------------------------------------------------
# Stage 3: Phenology-Adaptive LayerNorm & Graph-Aware Transformer Block
# ---------------------------------------------------------------------------

class AdaLN(nn.Module):
    """Phenology-Adaptive Layer Normalisation (Eq. 13)."""

    def __init__(self, d_model: int, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        self.norm = nn.LayerNorm(d_model, elementwise_affine=not enabled)
        if enabled:
            self.mod_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_model, d_model * 2),
            )
            # Initialize near identity (gamma ~ 1, beta ~ 0)
            nn.init.zeros_(self.mod_mlp[1].weight)
            nn.init.zeros_(self.mod_mlp[1].bias)

    def forward(self, h: torch.Tensor, pheno_emb: torch.Tensor) -> torch.Tensor:
        h_norm = self.norm(h)
        if not self.enabled:
            return h_norm
        gb = self.mod_mlp(pheno_emb)  # broadcastable over time dimension
        gamma, beta = gb.chunk(2, dim=-1)
        return (1.0 + gamma) * h_norm + beta


class GraphAwareTransformerBlock(nn.Module):
    """Interleaved causal temporal MHA + wind-directed Graph Attention + FFN (Eq. 14-17)."""

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        dropout: float = 0.1,
        use_graph: bool = True,
        use_adaln: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_graph = use_graph

        self.adaln1 = AdaLN(d_model, enabled=use_adaln)
        self.temporal_mha = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )

        self.adaln2 = AdaLN(d_model, enabled=use_adaln)
        if use_graph:
            self.wq = nn.Linear(d_model, d_model)
            self.wk = nn.Linear(d_model, d_model)
            self.wv = nn.Linear(d_model, d_model)
            self.graph_out = nn.Linear(d_model, d_model)

        self.adaln3 = AdaLN(d_model, enabled=use_adaln)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        z: torch.Tensor,
        pheno_emb: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
          z:         (B, N, L, D)
          pheno_emb: (B, N, 1, D)
          adj:       (B, N, N) wind-directed adjacency A_ij
        """
        B, N, L, D = z.shape

        # 1. Causal temporal self-attention per tree
        h1 = self.adaln1(z, pheno_emb).reshape(B * N, L, D)
        causal_mask = torch.triu(
            torch.full((L, L), float("-inf"), device=z.device), diagonal=1
        )
        attn_out, _ = self.temporal_mha(h1, h1, h1, attn_mask=causal_mask, need_weights=False)
        z_tilde = z + attn_out.reshape(B, N, L, D)

        # 2. Wind-directed graph message passing across trees at each step s
        if self.use_graph:
            h2 = self.adaln2(z_tilde, pheno_emb)  # (B, N, L, D)
            # Rearrange to (B*L, N, D) for graph attention
            h2_g = h2.permute(0, 2, 1, 3).reshape(B * L, N, D)
            q = self.wq(h2_g)
            k = self.wk(h2_g)
            v = self.wv(h2_g)

            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)  # (B*L, N, N)
            log_adj = torch.log(torch.clamp(adj, min=0.0) + 1e-4)  # (B, N, N)
            log_adj = log_adj.unsqueeze(1).expand(B, L, N, N).reshape(B * L, N, N)
            alpha = F.softmax(scores + log_adj, dim=-1)
            msg = torch.matmul(alpha, v)
            msg = self.graph_out(msg).reshape(B, L, N, D).permute(0, 2, 1, 3)
            z_breve = z_tilde + msg
        else:
            z_breve = z_tilde

        # 3. Feed-forward network
        h3 = self.adaln3(z_breve, pheno_emb)
        return z_breve + self.ffn(h3)


# ---------------------------------------------------------------------------
# Complete PhyCAST Model
# ---------------------------------------------------------------------------

class PhyCASTModel(nn.Module):
    """End-to-end Physics-aware Cross-species Adaptive Spatiotemporal Transformer."""

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_blocks: int = 2,
        fno_width: int = 24,
        fno_modes: int = 6,
        fno_layers: int = 3,
        gmm_components: int = 3,
        num_species: int = len(SPECIES_LIST),
        num_phenophases: int = len(PHENOPHASES),
        use_mssm: bool = True,
        use_graph: bool = True,
        use_adaln: bool = True,
        use_physics: bool = True,
        use_adv: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.gmm_components = gmm_components
        self.use_mssm = use_mssm
        self.use_physics = use_physics
        self.use_adv = use_adv

        # Stage 1: MSSM sensor encoder
        self.mssm = MSSMEncoder(in_channels=4, d_model=48, nhead=4, num_layers=2)
        self.sensor_proj = nn.Linear(48 if use_mssm else 4, d_model)

        # Stage 2: Physics-informed FNO
        self.fno = PhysicsInformedFNO2d(
            in_channels=6, width=fno_width, modes=fno_modes, num_layers=fno_layers, dem_dim=6
        )
        self.forecast_proj = nn.Linear(7, d_model)

        # Embeddings (Eq. 12)
        self.time_emb = nn.Parameter(torch.randn(1, 1, 64, d_model) * 0.02)
        self.species_emb = nn.Embedding(num_species, d_model)
        self.pheno_emb = nn.Embedding(num_phenophases, d_model)

        # Stage 3: Graph-aware Transformer blocks
        self.blocks = nn.ModuleList([
            GraphAwareTransformerBlock(
                d_model=d_model, nhead=nhead, use_graph=use_graph, use_adaln=use_adaln
            )
            for _ in range(num_blocks)
        ])

        # Probabilistic Risk Heads (Sec. 3.7)
        self.frost_head = nn.Linear(d_model, 1)
        self.water_head = nn.Linear(d_model, 1)
        # GMM Head for Scab wetness duration [0, 24] h: pi, mu, sigma
        self.scab_pi = nn.Linear(d_model, gmm_components)
        self.scab_mu = nn.Linear(d_model, gmm_components)
        self.scab_sigma = nn.Linear(d_model, gmm_components)

        # Cross-species Domain-Adversarial Discriminator (Sec. 3.8)
        self.grl = GradientReversalLayer()
        self.species_discriminator = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_species),
        )

    def forward(
        self,
        sensor_hist: torch.Tensor,
        nwp_grid: torch.Tensor,
        tree_coords_norm: torch.Tensor,
        dem_features: torch.Tensor,
        base_nwp_at_trees: torch.Tensor,
        species_ids: torch.Tensor,
        pheno_ids: torch.Tensor,
        adj: torch.Tensor,
        grl_eta: float = 0.5,
        freeze_mssm: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
          sensor_hist:       (B, H, 4) single central BME690 standardized history
          nwp_grid:          (B, 6, 16, 16) coarse NWP spatial grid
          tree_coords_norm:  (B, N, 2) tree coords in [-1, 1]
          dem_features:      (B, N, 6) static DEM features
          base_nwp_at_trees: (B, N, F_steps, 5) coarse NWP forecast at trees for F_steps lead times
          species_ids:       (B, N) int64
          pheno_ids:         (B, N) int64
          adj:               (B, N, N) wind-directed adjacency
        """
        B, H, _ = sensor_hist.shape
        N = species_ids.shape[1]
        F_steps = base_nwp_at_trees.shape[2]

        # 1. Encode central sensor history and broadcast to all N trees (Eq. 2)
        if self.use_mssm:
            if freeze_mssm:
                with torch.no_grad():
                    s_lat, _ = self.mssm(sensor_hist)
            else:
                s_lat, _ = self.mssm(sensor_hist)
            s_tok = self.sensor_proj(s_lat)  # (B, H, D)
        else:
            s_tok = self.sensor_proj(sensor_hist)  # (B, H, D)
        s_tok = s_tok.unsqueeze(1).expand(B, N, H, self.d_model)

        # 2. Physics-informed FNO downscaling for each forecast horizon step
        m_list = []
        for f_idx in range(F_steps):
            m_f = self.fno(
                nwp_grid, tree_coords_norm, dem_features, base_nwp_at_trees[:, :, f_idx, :]
            )
            m_list.append(m_f)
        m_seq = torch.stack(m_list, dim=2)  # (B, N, F_steps, 7)
        # Normalize forecast scale before projection
        m_scaled = torch.stack([
            m_seq[..., 0] / 15.0,
            (m_seq[..., 1] - 70.0) / 25.0,
            (m_seq[..., 2] - 1010.0) / 15.0,
            m_seq[..., 3] / 5.0,
            m_seq[..., 4] / 5.0,
            m_seq[..., 5] / 15.0,
            m_seq[..., 6] / 15.0,
        ], dim=-1)
        f_tok = self.forecast_proj(m_scaled)  # (B, N, F_steps, D)

        # 3. Concatenate history + forecast tokens & add time, species, phenology embeddings
        L = H + F_steps
        sp_e = self.species_emb(species_ids).unsqueeze(2)  # (B, N, 1, D)
        ph_e = self.pheno_emb(pheno_ids).unsqueeze(2)      # (B, N, 1, D)
        z = torch.cat([s_tok, f_tok], dim=2) + self.time_emb[:, :, :L, :] + sp_e + ph_e

        # 4. Graph-aware Transformer blocks
        for blk in self.blocks:
            z = blk(z, ph_e, adj)

        # Forecast tokens h_{i, tau}^{(L)}
        h_forecast = z[:, :, H:, :]  # (B, N, F_steps, D)

        # 5. Probabilistic Risk Heads
        frost_logits = self.frost_head(h_forecast).squeeze(-1)   # (B, N, F_steps)
        water_logits = self.water_head(h_forecast).squeeze(-1)   # (B, N, F_steps)

        scab_pi = F.softmax(self.scab_pi(h_forecast), dim=-1)    # (B, N, F_steps, M)
        scab_mu = 24.0 * torch.sigmoid(self.scab_mu(h_forecast)) # bounded in [0, 24] h
        scab_sigma = F.softplus(self.scab_sigma(h_forecast)) + 0.35

        # 6. Cross-species domain adversarial classifier (on token-pooled h_bar_i)
        h_bar = h_forecast.mean(dim=2)  # (B, N, D)
        species_logits = self.species_discriminator(self.grl(h_bar, grl_eta))  # (B, N, K)

        return {
            "downscaled": m_seq,
            "frost_logits": frost_logits,
            "frost_prob": torch.sigmoid(frost_logits),
            "water_logits": water_logits,
            "water_prob": torch.sigmoid(water_logits),
            "scab_pi": scab_pi,
            "scab_mu": scab_mu,
            "scab_sigma": scab_sigma,
            "species_logits": species_logits,
        }


def gmm_nll_loss(
    y_true: torch.Tensor,
    pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Negative log-likelihood of continuous scab wetness under M-component GMM (Eq. 19)."""
    y = y_true.unsqueeze(-1)
    log_norm = -0.5 * math.log(2.0 * math.pi) - torch.log(sigma) - 0.5 * ((y - mu) / sigma) ** 2
    log_prob = torch.logsumexp(torch.log(torch.clamp(pi, min=1e-7)) + log_norm, dim=-1)
    return -torch.mean(log_prob)


# ---------------------------------------------------------------------------
# Baseline 3: LSTM + MLP (Sec. 4.6)
# ---------------------------------------------------------------------------

class LSTMMLPBaseline(nn.Module):
    """Standard LSTM sensor encoder + MLP NWP fusion without FNO, graph, AdaLN, or GRL."""

    def __init__(self, hidden_dim: int = 64, gmm_components: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=4, hidden_size=hidden_dim, num_layers=2, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + 5, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.frost_head = nn.Linear(hidden_dim, 1)
        self.water_head = nn.Linear(hidden_dim, 1)
        self.scab_pi = nn.Linear(hidden_dim, gmm_components)
        self.scab_mu = nn.Linear(hidden_dim, gmm_components)
        self.scab_sigma = nn.Linear(hidden_dim, gmm_components)

    def forward(
        self, sensor_hist: torch.Tensor, base_nwp_at_trees: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        B, N, F_steps, _ = base_nwp_at_trees.shape
        _, (h_n, _) = self.lstm(sensor_hist)
        ctx = h_n[-1].unsqueeze(1).unsqueeze(2).expand(B, N, F_steps, -1)

        nwp_norm = torch.stack([
            base_nwp_at_trees[..., 0] / 15.0,
            (base_nwp_at_trees[..., 1] - 70.0) / 25.0,
            (base_nwp_at_trees[..., 2] - 1010.0) / 15.0,
            base_nwp_at_trees[..., 3] / 5.0,
            base_nwp_at_trees[..., 4] / 5.0,
        ], dim=-1)
        feat = self.fusion(torch.cat([ctx, nwp_norm], dim=-1))

        frost_logits = self.frost_head(feat).squeeze(-1)
        water_logits = self.water_head(feat).squeeze(-1)
        scab_pi = F.softmax(self.scab_pi(feat), dim=-1)
        scab_mu = 24.0 * torch.sigmoid(self.scab_mu(feat))
        scab_sigma = F.softplus(self.scab_sigma(feat)) + 0.45

        return {
            "frost_logits": frost_logits,
            "frost_prob": torch.sigmoid(frost_logits),
            "water_logits": water_logits,
            "water_prob": torch.sigmoid(water_logits),
            "scab_pi": scab_pi,
            "scab_mu": scab_mu,
            "scab_sigma": scab_sigma,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

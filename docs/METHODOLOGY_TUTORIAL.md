# PhyCAST Methodology Tutorial — Mathematical & Engineering Deep Dive

This tutorial walks step-by-step through the physical principles, neural operator layers, spatiotemporal graph transformer, adversarial domain adaptation, and probabilistic scoring rules implemented in `backend/`.

<p align="center">
  <img src="assets/phycast_architecture_pipeline.png" alt="PhyCAST Pipeline" width="100%" />
</p>

---

## 1. Problem Formulation Under the Single-Sensor Constraint

Consider a heterogeneous orchard of $N = 15$ fruit trees $\mathcal{T} = \{T_1, \dots, T_N\}$ across $K = 5$ species (Apple, Pear, Cherry, Plum, Apricot) with 2D positions $\mathbf{p}_i \in \mathbb{R}^2$, species labels $s_i \in \{1,\dots,K\}$, and EU-DEM elevation attributes $\text{DEM}(\mathbf{p}_i)$.

A single low-cost **Bosch BME690** sensor on a central 2 m LoRaWAN mast records hourly microclimate readings:

$$\mathbf{x}_{\text{center}}(t) = \bigl[T_{\text{center}}(t),\ \text{RH}_{\text{center}}(t),\ P_{\text{center}}(t),\ R_{\text{gas},\text{center}}(t)\bigr]^\top$$

Every tree node receives this identical historical stream ($\mathbf{x}_i(t) \triangleq \mathbf{x}_{\text{center}}(t)$), paired with coarse regional **HARMONIE-AROME** NWP grids $\mathbf{U}_{\text{NWP}} \in \mathbb{R}^{64\times 64\times 6}$. PhyCAST learns the operator:

$$f_\theta:\Bigl(\mathbf{x}_{\text{center}}(t-H+1:t),\;\mathbf{U}_{\text{NWP}}(t:t+\tau_{\max}),\;\{\mathbf{c}_i\}_{i=1}^{N},\;\mathcal{G}_{\text{orchard}}\Bigr) \mapsto \{\hat{\mathbf{r}}_i(t+\tau)\}_{i=1}^{N}$$

where $\hat{\mathbf{r}}_i(t+\tau) = [\hat{y}_{\text{frost},i},\ \hat{y}_{\text{scab},i},\ \hat{y}_{\text{water},i}]^\top$ up to $\tau_{\max} = 96\text{ h}$.

**Code location:** `backend/config.py` (`ORCHARD_TREES`, `PHENOLOGY_TABLE`, `compute_dem_features`).

---

## 2. Thermodynamics & Phenological Conditioning

### 2.1 Magnus Dew Point & Vapour Pressure Deficit
Using the Alduchov & Eskridge (1996) coefficients ($a = 17.625$, $b = 243.04^\circ\text{C}$):

$$\gamma(T, \text{RH}) = \ln\!\frac{\text{RH}}{100} + \frac{aT}{b+T}, \qquad T_d = \frac{b\,\gamma(T,\text{RH})}{a - \gamma(T,\text{RH})}$$

$$e_s(T) = 6.1094 \exp\!\left(\frac{aT}{b+T}\right)\text{ hPa}, \qquad \text{VPD} = e_s(T)\left(1 - \frac{\text{RH}}{100}\right)$$

### 2.2 Species-Specific GDD Phenophases
Each species accumulates Growing Degree Days above its biological base temperature $T_{\text{base},k}$ (e.g., $3.5^\circ\text{C}$ for Apricot, $4.5^\circ\text{C}$ for Apple), mapping into 7 discrete phenophases (`Dormant` → `Silver Tip` → `Green Tip` → `Pink / White Bud` → `Full Bloom` → `Petal Fall` → `Fruit Set`). Each phenophase defines a lethal bud frost threshold $\theta_{\text{frost}}(\phi_i)$ (e.g., $-2.2^\circ\text{C}$ for Apple at Full Bloom, $-1.6^\circ\text{C}$ for Apricot at Full Bloom).

**Code location:** `backend/physics.py` (`compute_dew_point`, `compute_vpd`, `compute_hydrostatic_pressure`, `get_phenophase`, `mills_required_wetness_hours`).

---

## 3. Stage 1 — Self-Supervised Masked Sensor Signal Modeling (MSSM)

To exploit the raw metal-oxide gas resistance $R_{\text{gas}}$ without making unverified VOC claims, the 4 channels are standardized using a $\log_{10}$ transform on $R_{\text{gas}}$:

$$\tilde{x}_c(s) = \frac{\phi_c(x_c(s)) - \mu_c}{\sigma_c}, \qquad \phi_c = \begin{cases}\log_{10}, & c = R_{\text{gas}} \\ \text{id}, & \text{otherwise}\end{cases}$$

During pretraining, each `(step, channel)` entry is independently masked with probability $\rho = 0.25$ and replaced by a learnable mask token. A lightweight temporal Transformer encoder (`MSSMEncoder`, 45K params — TinyML-compatible at 180 KB INT8) minimizes masked MAE:

$$\mathcal{L}_{\text{MSSM}} = \frac{1}{|\mathcal{M}|}\sum_{(s,c)\in\mathcal{M}} \bigl|\hat{x}_c(s) - \tilde{x}_c(s)\bigr|$$

**Code location:** `backend/models.py` (`MSSMEncoder`).

---

## 4. Stage 2 — Physics-Informed 2D Fourier Neural Operator (FNO)

The FNO learns a resolution-invariant operator in spectral space via iterative updates:

$$v_{l+1}(\mathbf{r}) = \sigma\!\Bigl(W_l v_l(\mathbf{r}) + \mathcal{K}_l[v_l](\mathbf{r})\Bigr)$$

where $\mathcal{K}_l$ multiplies low-frequency 2D FFT modes by complex-valued learned weights (`SpectralConv2d`). The continuous field $v_L$ is queried at each tree location $\mathbf{p}_i$ (`F.grid_sample`) and corrected with DEM topography:

$$\mathbf{m}_i(t+\tau) = \text{Proj}\bigl(v_L(\mathbf{p}_i)\bigr) + \text{MLP}_{\text{elev}}\bigl(\mathbf{p}_i, \text{DEM}(\mathbf{p}_i)\bigr)$$

producing $\mathbf{m}_i = [\widehat{T}_i, \widehat{\text{RH}}_i, \widehat{P}_i, \widehat{u}_i, \widehat{v}_i, \widehat{T}_{d,i}, \widehat{\text{VPD}}_i]^\top$. Three physical penalties regularize the FNO:

$$\mathcal{L}_{\text{phys}} = \lambda_1\,\mathbb{E}\!\left[\max(0, \widehat{T}_{d,i} - \widehat{T}_i)^2\right] + \lambda_2\,\mathbb{E}\!\left[\max(0, \widehat{T}_{d,i} - T_d^{\text{NWP}} - \delta_d)^2\right] + \lambda_3\,\mathbb{E}\!\left[(\widehat{P}_i - P_i^{\text{hyd}})^2\right]$$

1. **Hard thermodynamic ceiling:** Dew point cannot exceed air temperature ($\widehat{T}_d \le \widehat{T}$).
2. **Soft moisture conservation:** Local dew point cannot wildly exceed regional NWP dew point beyond tolerance $\delta_d$.
3. **Hydrostatic balance:** Local pressure must align with barometric height $P_i^{\text{hyd}} = \text{MSLP}^{\text{NWP}}\exp(-g z_i / (R_d \widehat{T}_i))$.

**Code location:** `backend/models.py` (`SpectralConv2d`, `PhysicsInformedFNO2d`).

---

## 5. Stage 3 — Species-Conditional Wind-Directed Graph Transformer

### 5.1 Dynamic Wind-Directed Orchard Graph
Using the FNO-downscaled wind vectors $\mathbf{w}_i = [\hat{u}_i, \hat{v}_i]^\top$, each tree connects to its $k=4$ nearest spatial neighbors (computed via `scipy.spatial.cKDTree`) with directional advection weights (message flows from upwind $j \to i$):

$$\overline{\mathbf{w}}_{ij} = \tfrac{1}{2}(\mathbf{w}_i + \mathbf{w}_j), \qquad \text{WindAlign}_{j\to i} = \max\!\left(0, \frac{(\mathbf{p}_i - \mathbf{p}_j)\cdot\overline{\mathbf{w}}_{ij}}{\|\mathbf{p}_i - \mathbf{p}_j\|\,\|\overline{\mathbf{w}}_{ij}\| + \epsilon}\right)$$

$$\mathbf{A}_{ij} = \exp\!\left(-\frac{\|\mathbf{p}_i - \mathbf{p}_j\|^2}{2\sigma^2}\right)\text{WindAlign}_{j\to i} \quad (\text{with self-loop } \mathbf{A}_{ii}=1)$$

### 5.2 Phenology-Adaptive Layer Normalisation (AdaLN) & Graph Attention
Each block interleaves:
1. **Causal Temporal Multi-Head Attention** over concatenated `[History H | Forecast F]` tokens.
2. **Wind-Biased Graph Message Passing** across trees with $\log(\mathbf{A}_{ij} + \epsilon_A)$ added to the dot-product attention logits.
3. **AdaLN Modulation** conditioned on phenophase embedding $\phi_i$: $\text{AdaLN}(\mathbf{h};\phi_i) = (1+\bm{\gamma}(\phi_i))\odot \text{LN}(\mathbf{h}) + \bm{\beta}(\phi_i)$.

### 5.3 Cross-Species Domain-Adversarial Training (GRL)
To transfer risk representations from abundant Apple/Pear to rare Apricot/Plum (only 2 trees each), a Gradient Reversal Layer multiplies gradients from the species classifier $g_s(\bar{\mathbf{h}}_i)$ by $-\eta(q)$ during backpropagation:

$$\eta(q) = \eta_{\max}\left(\frac{2}{1 + e^{-10q}} - 1\right), \quad q \in [0, 1]$$

The compound end-to-end training loss combines all objectives:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \alpha\,\mathcal{L}_{\text{phys}} + \beta\,\mathcal{L}_{\text{adv}} + \gamma\,\mathcal{L}_{\text{aux}}$$

**Code location:** `backend/models.py` (`AdaLN`, `GraphAwareTransformerBlock`, `GradientReversalLayer`, `PhyCASTModel`) and `backend/trainer.py` (`TrainingManager`).

---

## 6. Probabilistic Verification & Statistical Significance

* **Binary Risks (Frost & Water Stress):** Brier Score ($\text{BS}$), Brier Skill Score ($\text{BSS} = 1 - \text{BS}/\text{BS}_{\text{ref}}$), exact rank-based **AUC-ROC**, and **Expected Calibration Error (ECE)**.
* **Continuous Distributional Risk (Apple Scab GMM):** Closed-form analytical **Continuous Ranked Probability Score (CRPS)** for an $M$-component Gaussian Mixture (Grimit et al., 2006; Gneiting & Raftery, 2007):

$$\text{CRPS}(F, y) = \sum_m \pi_m A(y - \mu_m, \sigma_m^2) - \frac{1}{2}\sum_{m,n} \pi_m \pi_n A(\mu_m - \mu_n, \sigma_m^2 + \sigma_n^2)$$

where $A(\mu, \sigma^2) = 2\sigma\,\varphi(\mu/\sigma) + \mu\bigl(2\Phi(\mu/\sigma) - 1\bigr)$.

* **Significance Testing:** Two-sided **Diebold–Mariano (1995)** test using the **Newey–West (1987)** Bartlett-kernel HAC long-run variance with lag $h = \lfloor 4(T/100)^{2/9} \rfloor$.

**Code location:** `backend/metrics.py` (`gmm_crps`, `gmm_pdf`, `gmm_quantiles`, `auc_roc`, `expected_calibration_error`, `diebold_mariano_test`).

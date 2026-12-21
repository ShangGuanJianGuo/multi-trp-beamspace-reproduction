# V12-WCL Final: Budget-Aware Federated Mixture-of-Experts for Distributed Multi-TRP Interference Coordination

Paper-ready final freeze of **BudgetPhysMoE (V12-WCL)** with exact forward-hook MAC verification (`0.0`-MAC discrepancy), 100% NumPy/PyTorch cascade action parity, strict out-of-range Regime I filtering, matched-unit (`24/25/26`) finite-horizon opportunity-cost tables, strictly unconfounded ablation families, and pure-NumPy read-only verification.

## Quick Verification (Read-Only, Zero PyTorch Required for Stats Audit)

```bash
python verify_v12.py --check
```

- Verifies SHA-256 of every tracked file against `SHA256.json` (plus all 6 sibling immutable archives when run inside the full development workspace).
- Verifies strict disjointness of all dev seeds vs. unseen confirmation seeds (`900000..900031`, `920000..920015`).
- Independently recomputes ALL statistical families from `results/confirm_raw_v12.npz` using pure NumPy/SciPy (`stats_v12.py`) to `< 1e-10`.
- Automatically runs `unit_tests_v12.py` (including live `nn.Linear` forward-hook `0`-MAC parity & 100% NumPy==PyTorch cascade parity) when PyTorch is installed.

## File Structure

### Core Physics, Protocol, Budget & Model Modules
- `phy_world_v11.py` — 4x4 wrap-around 16-TRP, 12-antenna, 3.5 GHz Multi-TRP physical world (Cholesky channel aging, 4 regions, hidden congestion/guard heterogeneity, two-shock dynamic schedules).
- `spatial_v11.py`, `power_v11.py`, `exchange_v11.py` — Local precoding, coupled-SINR power protection LP (`ext_slack = 0.000`), exact 24-bit request codec, and unified 0/1/2-bit receipt billing.
- `frontend_v11.py` — Actionable candidate selection, threshold-exact 8-bit `floor(se * 16)` quantization (`>= 24 <=> se >= 1.5`), physics-inspired margin features, and zero-MAC `group_cal` $\hat{\eta}_b$.
- `adapter_budget_v11.py` — Order-invariant `OnlinePeerAdapterV4` (per-elapsed-slot prior-reverting forgetting, explicit `src_ids`), per-TRP token-bucket policer, and `LocalBellmanTable` (`unit=24/25/26`, Credit-Only, Single-Only, unified `discount=0.96`).
- `rules_v11.py` — Strong 1-bit heuristic baselines (`Rule_Single`, `Rule_Adapt`, `Rule_TunedDual`, `Rule_Reserve2`) and 3-way bystander protection accounting.
- `models_v11.py` — `BudgetPhysMoE` (cached 1st-neighbor reuse + exact `2x e_proj` MAC ledger + canonical `numpy_cascade_infer_one()`), `DenseCrossingNet`, and `LogisticCrossingModel`.
- `train_and_eval_v11.py` — Stabilized IPW-BCE federated training (`expert_weighted`, `fedavg`, `head_ft`, `local_private`) and unified Regime I / Regime II / Dynamic evaluator.
- `stats_v12.py` — Pure NumPy/SciPy paired nonparametric statistics (NaN-safe, bootstrap CI, random/exhaustive sign-flip permutation, Holm-Bonferroni).

### Pipeline & Audit Scripts
1. `unit_tests_v12.py` — 6 unit, hook-MAC (`0`-diff), NumPy==PyTorch parity, order-invariance & Bellman exactness tests.
2. `step0_v10_1_modular_audit.py` — *(Optional historical diagnostic; requires external V10.1 sibling weights.)*
3. `step1_protocol_and_baselines.py` — Dev protection lock (`ext_slack=0`), Rank-2 audit, `Rule_TunedDual` tuning, and Regime I/II crossover.
4. `collect_dev_data_v11.py` — Dev actionable causal dataset collector (`100000..100127`).
5. `step2_final_gates_v11.py`, `step3_distill_and_ablations.py`, `step3b_upgrade_sparse_gate.py` — 4-fold LoTP expert training, ablation checkpoints, and unified two-stage cascade gate distillation & latency benchmark.
6. `step1_v12_dev_prep.py` — Dev-only fitting of `unit=24/25/26`, Credit-Only & Single-Only Bellman tables, dev-optimal FixedPrice tuning (`220000..220015`), full-interval `[0, 1.78)` 4-fold calibration, and P0-1 latency/parity audit.
7. `step2_v12_confirm_final.py` — One-shot unseen confirmation on 32 primary + 16 dynamic layouts (`900000..900031`, `920000..920015`).
8. `figures_v12.py` — Generates publication-grade PDF + PNG figures in `results/figures/`.
9. `verify_v12.py` — Read-only SHA-256, seed-disjointness, pure-NumPy statistical recomputation, and unit-test auditor.

### Reports & Outputs
- `FINAL_AUDIT_REPORT_V12.md` — Complete quantitative audit, discriminator tables, controlled ablations, protection decomposition, and explicit boundaries.
- `results/confirmation_results_v12.json` & `results/confirm_raw_v12.npz` — Frozen unseen confirmation results and raw per-layout arrays.
- `results/figures/fig{1,2,3}_*.{pdf,png}` — Publication figures.
- `SHA256.json` — Complete SHA-256 manifest.

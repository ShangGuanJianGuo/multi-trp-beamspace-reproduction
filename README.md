# V11-WCL: Budget-Aware Federated Mixture-of-Experts for Distributed Multi-TRP Interference Coordination

Reproducible codebase, weight-free reproducible code, unseen confirmation data, figures, and read-only cryptographic audit for **BudgetPhysMoE (V11-WCL)**.

## Quick Verification (Read-Only)

Run the standalone integrity, archive, seed-disjointness, independent statistical recomputation, and unit-test auditor (never mutates any manifest):

```bash
python verify_v11.py --check
```

## File Structure

### Core Physics, Protocol, Budget & Model Modules
- `phy_world_v11.py` — 4x4 wrap-around 16-TRP, 12-antenna, 3.5 GHz Multi-TRP physical world with exact Cholesky channel aging, 4 heterogeneity regions, hidden backhaul congestion / helper-guard heterogeneity, and two-shock dynamic schedules.
- `spatial_v11.py`, `power_v11.py`, `exchange_v11.py` — Local precoding, coupled-SINR power protection LP (`ext_slack = 0.000`), exact 24-bit request codec, and unified 1-bit (`25/50` bit) / 2-bit (`26/52` bit) receipt billing.
- `frontend_v11.py` — Actionable candidate selection, exact 8-bit `floor(se * 16)` threshold quantization (`codeword >= 24 <=> se >= 1.5`), closed-form Gaussian SINR-aging Z-score cues, and zero-MAC `group_cal` $\hat{\eta}_b$ estimator.
- `adapter_budget_v11.py` — `OnlinePeerAdapterV4` (explicit `src_ids` indexing, per-elapsed-slot exponential forgetting toward prior mean, Dual-CB `(origin_slot, src, req_id)` pairing, `ack1` / `ack1_fix3` / `status2` / `quality2`), per-TRP token-bucket policer, and exact 6-step `LocalBellmanTable` DP.
- `rules_v11.py` — Strong 1-bit/2-bit heuristic baselines (`Rule_Single`, `Rule_Adapt`, `Rule_TunedDual`, `Rule_Reserve2`).
- `models_v11.py` — Physics-anchored LoTP `BudgetPhysMoE` (Local survival head, Single-CB expert, Fréchet-bounded 4-state Dual-CB expert, Two-Stage Binary Cascade Sparse Gate with zero-miss pruning), `Dense_Param`, `Dense_Compute`, `Logistic`, and `NeuralFedPer`.
- `train_and_eval_v11.py` — Stabilized IPW-BCE federated training (`expert_weighted`, `fedavg`, `neural_fedper`, `local_private`, 8-bit quantization ledger) and unified Regime I / Regime II / Dynamic evaluation engine.

### Pipeline & Audit Scripts (Execution Order)
1. `unit_tests_v11.py` — 5 core correctness & V10.1 `Local_Opt` parity unit tests.
2. `step0_v10_1_modular_audit.py` — V10.1 modular attribution on `800000..800015`.
3. `step1_protocol_and_baselines.py` — `ext_slack` scan, Rank-2 audit, `Rule_TunedDual` tuning, Regime I/II crossover, and receipt parity.
4. `collect_dev_data_v11.py` — Collects `results/dev_causal_train_v11.npz` (`56,940` actionable samples, 4 disjoint folds `100000..100127`).
5. `step2_final_gates_v11.py` — 4-fold LoTP training, 5-bin calibration gate, Bellman DP horizon lock (`H=6`), and B1/B2/B3 staged gates.
6. `step3_distill_and_ablations.py` & `step3b_upgrade_sparse_gate.py` — Zero-MAC `group_cal` check, Two-Stage Cascade Sparse Gate distillation (`tau_coord=0.45, tau_dual=0.55`), all 4-fold ablation checkpoints, dynamic forgetting tuning, and CPU latency benchmark.
7. `step4_confirm_unseen_v11.py` — One-shot frozen confirmation on 32 unseen primary layouts (`900000..900031`) and 16 unseen two-shock dynamic layouts (`920000..920015`).
8. `figures_v11.py` — Generates publication-grade IEEE WCL PDF + PNG figures in `results/figures/`.
9. `verify_v11.py` — Cryptographic SHA-256 verification across all 5 frozen archives + V11 + independent statistical recomputation.

### Reports & Outputs
- `FINAL_AUDIT_REPORT_V11.md` — Complete quantitative audit, ablation tables, protection decomposition, latency breakdown, and explicit limitations.
- `results/confirmation_results_v11.json` & `results/confirm_raw_v11.npz` — Frozen unseen confirmation metrics and raw per-layout arrays.
- `results/figures/fig{1,2,3}_*.{pdf,png}` — Publication figures.
- `SHA256.json` — Complete SHA-256 manifest of all V11 files.

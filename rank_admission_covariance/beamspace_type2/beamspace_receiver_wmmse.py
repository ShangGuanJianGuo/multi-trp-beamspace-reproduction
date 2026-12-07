"""Low-Dimensional Beamspace Receiver-Aware Guarded Two-Stage WMMSE Solver.

Operates natively in the L-dimensional orthonormal 2D-DFT Type-II beamspace
(B_l^H B_l = I_L, dims = 4 * L instead of 4 * 32 = 128), achieving exact
mathematical equivalence for power constraints and effective received fields
while cutting Cholesky linear-solve dimensions from 64x64 to (2L)x(2L).

Pipeline per window:
1. Build wideband orthonormal Type-II beamspace bases B_l (32 x L) per TRP.
2. Project causal dual-history predicted channels & prior wave into L-beamspace.
3. Build candidate bank (unchanged + per-UE beamspace updates & 1-step noisy
   receiver previews) and run QoS-aware MILP initial assignment.
4. Run up to ``iterations`` rounds of Two-Stage Restore-then-Refine WMMSE:
   - Stage A (infeasible): boxed rate duals (soft_step = L1 QoS deficit repair).
   - Stage B (feasible): hard rate duals maximizing worst-hypothesis weak-UE SE.
   - Line search quantizes low-dimensional Type-II coefficients C to FP16,
     enforces per-band and per-station energy caps, and re-evaluates actual
     noisy-DMRS virtual receiver rates before accepting any step.
5. Serialize & byte-exact deserialize the Type-II packet (wideband beam indices
   + FP16 beamspace coefficients), reconstruct W_l = B_l C_l, and evaluate on
   the untouched real noisy-DMRS data channel.
"""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import Bounds, LinearConstraint, milp
import warnings

TRAJ_DIR = Path(__file__).resolve().parents[1] / "trajectory_refinement"
if str(TRAJ_DIR) not in sys.path:
    sys.path.insert(0, str(TRAJ_DIR))

import frequency_rank_study as freq  # noqa: E402
import noisy_receiver_wmmse as rx  # noqa: E402
import receiver_aware_rank_study as rank_study  # noqa: E402
import restoring_wmmse as restore  # noqa: E402

import codebook_2d_dft as cb  # noqa: E402


solver = rx.solver
phy = rx.phy
adjoint = rx.adjoint
BLOCKS = rank_study.BLOCKS


def beamspace_samples(
    view,
    beam_channels: list[np.ndarray],
    pilots: np.ndarray,
    interval: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten L-dimensional beamspace channels over ``interval`` with common virtual DMRS draws.

    Returns:
        expanded: (H, n_bands, n_samples * draws, 8, 4 * L)
        noise:    (n_bands, n_samples * draws, 4, 2, 8)
    """
    blocks = view.ctx.blocks
    begin, end = interval
    # beam_channels[h]: (8, 48, 4, 4, 2, L)
    flattened = []
    for h in beam_channels:
        sl = h[begin:end, blocks]  # (dt, n_bands, rb_per_band, U, TRP, RX, L)
        # Reorder to (n_bands, dt, rb_per_band, U, RX, TRP, L)
        sl = sl.transpose(1, 0, 2, 3, 5, 4, 6)
        n_bands = sl.shape[0]
        n_trps, n_beams = sl.shape[-2], sl.shape[-1]
        flattened.append(sl.reshape(n_bands, -1, phy.USERS * phy.RX, n_trps * n_beams))
    selected = np.asarray(flattened)
    expanded = np.repeat(selected, pilots.shape[2], axis=2)
    noise = pilots[begin:end, blocks].swapaxes(0, 1)
    return expanded, noise.reshape(len(blocks), -1, *pilots.shape[-3:])


def beamspace_support(view, rank: np.ndarray, n_beams: int) -> tuple[np.ndarray, np.ndarray]:
    """Role & rank legality mask and TRP ownership matrix in L-dimensional beamspace."""
    n_users, n_sites = view.ctx.online.roles.shape
    streams = phy.RX * n_users
    owners = np.repeat(np.eye(n_sites), n_beams, axis=0)  # (4*L, 4)
    roles = view.ctx.online.roles.T.repeat(n_beams, axis=0).repeat(phy.RX, axis=-1)  # (4*L, 8)
    rank_mask = (np.arange(phy.RX) < rank[..., None]).reshape(*rank.shape[:2], streams)
    legal = roles[None, None] & rank_mask[..., None, :]
    return legal, owners


def fp16_beam_round(coeff: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Quantize Type-II beamspace coefficients C to FP16 and enforce exact power caps.

    Because B_l is orthonormal (B_l^H B_l = I_L), per-band power sum(|C|^2) and
    whole-window station power sum_b(|C|^2) are strictly identical to full-port power.
    """
    rounded = freq.fp16(coeff)
    # Per-band peak <= 1.0 and per-station window sum <= cap
    band_e = (np.abs(rounded) ** 2).sum(axis=(-2, -1))  # (..., n_bands, n_sites)
    scale_peak = np.minimum(1.0, np.sqrt(1.0 / np.maximum(band_e, 1e-30)))
    clipped = rounded * scale_peak[..., None, None]
    win_e = (np.abs(clipped) ** 2).sum(axis=(-4, -2, -1))  # (..., n_sites)
    scale_win = np.minimum(1.0, np.sqrt(cap / np.maximum(win_e, 1e-30)))
    clipped = clipped * scale_win[..., None, :, None, None]
    changed = np.any(np.abs(clipped - rounded) > 5e-9, axis=(-2, -1), keepdims=True)
    return freq.fp16(np.where(changed, clipped * 0.999, rounded))


def beamspace_preview(
    view,
    models: list[tuple[np.ndarray, np.ndarray]],
    coeff: np.ndarray,
    rank: np.ndarray,
    profile: np.ndarray,
) -> np.ndarray:
    """One-step receiver-aware WMMSE preview natively in L-dimensional beamspace."""
    n_beams = coeff.shape[-2]
    legal, owners = beamspace_support(view, rank, n_beams)
    shape = coeff.shape
    base = coeff.reshape(*shape[:2], -1, shape[-1])
    ridge = solver.RIDGE
    result = np.zeros_like(base)
    diagonal = np.arange(base.shape[-2])
    supports = solver.common_support(legal)
    for block, (model, anchor, mask) in enumerate(zip(models, base, rank)):
        bound = rx.ReceiverBound(model, anchor, mask, 1.0)
        weights = np.broadcast_to(profile / len(model[0]), bound.constant.shape)
        kernel = np.einsum("hu,hubij->bij", weights, bound.quadratic, optimize=True)
        kernel[:, diagonal, diagonal] += ridge
        rhs = np.einsum("hu,hubij->bij", weights, bound.linear, optimize=True) + ridge * anchor
        for t, band, indices, streams in supports:
            if t != block:
                continue
            factor = cho_factor(kernel[band][np.ix_(indices, indices)], lower=True, check_finite=False)
            axes = np.ix_(indices, streams)
            result[block, band][axes] = cho_solve(factor, rhs[band][axes], check_finite=False)
        result[block] = solver.caps(result[block], owners, view.cap)
    return fp16_beam_round(result.reshape(shape), view.cap)


def beamspace_optimize(
    view,
    models: list[tuple[np.ndarray, np.ndarray]],
    initial_coeff: np.ndarray,
    rank: np.ndarray,
    prefix: np.ndarray,
    references: np.ndarray,
    config: dict,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Two-stage Restore-then-Refine WMMSE natively in L-dimensional beamspace.

    Stage A (infeasible): soft_step with boxed rate duals (L1 QoS deficit recovery).
    Stage B (feasible):   solve_bounded with hard duals maximizing min_h R_{h, weak}.
    Every line-search trial quantizes C to FP16, enforces exact caps, and
    re-evaluates actual noisy-DMRS virtual receiver rates.
    """
    n_beams = initial_coeff.shape[-2]
    legal, owners = beamspace_support(view, rank, n_beams)
    original_shape = initial_coeff.shape
    coeff = fp16_beam_round(initial_coeff.copy(), view.cap)
    beam = coeff.reshape(*coeff.shape[:2], -1, coeff.shape[-1])
    shares = [(b - a) * view.post / 8.0 for a, b in solver.BLOCKS]
    weak = view.ctx.weak
    target = restore.floors(references, weak)
    peers, floor, mean_floor = target
    adjusted = (peers, floor - prefix[:, peers], mean_floor - prefix.mean(-1))

    def rates(x: np.ndarray) -> np.ndarray:
        return prefix + sum(
            s * rx.per_band(model, w, ranks).mean(1)
            for s, model, w, ranks in zip(shares, models, x, rank)
        )

    def deficit(value: np.ndarray) -> float:
        violation = np.maximum(-restore.margins(value, target), 0.0)
        return float(violation.sum() + violation[:, -1].sum())

    t0 = perf_counter()
    state = rates(coeff)
    m0 = restore.margins(state, target)
    trace = [
        dict(
            iter=0,
            stage="init",
            feasible=restore.feasible(state, target),
            deficit=deficit(state),
            min_weak=float(state[:, weak].min()),
            min_peer_margin=float(m0[:, :-1].min()),
            min_mean_margin=float(m0[:, -1].min()),
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        )
    ]

    warm, was_feasible = None, False
    for it in range(1, int(config["iterations"]) + 1):
        hard = restore.feasible(state, target)
        if hard != was_feasible:
            warm, was_feasible = None, hard
        weights = (state[:, weak] <= state[:, weak].min() + 0.03).astype(float)
        weights /= weights.sum()
        bounds = [rx.ReceiverBound(h, v, r, s) for h, v, r, s in zip(models, beam, rank, shares)]
        if hard:
            update, warm = solver.solve_bounded(
                bounds, beam, legal, owners, weak, adjusted[1], adjusted[2], view.cap, weights, warm
            )
        else:
            update, warm = restore.soft_step(
                bounds,
                beam,
                legal,
                owners,
                weak,
                adjusted,
                view.cap,
                config["repair_weak_weight"] * weights,
                config,
                warm,
            )
        current_deficit = deficit(state)
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = fp16_beam_round((beam + fraction * (update - beam)).reshape(original_shape), view.cap)
            measured = rates(trial)
            legal_rate = restore.feasible(measured, target)
            if hard:
                accept = legal_rate and measured[:, weak].min() > state[:, weak].min() + 1e-7
            else:
                accept = legal_rate or deficit(measured) < current_deficit - 1e-7
            if accept:
                coeff, state = trial, measured
                beam = coeff.reshape(beam.shape)
                mg = restore.margins(state, target)
                trace.append(
                    dict(
                        iter=it,
                        stage="refine" if hard else "restore",
                        step=fraction,
                        feasible=legal_rate,
                        deficit=deficit(state),
                        min_weak=float(state[:, weak].min()),
                        min_peer_margin=float(mg[:, :-1].min()),
                        min_mean_margin=float(mg[:, -1].min()),
                        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
                    )
                )
                break
        else:
            break

    assert not np.any(beam[~legal]), "Beamspace coefficients leaked outside serving role/rank mask!"
    return coeff, state, trace


def _project_preserve_power(wave: np.ndarray, bases: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Project full-port wave into L-beamspace and rescale per (block, band, TRP) to retain power."""
    raw = cb.project_wave_to_beamspace(wave, bases)
    orig_e = (np.abs(wave) ** 2).sum(axis=(-2, -1))
    proj_e = (np.abs(raw) ** 2).sum(axis=(-2, -1))
    gain = np.sqrt(np.divide(orig_e, np.maximum(proj_e, 1e-30), out=np.ones_like(orig_e), where=proj_e > 1e-24))
    gain = np.minimum(gain, 1.35)  # Prevent over-amplifying tiny truncated components
    return fp16_beam_round(raw * gain[..., None, None], cap)


def make_beamspace_bank(
    view,
    models: list[tuple[np.ndarray, np.ndarray]],
    full_channels: list[np.ndarray],
    bases: np.ndarray,
    prior_wave: np.ndarray,
    rank: np.ndarray,
    prefix: np.ndarray,
    service_refs: np.ndarray,
    arm: str = "locked",
) -> dict[str, np.ndarray]:
    """Generate Type-II beamspace candidate bank (seed + per-UE edits + 1-step previews).

    Uses the exact same causal single-UE direction/rank proposals as full-port
    ``receiver_aware_rank_study.py`` projected onto the orthonormal L-beamspace
    with power restoration, then runs 1-step noisy-receiver previews natively
    in L-dimensional beamspace.
    """
    n_beams = bases.shape[-1]
    prior_wave = freq.half_round(prior_wave, view.cap)
    base_coeff = _project_preserve_power(prior_wave, bases, view.cap)

    occupied = prefix + 3.0 * view.post / 8.0 * sum(
        rx.per_band(m, c, r).mean(1) for m, c, r in zip(models, base_coeff, rank)
    )
    weak = view.ctx.weak
    peer, floor, _ = restore.floors(service_refs, weak)
    prioritize = np.ones(rank.shape[-1])
    prioritize[peer] += np.clip((floor - occupied[:, peer]).max(0) + 0.18, 0.0, 0.8) * 3.0
    target = prioritize.copy()
    target[weak] = 4.0
    profiles = (prioritize, target)

    seeds: list[tuple[np.ndarray, np.ndarray]] = [(base_coeff, rank)]
    if arm == "joint":
        dummy_pilots = np.zeros((8, view.ctx.blocks.size, 1, 4, 2, 8))
        full_models = [rx.samples(view, full_channels, dummy_pilots, iv)[0] for iv in BLOCKS]
        ch_arr = np.asarray(full_models)
        neighbor, updated_rank = freq.moves.possible_edits(view, prior_wave, rank, ch_arr, freq.preceding.TUNING)
        for u in range(rank.shape[-1]):
            sl = slice(2 * u, 2 * u + 2)
            changed, tags = prior_wave.copy(), rank.copy()
            changed[..., sl], tags[..., u] = neighbor[..., sl], updated_rank[..., u]
            seeds.append((_project_preserve_power(changed, bases, view.cap), tags))
    else:
        # Fast locked-rank arm: add peer-prioritized & weak-prioritized beamspace seeds
        p_peer = prioritize.copy()
        p_peer[weak] = 0.5
        p_weak = np.ones(rank.shape[-1])
        p_weak[weak] = 6.0
        for prof in (p_peer, p_weak):
            seeds.append((beamspace_preview(view, models, base_coeff, rank, prof), rank))

    coeffs, ranks = [], []
    for seed_c, tags in seeds:
        coeffs.append(seed_c)
        ranks.append(tags)
        for weights in profiles:
            coeffs.append(beamspace_preview(view, models, seed_c, tags, weights))
            ranks.append(tags)

    c_bank = np.stack(coeffs, axis=1)  # (2, n_cand, 12, 4, L, 8)
    r_bank = np.stack(ranks, axis=1)   # (2, n_cand, 12, 4)
    peak = (np.abs(c_bank) ** 2).sum(axis=(-2, -1))
    over = peak >= 1.0 + 2e-8
    if over.any():
        c_bank[over] = freq.fp16(0.999 * c_bank[over])
    rates = np.stack(
        [
            np.stack([rx.per_band(model, v, ls) for v, ls in zip(cs, ls_arr)], axis=1)
            for model, cs, ls_arr in zip(models, c_bank, r_bank)
        ]
    )  # (2, H, n_cand, 12, 4)
    return dict(coeffs=c_bank, ranks=r_bank, rates=rates, n_beams=n_beams)


def beamspace_seed_choice(
    view,
    bank: dict[str, np.ndarray],
    prefix: np.ndarray,
    service_refs: np.ndarray,
    n_beams: int,
    index_bits: int,
    budget: int,
) -> tuple[np.ndarray, int]:
    """QoS-aware MILP selecting initial beamspace candidate per (block, fine_subband)."""
    table, rank, coeff = bank["rates"], bank["ranks"], bank["coeffs"]
    t, h, a, b, users = table.shape
    weak = view.ctx.weak
    peers, floor, mean_floor = restore.floors(service_refs, weak)
    slots, dimensions = t * b, t * b * a
    sites = len(view.cap)

    value = table.transpose(1, 4, 0, 3, 2).reshape(h, users, dimensions) * (3.0 * view.post / 8.0 / b)
    mass = (np.abs(coeff) ** 2).sum(axis=(-2, -1)).transpose(0, 3, 2, 1)  # (t, sites, b, a)
    energy = np.zeros((t * sites, dimensions))
    for q in range(t):
        energy[q * sites : (q + 1) * sites, q * b * a : (q + 1) * b * a] = mass[q].reshape(sites, -1)

    serving_per_ue = view.ctx.online.roles.sum(1)
    wire_per_cand = (rank * serving_per_ue).sum(-1) * 32 * n_beams  # (t, a, b)
    wire = wire_per_cand.transpose(0, 2, 1).reshape(1, dimensions) / 1000.0
    index_overhead = 8 * ((sites * n_beams * index_bits + 7) // 8)
    avail_wire = max((budget - freq.bit_header(view) - index_overhead) / 1000.0, 0.0)

    base = np.vstack((np.kron(np.eye(slots), np.ones((1, a))), energy, wire))
    service = np.concatenate((value[:, peers], value.mean(1, keepdims=True)), axis=1).reshape(h * users, dimensions)
    need = np.column_stack((floor - prefix[:, peers], mean_floor - prefix.mean(-1))).ravel()
    matrix = np.block([[base, np.zeros((len(base), len(need)))], [service, np.eye(len(need))]])
    lower = np.r_[np.ones(slots), np.zeros(len(energy) + 1), need]
    upper = np.r_[np.ones(slots), np.tile(view.cap, t) + 4e-8, avail_wire, np.full(len(need), np.inf)]
    penalty = np.tile([3.0] * (users - 1) + [7.0], h) / h

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*", category=RuntimeWarning)
        result = milp(
            np.r_[-value[:, weak].mean(0), penalty],
            integrality=np.r_[np.ones(dimensions), np.zeros(len(need))],
            bounds=Bounds(0, np.r_[np.ones(dimensions), np.full(len(need), np.inf)]),
            constraints=LinearConstraint(matrix, lower, upper),
            options=dict(threads=1, node_limit=1024, mip_rel_gap=1e-7),
        )
    if result.x is None:
        return np.zeros((t, b), dtype=int), int(result.status)
    z = np.r_[np.rint(result.x[:dimensions]), result.x[dimensions:]]
    if not ((matrix @ z >= lower - 1e-7) & (matrix @ z <= upper + 1e-7)).all():
        return np.zeros((t, b), dtype=int), int(result.status)
    return z[:dimensions].reshape(t, b, a).argmax(-1), int(result.status)


def design_beamspace_plan(
    view,
    channels: list[np.ndarray],
    pilots: np.ndarray,
    prior_wave: np.ndarray,
    rank: np.ndarray,
    prefix: np.ndarray,
    refs: np.ndarray,
    budget: int,
    codebook: np.ndarray,
    n_beams: int,
    selection_mode: str,
    reserve: tuple[float, float],
    config: dict,
    arm: str = "locked",
) -> dict:
    """End-to-end strictly causal Type-II beamspace design for one window & configuration."""
    t_start = perf_counter()
    weak = view.ctx.weak
    roles = view.ctx.online.roles
    index_bits = cb.codebook_index_bits(codebook.shape[1])

    # 1. Strictly causal wideband Type-II beam selection per TRP
    bases, beam_indices, capture_stats = cb.select_trp_bases(
        codebook=codebook,
        channels=channels,
        roles=roles,
        weak=weak,
        n_beams=n_beams,
        mode=selection_mode,
        prior_wave=prior_wave,
    )
    ortho_err = cb.verify_unitary_bases(bases)

    # 2. Project dual-history predicted channels & prior wave into L-beamspace
    beam_ch = cb.project_channels_to_beamspace(channels, bases)
    models = [beamspace_samples(view, beam_ch, pilots, interval) for interval in BLOCKS]

    adjust = freq.port.BASE.field.trajectory.parent.guarded_references
    service = adjust(refs, weak, reserve)
    target = restore.floors(service, weak)

    # 3. Candidate bank + MILP initial selection
    bank = make_beamspace_bank(view, models, channels, bases, prior_wave, rank, prefix, service, arm=arm)
    base_coeff = _project_preserve_power(prior_wave, bases, view.cap)
    base_score = prefix + 3.0 * view.post / 8.0 * sum(
        rx.per_band(m, c, r).mean(1) for m, c, r in zip(models, base_coeff, rank)
    )

    choice, milp_status = beamspace_seed_choice(view, bank, prefix, service, n_beams, index_bits, budget)
    t_idx, b_idx = np.indices(choice.shape)
    tags = bank["ranks"][t_idx, choice, b_idx]
    start_coeff = fp16_beam_round(bank["coeffs"][t_idx, choice, b_idx], view.cap)

    # 4. Two-stage Restore-then-Refine WMMSE natively in L-beamspace
    refined_coeff, estimate, trace = beamspace_optimize(
        view, models, start_coeff, tags, prefix, service, config
    )

    # 5. Protection-first fallback to projected starting wave if refinement regressed
    def priority(score: np.ndarray) -> tuple[float, float]:
        miss = np.maximum(-restore.margins(score, target), 0.0)
        return -float(miss.sum() + miss[:, -1].sum()), float(score[:, weak].min())

    fallback = priority(estimate) < priority(base_score)
    if fallback:
        refined_coeff, estimate, tags = base_coeff, base_score, rank

    # Raw (unguarded) predicted margins on the 2 hypotheses for downstream pFedMoE features
    raw_target = restore.floors(refs, weak)
    raw_margins = restore.margins(estimate, raw_target)
    ref_weak = float(refs[:, :, weak].max(1).mean())
    pred_weak_gain = float(estimate[:, weak].mean() - ref_weak)

    elapsed_s = perf_counter() - t_start
    return dict(
        coeff=refined_coeff,
        rank=tags,
        bases=bases,
        beam_indices=beam_indices,
        index_bits=index_bits,
        n_beams=n_beams,
        ortho_err=ortho_err,
        capture_stats=capture_stats,
        forecast=estimate,
        raw_margins=raw_margins,
        pred_weak_gain=pred_weak_gain,
        model_qos=restore.feasible(estimate, target),
        raw_model_qos=restore.feasible(estimate, raw_target),
        fallback=fallback,
        milp_status=milp_status,
        trace=trace,
        elapsed_s=elapsed_s,
    )


def send_beamspace_packet(
    received_view,
    codebook: np.ndarray,
    beam_indices: list[list[int]],
    coeff: np.ndarray,
    rank: np.ndarray,
    budget: int,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Bit-exact Type-II beamspace serialization, deserialization, reconstruction & real scoring.

    Encodes ONLY:
    - role bitmap, rank labels, block schedule
    - wideband codebook beam indices (4 * L * index_bits)
    - FP16 low-dimensional beamspace coefficients C on active role/rank support

    Decodes from raw bytes, reconstructs B_l from codebook[:, indices], maps
    W_l = B_l @ C_l, verifies zero role violations and station energy caps,
    and evaluates on the exact untouched real noisy-DMRS data channel.
    """
    n_trps, n_beams = len(beam_indices), len(beam_indices[0])
    index_bits = cb.codebook_index_bits(codebook.shape[1])
    labels = rank.transpose(1, 0, 2)  # (12, 2, 4)
    atoms_c = fp16_beam_round(coeff, received_view.cap).transpose(1, 0, 2, 3, 4)  # (12, 2, 4, L, 8)
    roles = received_view.ctx.online.roles
    support = freq.transport.supported(roles, labels, n_beams)
    if np.any(atoms_c[~support] != 0):
        raise ValueError("Beamspace packet contains non-zero entries outside role/rank support!")
    if not np.isfinite(atoms_c).all() or not np.isin(labels, (0, 1, 2)).all():
        raise ValueError("Illegal beamspace coefficients or rank labels!")

    sequence = np.repeat(np.arange(2, dtype=np.uint8), 3)
    schedule = np.broadcast_to(sequence[:, None], (6, len(labels)))
    flat_idx = np.asarray(beam_indices, dtype=np.uint16).ravel()
    assert np.all((flat_idx >= 0) & (flat_idx < codebook.shape[1]))
    shifts = np.arange(index_bits - 1, -1, -1, dtype=np.uint16)
    idx_bits_packed = np.packbits(((flat_idx[:, None] >> shifts) & 1).astype(np.uint8).ravel())

    data = atoms_c[support]
    quantized = np.stack((data.real, data.imag), axis=-1).astype("<f2")
    parts = [
        np.packbits(roles.ravel()),
        np.packbits(np.stack((labels // 2, labels % 2), axis=-1).ravel()),
        np.packbits(schedule.ravel()),
        idx_bits_packed,
        quantized,
    ]
    packet = b"".join(x.tobytes() for x in parts)
    bits = 8 * len(packet)
    expected = cb.beamspace_packet_bits(roles, rank, n_beams, index_bits)
    if bits != expected:
        raise ValueError(f"Packet bit accounting mismatch: {bits} != {expected}")
    if bits > budget:
        raise ValueError(f"Beamspace packet {bits} bits exceeds budget {budget}")

    # Byte-exact deserialization at TRP receiver side
    raw = np.frombuffer(packet, dtype=np.uint8)
    o0 = len(parts[0])
    o1 = o0 + len(parts[1])
    o2 = o1 + len(parts[2])
    o3 = o2 + len(parts[3])
    rr = np.unpackbits(raw[:o0], count=roles.size).reshape(roles.shape).astype(bool)
    rk = np.unpackbits(raw[o0:o1], count=2 * labels.size).reshape(labels.shape + (2,))
    decoded_rank = 2 * rk[..., 0] + rk[..., 1]
    time_index = np.unpackbits(raw[o1:o2], count=schedule.size).reshape(schedule.shape)
    idx_raw = np.unpackbits(raw[o2:o3], count=n_trps * n_beams * index_bits).reshape(n_trps, n_beams, index_bits)
    decoded_idx = (idx_raw @ (2 ** np.arange(index_bits - 1, -1, -1))).tolist()

    np.testing.assert_array_equal(rr, roles)
    np.testing.assert_array_equal(decoded_rank, labels)
    np.testing.assert_array_equal(time_index, schedule)
    assert decoded_idx == beam_indices

    # Reconstruct orthonormal bases B_l from indices and expand W_l = B_l @ C_l
    decoded_bases = np.stack([cb.orthogonalize_indices(codebook, idxs) for idxs in decoded_idx], axis=0)
    content = np.frombuffer(packet, dtype="<f2", offset=o3).astype(np.float32).reshape(-1, 2)
    decoded_c = np.zeros_like(atoms_c)
    decoded_c[freq.transport.supported(rr, decoded_rank, n_beams)] = content[:, 0] + 1j * content[:, 1]
    decoded_w = cb.reconstruct_wave_from_beamspace(decoded_c, decoded_bases)

    # Exact power equality verification before wire scaling
    e_beam = (np.abs(decoded_c) ** 2).sum(axis=(-2, -1))
    e_port = (np.abs(decoded_w) ** 2).sum(axis=(-2, -1))
    np.testing.assert_allclose(e_beam, e_port, rtol=0, atol=1e-5)

    ids = np.arange(len(labels))[None]
    sent = freq.moves.wire_values(decoded_w[ids, time_index], received_view.cap)
    sent_rank = decoded_rank[ids, time_index]
    freq.ladder.previous.check_waves(sent, sent_rank, received_view.ctx)
    assert np.all(freq.ladder.energy(sent).sum(1) <= received_view.cap + 8e-8)

    # Exact untouched real noisy-DMRS data-channel evaluation
    values = [
        freq.ladder.timing.slot_rates(
            received_view.data[t : t + 1], received_view.noise[t : t + 1], received_view.ctx, w, r
        )[0]
        for t, w, r in zip(range(2, 8), sent, sent_rank)
    ]
    rate = received_view.prefix + received_view.post * np.asarray(values).sum(0) / 8.0
    return rate, bits, sent[[0, 3]]

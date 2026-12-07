"""3GPP Type-II 2D-DFT Beamspace Codebook and Strictly Causal Beam Selection.

Matches the exact 4x8 half-wavelength UPA geometry in ``phase_one_geometry.py``:
    antenna_xy = (np.indices((4, 8)).reshape(2, 32).T - [1.5, 3.5]) / 2

Provides:
- Legacy 1D-DFT codebook (32 beams, 5 bits/beam) for ablation.
- Orthogonal 2D-DFT codebook (4x8 = 32 beams, 5 bits/beam, exact unitary).
- Oversampled 3GPP Type-II 2D-DFT codebook (O1=2, O2=2 -> 128 beams, 7 bits/beam).
- Strictly causal beam-selection policies:
  1. Type-I single-beam selection (1 beam per serving UE per TRP).
  2. Classic Type-II total channel-energy Top-L selection.
  3. Role-aware Weak + Interference-Nulling + Prior-Anchored Top-L selection.
  4. Score-driven greedy orthogonal selection (for learned pFedMoE scorers).
- Exact unitary beamspace projection (H_beam = H @ B_l), reconstruction
  (W_l = B_l @ C_l), and bit-exact Type-II packet accounting.
"""

from __future__ import annotations

import math
import numpy as np


N1_DEFAULT = 4
N2_DEFAULT = 8
TX_PORTS = N1_DEFAULT * N2_DEFAULT  # 32


def build_dft_1d(n_ports: int = TX_PORTS) -> np.ndarray:
    """Legacy 1D-DFT unitary codebook of shape (n_ports, n_ports)."""
    idx = np.arange(n_ports)
    return np.exp(-2j * np.pi * np.outer(idx, idx) / n_ports) / math.sqrt(n_ports)


def _dft_axis(n_elem: int, oversample: int) -> np.ndarray:
    """Centered 1D oversampled DFT steering columns of shape (n_elem, n_elem * oversample)."""
    coords = np.arange(n_elem, dtype=float) - (n_elem - 1) / 2.0
    bins = np.arange(n_elem * oversample, dtype=float)
    return np.exp(2j * np.pi * np.outer(coords, bins) / (n_elem * oversample)) / math.sqrt(n_elem)


def build_dft_2d(
    n1: int = N1_DEFAULT,
    n2: int = N2_DEFAULT,
    o1: int = 1,
    o2: int = 1,
) -> np.ndarray:
    """2D-DFT codebook aligned with row-major (n1, n2) half-wavelength UPA.

    Returns array of shape (n1 * n2, n1 * o1 * n2 * o2) with unit-norm columns.
    When o1 == 1 and o2 == 1, the matrix is strictly unitary (D^H D = I).
    """
    d1 = _dft_axis(n1, o1)
    d2 = _dft_axis(n2, o2)
    return np.kron(d1, d2)


def codebook_index_bits(n_codewords: int) -> int:
    """Minimum integer bits needed to index ``n_codewords`` beams."""
    return int(math.ceil(math.log2(max(n_codewords, 2))))


def orthogonal_residual(vector: np.ndarray, basis: np.ndarray, tol: float = 1e-10) -> np.ndarray | None:
    """Two-pass Modified Gram-Schmidt orthogonalization against existing columns."""
    v = np.asarray(vector, dtype=complex).copy()
    if basis.shape[1] > 0:
        for _ in range(2):
            v = v - basis @ (basis.conj().T @ v)
    norm = float(np.linalg.norm(v))
    if norm < tol:
        return None
    return v / norm


def orthogonalize_indices(codebook: np.ndarray, indices: list[int] | np.ndarray) -> np.ndarray:
    """Reconstruct orthonormal basis B_l (TX, L) from codebook column indices."""
    n_ports = codebook.shape[0]
    used = np.empty((n_ports, 0), dtype=complex)
    for idx in indices:
        vec = orthogonal_residual(codebook[:, int(idx)], used)
        if vec is None:
            raise ValueError(f"Redundant codebook index {idx} produced zero residual.")
        used = np.column_stack((used, vec))
    return used


def greedy_orthogonal_select(
    codebook: np.ndarray,
    covariance: np.ndarray,
    n_beams: int,
) -> tuple[np.ndarray, list[int]]:
    """Select ``n_beams`` non-redundant columns maximizing captured quadratic energy.

    At each step k = 1..L, picks column m maximizing:
        (r_m^H * Cov * r_m) / ||r_m||_2^2
    where r_m is the component of codebook[:, m] orthogonal to previously selected beams.
    This guarantees an exactly orthonormal basis B (B^H B = I_L) even for oversampled
    codebooks, ensuring exact power preservation ||B C||_F^2 == ||C||_F^2.
    """
    n_ports, n_codewords = codebook.shape
    if n_beams < 1 or n_beams > n_ports:
        raise ValueError(f"n_beams must be in [1, {n_ports}], got {n_beams}")
    cov = 0.5 * (covariance + covariance.conj().T)
    used = np.empty((n_ports, 0), dtype=complex)
    indices: list[int] = []
    chosen_mask = np.zeros(n_codewords, dtype=bool)

    for _ in range(n_beams):
        pool = codebook if used.shape[1] == 0 else codebook - used @ (used.conj().T @ codebook)
        pnorm = np.sum(np.abs(pool) ** 2, axis=0)
        response = np.sum(pool.conj() * (cov @ pool), axis=0).real
        valid = (pnorm > 1e-10) & (~chosen_mask)
        score = np.where(valid, response / np.maximum(pnorm, 1e-30), -np.inf)
        k = int(np.argmax(score))
        vec = orthogonal_residual(codebook[:, k], used)
        if vec is None:
            # Deterministic fallback: pick any orthogonal remaining codeword
            for cand in range(n_codewords):
                if chosen_mask[cand]:
                    continue
                vec = orthogonal_residual(codebook[:, cand], used)
                if vec is not None:
                    k = cand
                    break
            if vec is None:
                raise RuntimeError("Codebook does not span enough independent directions.")
        used = np.column_stack((used, vec))
        chosen_mask[k] = True
        indices.append(k)
    return used, indices


def _causal_payload_channels(channels: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """Stack causal predicted channels over post-report payload slots (slots 2..7).

    Input ``channels`` from ``causal_fields`` is a list of H=2 arrays of shape
    (8, 48, 4, 4, 2, 32) = (slots, RB, UE, TRP, RX, TX).
    Returns array of shape (H, 6, 48, 4, 4, 2, 32).
    """
    arr = np.asarray(channels)
    if arr.ndim == 6:
        arr = arr[None]
    return arr[:, 2:8]


def _normalize_cov(mat: np.ndarray) -> np.ndarray:
    tr = float(np.trace(mat).real)
    return mat / max(tr, 1e-30)


def select_trp_bases(
    codebook: np.ndarray,
    channels: list[np.ndarray] | np.ndarray,
    roles: np.ndarray,
    weak: int,
    n_beams: int,
    mode: str = "role_aware",
    prior_wave: np.ndarray | None = None,
    weak_boost: float = 1.6,
    leak_weight: float = 0.35,
    prior_weight: float = 0.45,
) -> tuple[np.ndarray, list[list[int]], dict[str, float]]:
    """Select wideband Type-II beamspace bases B_l (32 x L) for each TRP l=0..3.

    Strictly causal: consumes only predicted channels, role mask, weak UE index,
    and optional prior causal precoder wave.

    Modes:
    - ``energy``: Classic Type-II total predicted channel energy Top-L.
    - ``role_aware``: Balances serving-UE energy (with weak-UE priority boost),
      non-serving interference-nulling covariance, and prior precoder angular span.
    - ``wide_null``: Higher interference-leakage weight (leak_weight=0.65) to
      allocate extra angular degrees of freedom for peer nulling.
    - ``type1``: Classic Type-I single strongest beam per serving UE per TRP
      (padded to ``n_beams`` only if needed, or exact serving count).
    """
    payload = _causal_payload_channels(channels)  # (H, 6, 48, U, TRP, RX, TX)
    _, _, _, n_users, n_trps, _, n_tx = payload.shape
    bases = np.zeros((n_trps, n_tx, n_beams), dtype=complex)
    all_indices: list[list[int]] = []

    total_energy = 0.0
    captured_energy = 0.0
    weak_total = 0.0
    weak_captured = 0.0
    leak_total = 0.0
    leak_captured = 0.0

    effective_leak = 0.65 if mode == "wide_null" else leak_weight

    for trp in range(n_trps):
        # Raw per-UE channel covariance at this TRP across hypotheses, slots, RBs, RX
        ue_covs = []
        for u in range(n_users):
            hu = payload[:, :, :, u, trp].reshape(-1, n_tx)
            ue_covs.append(hu.conj().T @ hu / max(len(hu), 1))
        total_cov = sum(ue_covs)

        if mode == "energy":
            target_cov = total_cov
            basis, idxs = greedy_orthogonal_select(codebook, target_cov, n_beams)
        elif mode in ("role_aware", "wide_null"):
            # True physical SNR-weighted channel covariance (preserves real power hierarchy
            # of strong serving & strong nearby interfering UEs, while giving weak UE a boost).
            ch_cov = np.zeros((n_tx, n_tx), dtype=complex)
            weak_scale = weak_boost if mode == "role_aware" else max(1.2, 0.7 * weak_boost)
            leak_scale = 1.0 if mode == "role_aware" else 1.8
            for u in range(n_users):
                if roles[u, trp]:
                    w_u = weak_scale if u == weak else 1.0
                else:
                    w_u = leak_scale
                ch_cov += w_u * ue_covs[u]
            target_cov = _normalize_cov(ch_cov)

            if prior_wave is not None and prior_weight > 0.0:
                # prior_wave: (blocks, bands, sites, ports, streams) -> W @ W^H (column outer product!)
                wp = prior_wave[:, :, trp].reshape(-1, n_tx, prior_wave.shape[-1])
                w_mat = wp.transpose(0, 2, 1).reshape(-1, n_tx)
                p_cov = w_mat.T @ w_mat.conj()
                if np.trace(p_cov).real > 1e-20:
                    target_cov = (1.0 - prior_weight) * target_cov + prior_weight * _normalize_cov(p_cov)

            basis, idxs = greedy_orthogonal_select(codebook, target_cov, n_beams)
        elif mode == "type1":
            # Pick 1 strongest beam per served UE (prioritizing weak UE first),
            # then fill remaining slots up to n_beams by residual total energy.
            used = np.empty((n_tx, 0), dtype=complex)
            idxs = []
            served = [u for u in range(n_users) if roles[u, trp]]
            served.sort(key=lambda u: (0 if u == weak else 1, -float(np.trace(ue_covs[u]).real)))
            for u in served:
                if used.shape[1] >= n_beams:
                    break
                pool = codebook if used.shape[1] == 0 else codebook - used @ (used.conj().T @ codebook)
                pnorm = np.sum(np.abs(pool) ** 2, axis=0)
                resp = np.sum(pool.conj() * (ue_covs[u] @ pool), axis=0).real
                score = np.where(pnorm > 1e-10, resp / np.maximum(pnorm, 1e-30), -np.inf)
                k = int(np.argmax(score))
                vec = orthogonal_residual(codebook[:, k], used)
                if vec is not None:
                    used = np.column_stack((used, vec))
                    idxs.append(k)
            while used.shape[1] < n_beams:
                pool = codebook if used.shape[1] == 0 else codebook - used @ (used.conj().T @ codebook)
                pnorm = np.sum(np.abs(pool) ** 2, axis=0)
                resp = np.sum(pool.conj() * (total_cov @ pool), axis=0).real
                score = np.where(pnorm > 1e-10, resp / np.maximum(pnorm, 1e-30), -np.inf)
                k = int(np.argmax(score))
                vec = orthogonal_residual(codebook[:, k], used)
                used = np.column_stack((used, vec))
                idxs.append(k)
            basis = used
        else:
            raise ValueError(f"Unknown beam selection mode: {mode}")

        bases[trp] = basis
        all_indices.append(idxs)

        # Strictly causal energy-capture diagnostics (for analysis & pFedMoE features)
        total_energy += float(np.trace(total_cov).real)
        captured_energy += float(np.trace(basis.conj().T @ total_cov @ basis).real)
        if roles[weak, trp]:
            weak_total += float(np.trace(ue_covs[weak]).real)
            weak_captured += float(np.trace(basis.conj().T @ ue_covs[weak] @ basis).real)
        for u in range(n_users):
            if not roles[u, trp]:
                leak_total += float(np.trace(ue_covs[u]).real)
                leak_captured += float(np.trace(basis.conj().T @ ue_covs[u] @ basis).real)

    stats = dict(
        energy_capture_total=captured_energy / max(total_energy, 1e-30),
        energy_capture_weak=weak_captured / max(weak_total, 1e-30),
        energy_capture_leak=leak_captured / max(leak_total, 1e-30),
    )
    return bases, all_indices, stats


def project_channels_to_beamspace(channels: list[np.ndarray], bases: np.ndarray) -> list[np.ndarray]:
    """Project causal channels [H](slot, RB, UE, TRP, RX, 32) -> [H](slot, RB, UE, TRP, RX, L)."""
    # bases: (l=TRP, t=TX, k=L)
    return [np.einsum("srulxt,ltk->srulxk", h, bases, optimize=True) for h in channels]


def project_wave_to_beamspace(wave: np.ndarray, bases: np.ndarray) -> np.ndarray:
    """Project full-port wave (..., TRP, 32, streams) -> beamspace coeff (..., TRP, L, streams)."""
    return np.einsum("ltk,...lts->...lks", bases.conj(), wave, optimize=True)


def reconstruct_wave_from_beamspace(coeff: np.ndarray, bases: np.ndarray) -> np.ndarray:
    """Reconstruct full-port wave (..., TRP, 32, streams) = B_l @ C_l from beamspace coeff."""
    return np.einsum("ltk,...lks->...lts", bases, coeff, optimize=True)


def beamspace_packet_bits(
    roles: np.ndarray,
    rank: np.ndarray,
    n_beams: int,
    index_bits: int,
    n_slots: int = 6,
    coeff_bits_per_complex: int = 32,
) -> int:
    """Exact bit count for a serialized Type-II beamspace packet.

    Layout:
    - Role bitmap + rank labels + block schedule (byte-aligned header, identical to full-port).
    - Wideband codebook indices: n_trps * n_beams * index_bits (byte-aligned).
    - Active beamspace FP16 complex coefficients: sum(rank * serving_trps) * n_beams * 32 bits.
    """
    def _byte_bits(n_bits: int) -> int:
        return 8 * ((n_bits + 7) // 8)

    n_users, n_trps = roles.shape
    n_atoms, n_bands, _ = rank.shape
    header = (
        _byte_bits(n_users * n_trps)
        + _byte_bits(2 * n_atoms * n_bands * n_users)
        + _byte_bits(n_slots * n_bands)
    )
    index_payload = _byte_bits(n_trps * n_beams * index_bits)
    serving_per_ue = roles.sum(axis=1)
    active_trp_streams = int((rank * serving_per_ue[None, None, :]).sum())
    coeff_payload = active_trp_streams * n_beams * coeff_bits_per_complex
    return header + index_payload + coeff_payload


def verify_unitary_bases(bases: np.ndarray, atol: float = 1e-11) -> float:
    """Verify exact orthonormality B_l^H B_l == I_L across all TRPs; return max error."""
    n_trps, _, n_beams = bases.shape
    eye = np.eye(n_beams)
    max_err = 0.0
    for trp in range(n_trps):
        err = float(np.max(np.abs(bases[trp].conj().T @ bases[trp] - eye)))
        max_err = max(max_err, err)
        if err > atol:
            raise AssertionError(f"TRP {trp} beam basis is not orthonormal: max err={err:.3e}")
    return max_err

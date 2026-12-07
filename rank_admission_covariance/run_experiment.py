"""Paired Rank-2 admission diagnostics in coherent four-TRP downlink.

Run with Python and NumPy. The channel generator uses the UMi large-scale
formulas in TR 38.901 and a reduced geometric multipath model. Its phases,
history, and feedback source fields are defined here.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import time

import numpy as np


USERS, TRPS, RX, TX = 4, 4, 2, 32
STREAMS = USERS * RX
IDENTITY = np.eye(RX)
USER_INDEX = np.arange(USERS)
PATTERNS = np.array(list(product((1, 2), repeat=USERS)))
ACTIVE = (np.arange(RX) < PATTERNS[..., None]).reshape(len(PATTERNS), STREAMS)
NONDESIRED = 1.0 - np.eye(USERS)
LIGHT_SPEED = 299_792_458.0


@dataclass(frozen=True)
class Config:
    carrier_ghz: float = 3.5
    side_m: float = 180.0
    trp_height_m: float = 10.0
    ue_height_m: float = 1.5
    tx_dbm: float = 17.0
    noise_bandwidth_hz: float = 20e6
    noise_figure_db: float = 7.0
    scatter_paths: int = 12
    history_samples: int = 32
    history_spacing_s: float = 0.004
    min_speed_mps: float = 0.5
    max_speed_mps: float = 3.0
    service_trps: int = 2
    feedback_low_db: float = -40.0
    feedback_high_db: float = 50.0
    iterations: int = 24


@dataclass
class Scene:
    channels: np.ndarray
    visible: np.ndarray
    roles: np.ndarray
    basis: np.ndarray
    dft_stats: np.ndarray
    weak_user: int
    metadata: dict


def adjoint(array):
    return array.swapaxes(-1, -2).conj()


def gram(array):
    return array @ adjoint(array)


def make_dft(size):
    indices = np.arange(size)
    return np.exp(2j * np.pi * np.outer(indices, indices) / size) / np.sqrt(size)


DFT = np.kron(make_dft(4), make_dft(8))


def directions(azimuth, elevation):
    return np.stack((np.cos(elevation) * np.cos(azimuth),
                     np.cos(elevation) * np.sin(azimuth), np.sin(elevation)), axis=-1)


def receive_basis(serving_history):
    """One common pre-decision receive basis per UE, from past serving CSI."""
    cov = gram(serving_history).sum(axis=(0, 2))
    _, vectors = np.linalg.eigh(cov)
    first = vectors[..., -1]
    largest = np.take_along_axis(first, np.argmax(np.abs(first), axis=1)[:, None], axis=1)
    first = first * np.exp(-1j * np.angle(largest))
    second = np.stack((-first[:, 1].conj(), first[:, 0].conj()), axis=-1)
    return np.stack((first, second), axis=-1)


def make_scene(seed, layout, config):
    rng = np.random.default_rng(seed)
    side = config.side_m
    sites = np.array(((0, 0), (side, 0), (0, side), (side, side)))
    if layout == "uniform":
        positions = rng.uniform(10.0, side - 10.0, (USERS, 2))
    elif layout == "central":
        positions = rng.uniform(0.32 * side, 0.68 * side, (USERS, 2))
    else:
        raise ValueError(f"Unknown layout {layout!r}")
    delta = positions[:, None] - sites
    d2d = np.linalg.norm(delta, axis=-1)
    dz = config.trp_height_m - config.ue_height_m
    d3d = np.hypot(d2d, dz)
    carrier = config.carrier_ghz
    breakpoint = 4 * (config.trp_height_m - 1) * (config.ue_height_m - 1) * carrier * 1e9 / LIGHT_SPEED
    probability_los = np.minimum(18 / d2d, 1) * (1 - np.exp(-d2d / 36)) + np.exp(-d2d / 36)
    los = rng.random((USERS, TRPS)) < probability_los
    los_near = 32.4 + 21 * np.log10(d3d) + 20 * np.log10(carrier)
    los_far = (32.4 + 40 * np.log10(d3d) + 20 * np.log10(carrier)
               - 9.5 * np.log10(breakpoint**2 + dz**2))
    loss_los = np.where(d2d <= breakpoint, los_near, los_far)
    loss_nlos = np.maximum(loss_los, 35.3 * np.log10(d3d) + 22.4 + 21.3 * np.log10(carrier))
    loss_db = np.where(los, loss_los, loss_nlos) + np.where(los, 4.0, 7.82) * rng.standard_normal(los.shape)
    noise_dbm = -174 + 10 * np.log10(config.noise_bandwidth_hz) + config.noise_figure_db
    gains = 10 ** ((config.tx_dbm - loss_db - noise_dbm) / 10)
    sort = np.argsort(-gains, axis=1, kind="stable")
    roles = np.zeros((USERS, TRPS), dtype=bool)
    roles[USER_INDEX[:, None], sort[:, :config.service_trps]] = True
    weak_user = int(np.argmin((gains * roles).sum(axis=1)))

    rays = config.scatter_paths + 1
    shape = (USERS, TRPS, rays)
    tx_az = np.arctan2(delta[..., 1], delta[..., 0])
    tx_el = np.arctan2(-dz, d2d)
    tx_spread = np.where(los, 12.0, 25.0)[..., None]
    rx_spread = np.where(los, 24.0, 48.0)[..., None]
    tx_az_ray = tx_az[..., None] + np.deg2rad(tx_spread * rng.standard_normal(shape))
    rx_az_ray = tx_az[..., None] + np.pi + np.deg2rad(rx_spread * rng.standard_normal(shape))
    tx_el_ray = tx_el[..., None] + np.deg2rad(7.0 * rng.standard_normal(shape))
    rx_el_ray = -tx_el[..., None] + np.deg2rad(11.0 * rng.standard_normal(shape))
    tx_az_ray[..., 0], rx_az_ray[..., 0] = tx_az, tx_az + np.pi
    tx_el_ray[..., 0], rx_el_ray[..., 0] = tx_el, -tx_el
    tx_ray = directions(tx_az_ray, tx_el_ray)
    rx_ray = directions(rx_az_ray, rx_el_ray)

    # Single reference frequency. Excess delays determine ray weights and phases.
    excess_delay = rng.exponential(np.where(los, 35e-9, 85e-9)[..., None], shape)
    excess_delay[..., 0] = 0
    scatter = np.exp(-excess_delay[..., 1:] / np.where(los, 45e-9, 105e-9)[..., None])
    scatter *= 10 ** (0.3 * rng.standard_normal(scatter.shape))
    scatter /= scatter.sum(axis=-1, keepdims=True)
    k_factor = np.where(los, 10 ** (rng.normal(7.0, 3.0, los.shape) / 10), 0)
    los_share = k_factor / (1 + k_factor)
    weights = np.concatenate((los_share[..., None], (1 - los_share[..., None]) * scatter), axis=-1)
    wavelength = LIGHT_SPEED / (carrier * 1e9)
    # Array coordinates in wavelengths. All sites use the same horizontal plane.
    grid = (np.indices((4, 8)).reshape(2, TX).T - np.array((1.5, 3.5))) / 2
    tx_response = np.exp(2j * np.pi * (tx_ray[..., :2] @ grid.T))
    orientation = rng.uniform(-np.pi, np.pi, USERS)
    axis = directions(orientation, np.zeros(USERS))
    rx_projection = np.einsum("vlpa,va->vlp", rx_ray, axis)
    rx_response = np.exp(2j * np.pi * rx_projection[..., None] * np.array((-0.25, 0.25)))
    velocity = rng.uniform(config.min_speed_mps, config.max_speed_mps, USERS)[:, None] * directions(
        rng.uniform(-np.pi, np.pi, USERS), np.zeros(USERS)
    )
    doppler = -np.einsum("vlpa,va->vlp", rx_ray, velocity) / wavelength
    random_phase = rng.uniform(-np.pi, np.pi, shape)
    random_phase[..., 0] = 0
    phase = random_phase - 2 * np.pi * carrier * 1e9 * (d3d[..., None] / LIGHT_SPEED + excess_delay)
    times = np.arange(-config.history_samples, 1) * config.history_spacing_s
    amplitudes = np.sqrt(gains[..., None] * weights) * np.exp(
        1j * phase + 2j * np.pi * times[:, None, None, None] * doppler
    )
    snapshots = np.einsum("tvlp,vlpr,vlpn->tvlrn", amplitudes, rx_response, tx_response.conj(), optimize=True)
    history, channels = snapshots[:-1], snapshots[-1]
    visible = np.where(roles[..., None, None], channels, 0)
    basis = receive_basis(np.where(roles[None, ..., None, None], history, 0))
    # The UE computes per-link statistics locally. The network receives only the selected fields.
    dft_fields = (adjoint(basis)[None, :, None] @ history @ DFT).swapaxes(-1, -2)
    dft_stats = gram(dft_fields[..., None]).mean(axis=0)
    dft_stats *= (~roles)[..., None, None, None]
    return Scene(channels, visible, roles, basis, dft_stats, weak_user, dict(
        seed=seed, layout=layout, positions_m=positions.tolist(), los=los.astype(int).tolist(),
        pathloss_db=loss_db.tolist(), service=roles.astype(int).tolist(), weak_user=weak_user,
        weak_serving_gain_db=float(10 * np.log10((gains * roles).sum(axis=1)[weak_user])),
    ))


def diagonal_covariance(covariance):
    return np.diagonal(covariance, axis1=-2, axis2=-1).real[..., None, :] * IDENTITY


def to_physical_basis(covariance, basis):
    return basis @ covariance @ adjoint(basis)


def power_quantize(value, bits, config):
    levels = (1 << bits) - 1
    lower, upper = config.feedback_low_db, config.feedback_high_db
    log_power = 10 * np.log10(np.maximum(value, 10 ** (lower / 10)))
    codes = 1 + np.rint(np.clip((log_power - lower) / (upper - lower), 0, 1) * (levels - 1))
    return np.where(value > 0, 10 ** ((lower + (codes - 1) / (levels - 1) * (upper - lower)) / 10), 0)


def feedback_covariances(scene, config):
    """History-only per-link summaries. 40-bit cases use explicit fixed source fields."""
    full = scene.dft_stats
    power = np.diagonal(full, axis1=-2, axis2=-1).real
    directions = np.argsort(-power, axis=-2, kind="stable")
    dft_indices = np.arange(TX)[None, None, :, None, None]
    keep_four = (dft_indices == directions[..., :4, 0][..., None, :, None]).any(axis=-2)
    legacy = np.zeros_like(full)
    legacy[..., 0, 0] = power_quantize(np.where(keep_four[..., 0], power[..., 0], 0), 5, config)
    spread = np.zeros_like(full)
    keep_two_by_direction = (dft_indices == directions[..., None, :2, :]).any(axis=-2)
    spread[..., 0, 0] = power_quantize(np.where(keep_two_by_direction[..., 0], power[..., 0], 0), 5, config)
    spread[..., 1, 1] = power_quantize(np.where(keep_two_by_direction[..., 1], power[..., 1], 0), 5, config)
    top_joint = np.argsort(-power.sum(axis=-1), axis=-1, kind="stable")[..., :2]
    keep_joint = (np.arange(TX) == top_joint[..., None]).any(axis=-2)
    kept_power = np.where(keep_joint[..., None], power, 0)
    joint_diag = np.zeros_like(full)
    joint_diag[..., 0, 0] = power_quantize(kept_power[..., 0], 8, config)
    joint_diag[..., 1, 1] = power_quantize(kept_power[..., 1], 7, config)
    joint_full = np.zeros_like(full)
    joint_full[..., 0, 0] = power_quantize(kept_power[..., 0], 5, config)
    joint_full[..., 1, 1] = power_quantize(kept_power[..., 1], 5, config)
    denom = np.sqrt(np.maximum(power[..., 0] * power[..., 1], 0))
    correlation = np.divide(full[..., 0, 1], denom, out=np.zeros_like(full[..., 0, 1]), where=denom > 0)
    magnitude = np.rint(3 * np.clip(np.abs(correlation), 0, 1)) / 3
    phase = (2 * np.pi / 8) * np.rint(np.angle(correlation) * 8 / (2 * np.pi))
    offdiag = magnitude * np.exp(1j * phase) * np.sqrt(joint_full[..., 0, 0].real * joint_full[..., 1, 1].real)
    joint_full[..., 0, 1], joint_full[..., 1, 0] = offdiag, offdiag.conj()
    formats = dict(cpi_4_0=legacy, cpi_2_2=spread, joint_diag_40=joint_diag, joint_full_40=joint_full,
                   history_diag=diagonal_covariance(full), history_full=full)
    return {key: to_physical_basis(value, scene.basis[:, None, None]) for key, value in formats.items()}


def flat_channels(channel):
    return channel.transpose(0, 2, 1, 3).reshape(USERS * RX, TRPS * TX)


def beam_power_quotas(roles):
    loads = np.maximum(roles.sum(axis=0), 1)
    quotas = ((roles.T / loads[:, None])[None, ..., None] / PATTERNS[:, None, :, None])
    return quotas.repeat(RX, axis=-1).reshape(len(PATTERNS), TRPS, STREAMS) * ACTIVE[:, None, :]


def power_project(beams, quotas):
    norms = np.linalg.norm(beams, axis=-2)
    if np.any((quotas > 0) & (norms < 1e-15)):
        raise ValueError("A serving beam has zero norm.")
    factors = np.divide(np.sqrt(quotas), norms, out=np.zeros_like(norms), where=quotas > 0)
    return beams * factors[..., None, :]


def initial_beams(scene, quotas):
    directions = np.zeros((TRPS, TX, USERS, RX), dtype=complex)
    for user in range(USERS):
        mask = scene.roles[user]
        stack = scene.visible[user, mask].transpose(1, 0, 2).reshape(RX, -1)
        _, _, vh = np.linalg.svd(stack, full_matrices=False)
        directions[mask, :, user, :] = adjoint(vh).reshape(int(mask.sum()), TX, RX)
    per_action = np.broadcast_to(directions.reshape(TRPS, TX, STREAMS), (len(PATTERNS), TRPS, TX, STREAMS))
    return power_project(per_action, quotas)


def fields_for(channel, beams):
    product = channel @ beams.reshape(len(PATTERNS), TRPS * TX, STREAMS)
    return product.reshape(len(PATTERNS), USERS, RX, USERS, RX).transpose(0, 1, 3, 2, 4)


def split_covariances(fields):
    cov = gram(fields)
    own = fields[:, USER_INDEX, USER_INDEX]
    interference = np.einsum("avkij,vk->avij", cov, NONDESIRED)
    return own, interference


def dft_projections(beams):
    beta = DFT.conj().T @ beams
    return beta, (beta.real**2 + beta.imag**2).sum(axis=-1)


def covariance_projection(projection, report):
    return np.einsum("aln,vlnij->avij", projection, report, optimize=True)


def det2(matrix):
    return matrix[..., 0, 0].real * matrix[..., 1, 1].real - np.abs(matrix[..., 0, 1])**2


def inverse2(matrix):
    result = -matrix.copy()
    result[..., 0, 0], result[..., 1, 1] = matrix[..., 1, 1], matrix[..., 0, 0]
    return result / det2(matrix)[..., None, None]


def rates(own, interference, receiver):
    background = interference + IDENTITY
    if receiver == "logdet":
        return np.log2(det2(background + gram(own)) / det2(background))
    if receiver == "linear_mmse":
        error_cov = inverse2(IDENTITY + adjoint(own) @ inverse2(background) @ own)
        return -np.log2(np.diagonal(error_cov, axis1=-2, axis2=-1).real).sum(axis=-1)
    raise ValueError(receiver)


def objective_and_gradient(channel, beams, report, gradient):
    fields = fields_for(channel, beams)
    own, interference = split_covariances(fields)
    beta, projection = dft_projections(beams)
    background = interference + covariance_projection(projection, report) + IDENTITY
    total = background + gram(own)
    # Natural log for the optimization. All reported rates use log base 2.
    utility = np.log(det2(total) / det2(background)).sum(axis=-1)
    if not gradient:
        return utility
    inv_background = inverse2(background)
    marginal = inverse2(total) - inv_background
    direct = marginal[:, :, None] @ fields
    direct[:, USER_INDEX, USER_INDEX] += inv_background @ own
    effective_gradient = direct.transpose(0, 1, 3, 2, 4).reshape(len(PATTERNS), USERS * RX, STREAMS)
    service_gradient = (channel.conj().T @ effective_gradient).reshape(beams.shape)
    # Leakage across hidden edges is the same decoded single-direction CPI used by all selectors.
    cpi_weights = np.einsum("avij,vlnji->aln", marginal, report, optimize=True).real
    leakage_gradient = DFT @ (beta * cpi_weights[..., None])
    return utility, service_gradient + leakage_gradient


def coordinated_beams(scene, initial, quotas, legacy, iterations):
    """Optimize each rank pattern with the same visible CSI, CPI, and power quotas."""
    channel = flat_channels(scene.visible)
    beams = initial.copy()
    initial_objective = objective_and_gradient(channel, beams, legacy, False)
    steps = np.full(len(PATTERNS), 0.4)
    norm_beams = np.sqrt(quotas.sum(axis=(1, 2)))
    for _ in range(iterations):
        current, gradient = objective_and_gradient(channel, beams, legacy, True)
        radial = (beams.conj() * gradient).sum(axis=-2).real
        radial = np.divide(radial, quotas, out=np.zeros_like(radial), where=quotas > 0)
        tangent = (gradient - beams * radial[..., None, :]) * (quotas > 0)[..., None, :]
        norms = np.linalg.norm(tangent.reshape(len(PATTERNS), -1), axis=-1)
        scale = np.divide(norm_beams, norms, out=np.zeros_like(norms), where=norms > 1e-12)
        direction = tangent * scale[:, None, None, None]
        accepted = norms <= 1e-12
        next_beams = beams.copy()
        for _ in range(10):
            if np.all(accepted):
                break
            trial = power_project(beams + steps[:, None, None, None] * direction, quotas)
            trial_utility = objective_and_gradient(channel, trial, legacy, False)
            move = (~accepted) & (trial_utility >= current)
            next_beams[move] = trial[move]
            accepted |= move
            steps[~accepted] *= 0.5
        beams = next_beams
        steps = np.minimum(steps * 1.4, 0.6)
    final_objective = objective_and_gradient(channel, beams, legacy, False)
    if np.any(final_objective < initial_objective - 1e-10):
        raise AssertionError("A feasible update decreased the observed objective.")
    return beams, (final_objective - initial_objective) / (USERS * np.log(2))


def interference_inputs(scene, beams, reports):
    true_fields = fields_for(flat_channels(scene.channels), beams)
    visible_fields = fields_for(flat_channels(scene.visible), beams)
    own, actual = split_covariances(true_fields)
    own_visible, visible = split_covariances(visible_fields)
    np.testing.assert_allclose(own, own_visible, atol=1e-11)
    # Group interfering UEs by whether every contributing TRP is visible to the victim.
    # Compute the coherent field first in both treatments, including TRP cross terms.
    hidden = ((~scene.roles)[:, None] & scene.roles[None]).any(axis=-1) * NONDESIRED
    restricted = np.einsum("avkij,vk->avij", gram(true_fields), hidden)
    basis = scene.basis[None]
    restricted_in_basis = adjoint(basis) @ restricted @ basis
    role_diag = actual - restricted + to_physical_basis(diagonal_covariance(restricted_in_basis), basis)
    all_diag = to_physical_basis(diagonal_covariance(adjoint(basis) @ actual @ basis), basis)
    # Supplemental control retaining the visible term even for partially hidden streams.
    # Both variants omit the mixed visible-hidden product and retain coherent hidden-hidden terms.
    hidden_only = split_covariances(true_fields - visible_fields)[1]
    hidden_in_basis = adjoint(basis) @ hidden_only @ basis
    split_diag = visible + to_physical_basis(diagonal_covariance(hidden_in_basis), basis)
    _, projection = dft_projections(beams)
    covariances = dict(oracle_full=actual, oracle_role_diag=role_diag, oracle_all_diag=all_diag,
                       oracle_split_full=visible + hidden_only, oracle_split_diag=split_diag,
                       service_only=visible)
    covariances.update({name: visible + covariance_projection(projection, value) for name, value in reports.items()})
    diagnostics = dict(
        mixed_or_hidden_pairs=int(hidden.sum()),
        actual_offdiag_fraction=float(np.linalg.norm((adjoint(basis) @ actual @ basis)[..., 0, 1])
                                      / max(np.linalg.norm(actual), 1e-15)),
    )
    return own, covariances, diagnostics


def select_action(screen):
    return int(np.argmax(np.round(screen.mean(axis=-1), 11)))


def evaluate(scene, beams, reports):
    own, inputs, diagnostics = interference_inputs(scene, beams, reports)
    data = {}
    single_add = np.flatnonzero((PATTERNS == 2).sum(axis=-1) == 1)
    for receiver in ("logdet", "linear_mmse"):
        scores = {name: rates(own, covariance, receiver) for name, covariance in inputs.items()}
        actual = scores["oracle_full"]
        if not np.all(np.isfinite(actual)) or np.any(actual < -1e-8):
            raise AssertionError("Invalid physical scores.")
        actions = {name: select_action(score) for name, score in scores.items()}
        actions.update(all_rank_1=0, all_rank_2=len(PATTERNS) - 1)
        deltas = {name: (value[single_add].mean(axis=-1) - value[0].mean()).tolist()
                  for name, value in scores.items()}
        data[receiver] = dict(actions=actions, actual_rates=actual.tolist(), isolated_deltas=deltas)
    np.testing.assert_array_less(np.array(data["linear_mmse"]["actual_rates"]),
                                 np.array(data["logdet"]["actual_rates"]) + 1e-9)
    return dict(receivers=data, diagnostics=diagnostics)


def run_scene(seed, layout, config):
    scene = make_scene(seed, layout, config)
    reports = feedback_covariances(scene, config)
    quotas = beam_power_quotas(scene.roles)
    base = initial_beams(scene, quotas)
    optimized, gain = coordinated_beams(scene, base, quotas, reports["cpi_4_0"], config.iterations)
    for beams in (base, optimized):
        np.testing.assert_allclose((np.abs(beams)**2).sum(axis=-2), quotas, atol=1e-11)
        if np.max(quotas.sum(axis=-1)) > 1 + 1e-12:
            raise AssertionError("Exceeded a per-TRP power budget.")
    return dict(**scene.metadata, precoder=dict(stacked_svd=evaluate(scene, base, reports),
                coordinated=evaluate(scene, optimized, reports)), design_gain_bps_hz_ue=gain.tolist())


def paired_summary(first, second, weak, actions, resample):
    delta = (first - second).mean(axis=-1)
    weak_delta = (first - second)[np.arange(len(weak)), weak]
    change = (actions[0] != actions[1])
    return dict(
        mean_delta=float(delta.mean()), ci95=np.quantile(delta[resample].mean(axis=-1), [0.025, 0.975]).tolist(),
        rate_delta_median=float(np.median(delta)),
        changed_scenes=int(change.sum()), decision_change_fraction=float(change.mean()),
        ue_rank_change_fraction=float(np.mean(PATTERNS[actions[0]] != PATTERNS[actions[1]])),
        gains_ge_0_1=int((delta >= 0.1).sum()), losses_ge_0_1=int((delta <= -0.1).sum()),
        weak_mean_delta=float(weak_delta.mean()), weak_ci95=np.quantile(weak_delta[resample].mean(axis=-1), [0.025, 0.975]).tolist(),
        weak_gains_ge_0_1=int((weak_delta >= 0.1).sum()), weak_losses_ge_0_1=int((weak_delta <= -0.1).sum()),
        weak_p05_delta=float(np.quantile(first[np.arange(len(weak)), weak], .05)
                             - np.quantile(second[np.arange(len(weak)), weak], .05)),
        positive_scenes=int((delta > 1e-9).sum()), negative_scenes=int((delta < -1e-9).sum()),
    )


PAIRS = (
    ("oracle_full", "oracle_role_diag"), ("oracle_full", "oracle_all_diag"),
    ("oracle_split_full", "oracle_split_diag"), ("history_full", "history_diag"),
    ("cpi_4_0", "service_only"), ("cpi_2_2", "cpi_4_0"),
    ("joint_full_40", "joint_diag_40"), ("joint_full_40", "cpi_4_0"), ("joint_full_40", "cpi_2_2"),
    ("joint_diag_40", "cpi_4_0"), ("joint_diag_40", "cpi_2_2"),
    ("oracle_full", "all_rank_1"), ("oracle_full", "all_rank_2"), ("cpi_4_0", "all_rank_1"),
)


def summarize(rows, bootstrap):
    count = len(rows)
    if count < 2:
        raise ValueError("At least two paired scenes are required.")
    weak = np.array([row["weak_user"] for row in rows])
    rng = np.random.default_rng(706521)
    group_resamples = [rng.choice(group, size=(bootstrap, len(group)), replace=True)
                       for layout in sorted({r["layout"] for r in rows})
                       if len(group := [i for i, r in enumerate(rows) if r["layout"] == layout])]
    indices = np.concatenate(group_resamples, axis=1)
    result = dict(scene_count=count, bootstrap=bootstrap, precoder={})
    selected = {}
    for precoder in ("stacked_svd", "coordinated"):
        result["precoder"][precoder] = {}
        for receiver in ("logdet", "linear_mmse"):
            data = [row["precoder"][precoder]["receivers"][receiver] for row in rows]
            action_keys = tuple(data[0]["actions"])
            actual = np.array([item["actual_rates"] for item in data])
            action = {key: np.array([item["actions"][key] for item in data]) for key in action_keys}
            achieved = {key: actual[np.arange(count), value] for key, value in action.items()}
            selected[(precoder, receiver)] = achieved, action
            oracle = achieved["oracle_full"].mean(axis=-1)
            methods = {}
            for key, realized in achieved.items():
                means = realized.mean(axis=-1)
                if np.any(means > oracle + 2e-10):
                    raise AssertionError("Exhaustive reference was exceeded.")
                weak_rates = realized[np.arange(count), weak]
                methods[key] = dict(mean=float(means.mean()), regret=float((oracle - means).mean()),
                                    weak_mean=float(weak_rates.mean()), weak_p05=float(np.quantile(weak_rates, .05)),
                                    ue_p05=float(np.quantile(realized, .05)), rank_2=float((PATTERNS[action[key]] == 2).mean()))
            pairs = {}
            for first, second in PAIRS:
                pair = paired_summary(achieved[first], achieved[second], weak, (action[first], action[second]), indices)
                if first in data[0]["isolated_deltas"] and second in data[0]["isolated_deltas"]:
                    left = np.array([item["isolated_deltas"][first] for item in data])
                    right = np.array([item["isolated_deltas"][second] for item in data])
                    pair["isolated_addition_sign_change_fraction"] = float(np.mean((left > 1e-9) != (right > 1e-9)))
                pairs[f"{first}__minus__{second}"] = pair
            result["precoder"][precoder][receiver] = dict(methods=methods, pairs=pairs)
    result["coordinated_minus_svd"] = {}
    for receiver in ("logdet", "linear_mmse"):
        left, left_action = selected[("coordinated", receiver)]
        right, right_action = selected[("stacked_svd", receiver)]
        result["coordinated_minus_svd"][receiver] = {
            key: paired_summary(left[key], right[key], weak, (left_action[key], right_action[key]), indices)
            for key in ("oracle_full", "all_rank_1", "all_rank_2", "cpi_4_0")
        }
    return result


def self_check():
    rng = np.random.default_rng(12344)
    config = Config()
    scene = make_scene(900117, "central", config)
    reports = feedback_covariances(scene, config)
    np.testing.assert_allclose(adjoint(scene.basis) @ scene.basis, np.broadcast_to(IDENTITY, (USERS, RX, RX)), atol=1e-12)
    for report in reports.values():
        if np.min(np.linalg.eigvalsh(report)) < -1e-10 or np.any(report[scene.roles] != 0):
            raise AssertionError("Report is not PSD or violates the role mask.")
    quotas = beam_power_quotas(scene.roles)
    beams = initial_beams(scene, quotas)
    channel = flat_channels(scene.visible)
    _, grad = objective_and_gradient(channel, beams, reports["cpi_4_0"], True)
    direction = (rng.standard_normal(beams.shape) + 1j * rng.standard_normal(beams.shape)) * (quotas > 0)[..., None, :]
    direction /= np.linalg.norm(direction.reshape(len(PATTERNS), -1), axis=-1)[:, None, None, None]
    delta = 1e-6
    upper = objective_and_gradient(channel, beams + delta * direction, reports["cpi_4_0"], False)
    lower = objective_and_gradient(channel, beams - delta * direction, reports["cpi_4_0"], False)
    predicted = 2 * (grad.conj() * direction).real.sum(axis=(1, 2, 3))
    finite_difference = (upper - lower) / (2 * delta)
    np.testing.assert_allclose(finite_difference, predicted, rtol=2e-5, atol=2e-7)
    own, cov, _ = interference_inputs(scene, beams, reports)
    for covariance in cov.values():
        shifted = covariance + IDENTITY
        np.testing.assert_allclose(inverse2(shifted), np.linalg.inv(shifted), rtol=1e-9, atol=1e-11)
        reference = (np.linalg.slogdet(shifted + gram(own))[1] - np.linalg.slogdet(shifted)[1]) / np.log(2)
        np.testing.assert_allclose(rates(own, covariance, "logdet"), reference, atol=1e-10)
    for key in ("oracle_role_diag", "oracle_all_diag"):
        residue = adjoint(scene.basis)[None] @ (cov["oracle_full"] - cov[key]) @ scene.basis[None]
        np.testing.assert_allclose(np.diagonal(residue, axis1=-2, axis2=-1), 0, atol=1e-10)
    original = cov.copy()
    scene.channels = np.where(scene.roles[..., None, None], scene.channels, 1j * scene.channels)
    _, rotated, _ = interference_inputs(scene, beams, reports)
    for key in ("service_only", *reports):
        np.testing.assert_array_equal(original[key], rotated[key])
    if np.max(np.abs(original["oracle_full"] - rotated["oracle_full"])) < 1e-6:
        raise AssertionError("The phase-control scene must have mixed fields.")
    # Same diagonal, different cross-direction alignment, checked against scalar modes.
    q_plus = np.array([[1], [1]]) / np.sqrt(2)
    desired = np.concatenate((2 * q_plus, np.zeros_like(q_plus)), axis=-1)
    losses = [float(rates(desired, np.zeros_like(IDENTITY), "logdet") - rates(
        desired, np.array([[1.0, offdiag], [offdiag, 1.0]]), "logdet")) for offdiag in (.9, -.9)]
    expected = [float(np.log2(5) - np.log2(1 + 4 / (2 + offdiag))) for offdiag in (.9, -.9)]
    np.testing.assert_allclose(losses, expected, atol=1e-12)
    return dict(gradient_max_error=float(np.max(np.abs(finite_difference - predicted))),
                equal_diagonal_example_losses=losses,
                checks=["orthonormal basis", "feedback PSD and hidden support", "gradient finite difference",
                        "direct matrix inverse and log-det", "projection preserves diagonal powers",
                        "online input invariant to hidden current phase", "equal-diagonal example"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--per-layout", type=int, default=384)
    cli.add_argument("--seed-start", type=int, default=811000)
    cli.add_argument("--bootstrap", type=int, default=8000)
    cli.add_argument("--output", type=Path, default=Path(__file__).with_name("results.json"))
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    checks = self_check()
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    if args.check_only:
        return
    if args.per_layout < 2 or args.bootstrap < 2:
        cli.error("--per-layout and --bootstrap must both be at least 2")
    if args.output.exists():
        cli.error(f"Output already exists: {args.output}")
    config = Config()
    started = time.perf_counter()
    rows = []
    for offset, layout in enumerate(("uniform", "central")):
        seed_start = args.seed_start + offset * args.per_layout
        for index, seed in enumerate(range(seed_start, seed_start + args.per_layout), 1):
            rows.append(run_scene(seed, layout, config))
            if index == 1 or index % 32 == 0 or index == args.per_layout:
                print(f"{layout} {index}/{args.per_layout}  elapsed={time.perf_counter()-started:.1f}s", flush=True)
    groups = {layout: summarize([row for row in rows if row["layout"] == layout], args.bootstrap)
              for layout in ("uniform", "central")}
    result = dict(
        config=asdict(config), patterns=PATTERNS.tolist(), seed_start=args.seed_start, per_layout=args.per_layout,
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         script_sha256=sha256(Path(__file__).read_bytes()).hexdigest()),
        checks=checks, feedback_bits=dict(cpi_4_0="4*(5+5)", cpi_2_2="4*(5+5)",
                                         joint_diag_40="2*(5+8+7)", joint_full_40="2*(5+5+5+2+3)"),
        aggregate=summarize(rows, args.bootstrap), layouts=groups, scenes=rows,
        wall_seconds=time.perf_counter() - started,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".tmp")
    with partial.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    partial.rename(args.output)
    print(f"{len(rows)} paired scenes written to {args.output}", flush=True)


if __name__ == "__main__":
    main()

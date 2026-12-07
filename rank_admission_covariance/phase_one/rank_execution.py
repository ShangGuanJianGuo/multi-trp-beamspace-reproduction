"""Subband precoding, CPI decoding and pilot-estimated multi-stream reception."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_experiment as model
import run_single_report as codec

from phase_one_geometry import circular_noise


FORMATS = ("4+0", "2+2", "joint")
ACTIVE = model.ACTIVE
LAYERS = model.PATTERNS.sum(axis=1)
USERS, RX, TX, TRPS = model.USERS, model.RX, model.TX, model.TRPS
STREAMS = model.STREAMS
INDICES = np.arange(USERS)


@dataclass(frozen=True)
class ChannelInputs:
    # Online information only. Acquisition truth is used in a separate diagnostic.
    visible: np.ndarray  # [RB, UE, TRP, Rx, Tx]
    roles: np.ndarray
    bases: np.ndarray    # [subband, UE, Rx, Rx]
    accepted: np.ndarray
    gates: np.ndarray
    blocks: tuple[np.ndarray, ...]
    reports: dict
    packets: dict


def grids(protocol):
    g = protocol["grid"]
    blocks = tuple(np.array_split(np.arange(g["rbs"]), g["subbands"]))
    return blocks, np.repeat(np.arange(len(blocks)), [len(b) for b in blocks])


def closed_history_cpi(inputs, result, upstream, protocol):
    plan = result.stage2.plan
    roles = plan.sparse_role
    raw_cpi = np.asarray(plan.cpi_role, bool)
    if np.any(roles & raw_cpi) or not np.all(roles.any(axis=1)):
        raise AssertionError("Invalid upstream role masks.")
    # Reuse the upstream gate from known metadata. No original CPI payload is
    # an input to the new report or the beam and rank designs.
    cpi_config = upstream.method.stage3
    age = float(inputs.ages_ms[-1])
    freshness = np.exp(-age / max(cpi_config.cpi_validity_ms, upstream.common.EPS))
    gate = np.zeros(roles.shape, dtype=float)
    for v, l in np.argwhere(raw_cpi):
        meta = SimpleNamespace(reliability=float(plan.cpi_reliability[v, l]), age_ms=age,
                               validity_ms=cpi_config.cpi_validity_ms, freshness=freshness, mobility_state=0.0)
        gate[v, l] = upstream.stage3.cpi_gate(meta, cpi_config)
    accepted = raw_cpi & (gate > 0)
    blocks, _ = grids(protocol)
    scale = protocol["observations"]["csi_scale"]
    history = inputs.history / scale
    weights = upstream.common.exponential_weights(inputs.ages_ms, upstream.method.stage3.covariance_aging_tau_ms)
    bases, stats = [], []
    for block in blocks:
        values = np.moveaxis(history[..., block], -1, 1)  # [past, RB, UE, TRP, Rx, Tx]
        weighted = values * np.sqrt(weights[:, None, None, None, None, None])
        serving = (weighted * roles[None, None, ..., None, None]).reshape(-1, USERS, TRPS, RX, TX)
        q = model.receive_basis(serving)
        proj = (model.adjoint(q)[None, None, :, None] @ values @ model.DFT).swapaxes(-1, -2)
        c = np.einsum("h,hbvlmij->vlmij", weights, model.gram(proj[..., None])) / len(block)
        bases.append(q)
        stats.append(c)
    basis, cov = np.array(bases), np.array(stats)
    packets, reports = {}, {}
    for fmt in FORMATS:
        # Each tuple is one accepted edge and subband, with one 5-byte packet.
        encoded = {(b, int(v), int(l)): codec.encode_edge(cov[b, v, l], fmt, model.Config())
                   for b in range(len(blocks)) for v, l in np.argwhere(accepted)}
        if len(encoded) != len(blocks) * int(accepted.sum()) or any(len(p) != 5 for p in encoded.values()):
            raise AssertionError("CPI wire length or support mismatch.")
        decoded = np.zeros(cov.shape, complex)
        for (b, v, l), payload in encoded.items():
            decoded[b, v, l] = codec.decode_edge(payload, fmt, model.Config()) * gate[v, l]
        if np.min(np.linalg.eigvalsh(decoded)) < -1e-10:
            raise AssertionError("Decoded CPI must be PSD.")
        packets[fmt] = encoded
        reports[fmt] = model.to_physical_basis(decoded, basis[:, :, None, None])
    folded = result.stage2.recovered_channels
    visible = np.moveaxis(folded.reshape(USERS, TRPS, RX, TX, -1) / scale, -1, 0)
    if np.any(visible[:, ~roles] != 0):
        raise AssertionError("A non-service link leaked into the service CSI.")
    return ChannelInputs(visible, roles, basis, accepted, gate, blocks, reports, packets)


def flat_channel(channel):
    return channel.swapaxes(-3, -2).reshape(*channel.shape[:-4], USERS * RX, TRPS * TX)


def beam_fields(channel, beams):
    result = channel @ beams.reshape(*beams.shape[:-3], TRPS * TX, STREAMS)
    return result.reshape(*result.shape[:-2], USERS, RX, USERS, RX).swapaxes(-3, -2)


def desired_and_interference(fields):
    own = fields[..., INDICES, INDICES, :, :]
    covariance = model.gram(fields)
    cross = np.einsum("...vkij,vk->...vij", covariance, model.NONDESIRED)
    return own, cross


def packed_report(report):
    return report.transpose(0, 2, 3, 1, 4, 5).reshape(len(report), TRPS * TX, USERS * RX * RX)


def estimated_interference(beams, packed):
    beta = model.DFT.conj().T @ beams
    power = (beta.real**2 + beta.imag**2).sum(axis=-1).reshape(beams.shape[0], beams.shape[1], -1)
    covariance = (power @ packed).reshape(beams.shape[0], beams.shape[1], USERS, RX, RX)
    return beta, covariance


def objective(channel, beams, packed, grad=None):
    fields = beam_fields(channel[:, None], beams)
    own, known = desired_and_interference(fields)
    beta, report = estimated_interference(beams, packed)
    j = known + report + model.IDENTITY
    total = j + model.gram(own)
    utility = np.log(model.det2(total) / model.det2(j)).sum(axis=-1)
    if grad is None:
        return utility
    inv_j = model.inverse2(j)
    marginal = model.inverse2(total) - inv_j
    direction = marginal[..., None, :, :] @ fields
    direction[..., INDICES, INDICES, :, :] += inv_j @ own
    g = len(channel)
    reassembled = direction.swapaxes(-3, -2).reshape(g, len(model.PATTERNS), USERS * RX, STREAMS)
    visible_gradient = (model.adjoint(channel)[:, None] @ reassembled).reshape(beams.shape)
    cpi_weight = (marginal.swapaxes(-1, -2).reshape(g, len(model.PATTERNS), -1)
                  @ packed.swapaxes(-1, -2)).real.reshape(*beams.shape[:-1])
    cpi_gradient = model.DFT @ (beta * cpi_weight[..., None])
    return utility, visible_gradient + cpi_gradient


def optimize(centers, roles, report, iterations):
    """The original feasibility projection, batched over independent subbands."""
    quotas = model.beam_power_quotas(roles)
    beam = np.array([model.initial_beams(SimpleNamespace(visible=h, roles=roles), quotas) for h in centers])
    channel = flat_channel(centers)
    packed = packed_report(report)
    start = objective(channel, beam, packed)
    steps = np.full(start.shape, .4)
    total_norm = np.sqrt(quotas.sum(axis=(1, 2)))
    for _ in range(iterations):
        utility, gradient = objective(channel, beam, packed, grad=True)
        radial = (beam.conj() * gradient).sum(axis=-2).real
        radial = np.divide(radial, quotas, out=np.zeros_like(radial), where=quotas > 0)
        tangent = (gradient - beam * radial[..., None, :]) * (quotas > 0)[..., None, :]
        size = np.linalg.norm(tangent.reshape(*start.shape, -1), axis=-1)
        scale = np.divide(total_norm, size, where=size > 1e-12, out=np.zeros_like(size))
        step = tangent * scale[..., None, None, None]
        accepted = size <= 1e-12
        result = beam.copy()
        for _ in range(10):
            if np.all(accepted):
                break
            trial = model.power_project(beam + steps[..., None, None, None] * step, quotas)
            trial_utility = objective(channel, trial, packed)
            take = (~accepted) & (trial_utility >= utility)
            result[take] = trial[take]
            accepted |= take
            steps[~accepted] *= .5
        beam = result
        steps = np.minimum(steps * 1.4, .6)
    if np.any(objective(channel, beam, packed) < start - 1e-9):
        raise AssertionError("A precoder update decreased the common design objective.")
    np.testing.assert_allclose((np.abs(beam)**2).sum(axis=-2), np.broadcast_to(quotas, beam.shape[:2] + quotas.shape[1:]),
                               rtol=1e-10, atol=1e-11)
    return beam


def design_policy(visible, roles, report, blocks, available, iterations):
    groups = np.repeat(np.arange(len(blocks)), [len(b) for b in blocks])
    centers = visible[[b[len(b) // 2] for b in blocks]]
    beams = optimize(centers, roles, report, iterations)
    fields = beam_fields(flat_channel(visible)[:, None], beams[groups])
    own, known = desired_and_interference(fields)
    _, estimated = estimated_interference(beams, packed_report(report))
    predicted = model.rates(own, known + estimated[groups], "linear_mmse")
    utility = predicted.mean(axis=-1) * available
    selected = np.array([codec.choose(utility[b].mean(axis=0)) for b in blocks])
    return beams, selected


def dl_availability(protocol, rs_per_rb):
    grid = protocol["grid"]
    symbols = grid["symbols_per_slot"]
    dmrs_per_rb = protocol["observations"]["dmrs_repetitions_per_layer"] * LAYERS
    average_csi = rs_per_rb / grid["slots_per_csi_interval"]
    available = 1 - (average_csi[:, None] + dmrs_per_rb[None]) / (12 * symbols)
    if np.min(available) <= 0:
        raise ValueError("The configured DL acquisition and demodulation pilots exhaust the RE grid.")
    return available


def fixed_receiver_rate(own, interference, receive_filter):
    """Evaluate fixed estimated combiners by their realized stream SINR."""
    projection = model.adjoint(receive_filter) @ own
    desired = np.abs(np.diagonal(projection, axis1=-2, axis2=-1)) ** 2
    relative = np.abs(projection) ** 2
    intra = np.stack((relative[..., 0, 1], relative[..., 1, 0]), axis=-1)
    inter_noise = np.diagonal(model.adjoint(receive_filter) @ (interference + model.IDENTITY) @ receive_filter,
                              axis1=-2, axis2=-1).real
    denom = intra + inter_noise
    sinr = np.divide(desired, denom, where=denom > 1e-30, out=np.zeros_like(denom))
    return np.log2(1 + sinr).sum(axis=-1)


def estimate_combiners(estimated_fields, layers_per_user, repeats):
    own, interference = desired_and_interference(estimated_fields)
    interferers = layers_per_user.sum(axis=-1, keepdims=True) - layers_per_user
    # Remove the known mean LS noise bias from the interference Gram matrix.
    debiased = interference - (interferers / repeats)[..., None, None] * model.IDENTITY
    vals, vectors = np.linalg.eigh(debiased)
    psd = (vectors * np.maximum(vals, 0)[..., None, :]) @ model.adjoint(vectors)
    return model.inverse2(model.IDENTITY + psd + model.gram(own)) @ own


def selected_scores(rays, beams, actions, blocks, roles, available, pilot_noise, protocol, run_pilots):
    _, groups = grids(protocol)
    selected = beams[np.arange(len(blocks)), actions]
    quota = model.beam_power_quotas(roles)[actions]
    # Remote TRPs receive complex32+32 bits per active coefficient; enforce
    # the same local power quota after rounding the transmitted coefficients.
    selected = model.power_project(selected.astype(np.complex64).astype(np.complex128), quota)
    if np.any(quota.sum(axis=-1) > 1.0 + 1e-12):
        raise AssertionError("TRP power budget exceeded.")
    transmitted = selected[groups]
    per_rb_action = actions[groups]
    data = np.moveaxis(rays.data, -1, 1)  # [slot, RB, UE, TRP, Rx, Tx]
    fields = beam_fields(flat_channel(data), transmitted)
    own, interference = desired_and_interference(fields)
    ideal = model.rates(own, interference, "linear_mmse")
    prelog = available[np.arange(len(groups)), per_rb_action]
    outputs = {"ideal_rx": score_rates(ideal, prelog)}
    if run_pilots:
        repeats = protocol["observations"]["dmrs_repetitions_per_layer"]
        # The mean of the repeated orthogonal unit pilots gives complex noise
        # variance 1/L. Only the dispatched rank's active layers are sounded.
        noise = pilot_noise * ACTIVE[per_rb_action][None, :, None, None, :]
        noise = noise.reshape(*noise.shape[:-2], RX, USERS, RX).swapaxes(-3, -2)
        actual_rx = estimate_combiners(fields + noise, model.PATTERNS[per_rb_action], repeats)
        pilots = fixed_receiver_rate(own, interference, actual_rx)
        if np.max(pilots - ideal) > 1e-7:
            raise AssertionError("Pilot receiver cannot exceed the ideal MMSE on the same block.")
        outputs["pilot_rx"] = score_rates(pilots, prelog)
    return outputs


def score_rates(rates, prelog):
    if np.any(rates < -1e-9) or not np.all(np.isfinite(rates)):
        raise ArithmeticError("Invalid user rates.")
    return dict(raw=rates.mean(axis=(0, 1)).tolist(),
                raw_per_rb=rates.mean(axis=0).tolist(),
                dl_effective=(rates * prelog[None, :, None]).mean(axis=(0, 1)).tolist())


def receiver_noise(seed, protocol):
    grid = protocol["grid"]
    dims = (grid["slots_per_csi_interval"], grid["rbs"], USERS, RX, STREAMS)
    reps = protocol["observations"]["dmrs_repetitions_per_layer"]
    return circular_noise(np.random.default_rng(np.random.SeedSequence([seed, 703])), dims, 1 / reps)

"""Generate interference-aware rank edits and matched local WMMSE previews."""

from itertools import combinations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

import full_port_refinement_study as port
import two_block_wmmse as joint
from hybrid_precoding import NOISE
from segment_policy import wire_values
from window_mmse import RateBound, caps


phy = port.ladder.phy
ladder, source = port.ladder, port.source


def adjoint(value):
    return value.conj().swapaxes(-1, -2)


def assign_site_power(direction, local_power, fallback):
    value = direction.copy()
    size = (abs(value)**2).sum(-1)
    valid = size > 1e-24
    value[~valid] = fallback[~valid]
    size = (abs(value)**2).sum(-1)
    scale = np.sqrt(np.divide(local_power, size, out=np.zeros_like(size), where=size > 1e-24))
    return value * scale[..., None]


def opening_direction(channel, covariance, existing, indices):
    field = channel[..., indices]
    old = existing[indices]
    norm = np.linalg.norm(old)
    if norm > 1e-12:
        unit = old / norm
        field = field - (field @ unit)[..., None] * unit.conj()
    gram = adjoint(field) @ np.linalg.solve(covariance, field)
    gram = gram.mean((0, 1))
    direction = np.linalg.eigh((gram + adjoint(gram)) * .5)[1][:, -1]
    if norm > 1e-12:
        direction -= np.vdot(unit, direction) * unit
    result = np.zeros(existing.shape, dtype=complex)
    result[indices] = direction
    return result


def possible_edits(case, wave, ranks, models, parameters):
    """Create one neighboring rank and a nonzero two-column seed for each UE."""
    blocks, bands, stations, ports, streams = wave.shape
    users = ranks.shape[-1]
    role = case.ctx.online.roles
    new_ranks = np.where(ranks == 2, 1, ranks + 1)
    modified = wave.copy()
    for t, band in np.ndindex(blocks, bands):
        channel = models[t][:, band].reshape(models[t].shape[0], -1, users, 2, stations * ports)
        weights = wave[t, band].reshape(stations * ports, streams)
        received = channel @ weights
        nominal = NOISE * np.eye(2) + received @ adjoint(received)
        for u in range(users):
            if not role[u].any():
                new_ranks[t, band, u] = ranks[t, band, u]
                continue
            j = 2 * u
            own = wave[t, band, ..., j:j + 2]
            current_power = (abs(own)**2).sum((-2, -1))
            serving = np.flatnonzero(role[u].repeat(ports))
            own_received = received[..., u, :, j:j + 2]
            if ranks[t, band, u] == 2:
                interference = nominal[..., u, :, :] - own_received @ adjoint(own_received)
                gram = (adjoint(own_received) @ np.linalg.solve(interference, own_received)).mean((0, 1))
                combine = np.linalg.eigh((gram + adjoint(gram)) * .5)[1][:, -1]
                strongest = (abs(own)**2).sum(-2).argmax(-1)
                fallback = own[np.arange(stations), :, strongest]
                primary = assign_site_power(own @ combine, current_power, fallback)
                modified[t, band, ..., j] = primary
                modified[t, band, ..., j + 1] = 0.
                continue

            existing = weights[:, j] if ranks[t, band, u] else np.zeros(stations * ports, complex)
            candidate = opening_direction(channel[..., u, :, :], nominal[..., u, :, :], existing, serving)
            local = candidate.reshape(stations, ports)
            standby = np.zeros_like(local)
            standby[:, 0] = 1.
            if ranks[t, band, u] == 1 and current_power.sum() > 1e-20:
                portion = parameters["activation_fraction"]
                modified[t, band, ..., j] = np.sqrt(1 - portion) * own[..., 0]
                modified[t, band, ..., j + 1] = assign_site_power(local, portion * current_power, standby)
            else:
                available = parameters["reopen_energy"] * role[u] * (case.cap > 0)
                primary = assign_site_power(local, available, standby)
                if ranks[t, band, u] == 0:
                    modified[t, band, ..., j] = primary
                    modified[t, band, ..., j + 1] = 0.
                else:
                    standby[:, 0] = 0.
                    standby[:, 1] = 1.
                    projected = standby - local * np.einsum("ij,ij->i", local.conj(), standby)[:, None] / np.maximum(
                        (abs(local)**2).sum(-1, keepdims=True), 1e-24)
                    modified[t, band, ..., j] = primary / np.sqrt(2)
                    modified[t, band, ..., j + 1] = assign_site_power(projected, available / 2, standby)
    return modified, new_ranks


def shortlist(case, seed, ranks, models, profile, ridge):
    """One power-clipped WMMSE preview for each cell of a proposed rank mask."""
    blocks, bands, stations, ports, streams = seed.shape
    owners = np.repeat(np.eye(stations), ports, axis=0)
    role = case.ctx.online.roles.T.repeat(ports, axis=0).repeat(2, axis=-1)
    active = (np.arange(2) < ranks[..., None]).reshape(blocks, bands, streams)
    mask = role[None, None] & active[..., None, :]
    anchor = seed.reshape(blocks, bands, stations * ports, streams)
    waves = np.zeros_like(anchor)
    # RateBound supplies the same quadratic kernel used by the full-window solver.
    for t, fields in enumerate(models):
        bound = RateBound(fields, anchor[t], 1.)
        weight = np.broadcast_to(profile / fields.shape[0], bound.constant.shape)
        kernel = np.einsum("hu,hubij->bij", weight, bound.quadratic, optimize=True)
        kernel[:, np.arange(stations * ports), np.arange(stations * ports)] += ridge
        rhs = np.einsum("hu,hubij->bij", weight, bound.linear, optimize=True) + ridge * anchor[t]
        for _, band, ix, layers in joint.common_support(mask[t:t + 1]):
            local = kernel[band][np.ix_(ix, ix)]
            block = np.ix_(ix, layers)
            waves[t, band][block] = cho_solve(cho_factor(local, lower=True, check_finite=False),
                                              rhs[band][block], check_finite=False)
        waves[t] = caps(waves[t], owners, case.cap)
    return waves.reshape(seed.shape)


def make_bank(case, initial, ranks, models, anchors, floor, parameters, mode):
    users = ranks.shape[-1]
    options = [()]
    if mode != "locked_rank":
        replacement, changed = possible_edits(case, initial, ranks, models, parameters)
        options.extend((u,) for u in range(users))
        options.extend(combinations(range(users), 2))
    weak = case.ctx.weak
    gap = (anchors - .90 * floor.max(1)).min(0)
    targeted = 1 + .9 * np.exp(-np.maximum(gap, 0.) / .6)
    targeted[weak] = 3.0
    profiles = (("balanced", np.ones(users)), ("targeted", targeted))
    bank, layers, kinds = [], [], []
    for requested in options:
        wave = initial.copy()
        next_rank = ranks.copy()
        for u in requested:
            begin = 2 * u
            wave[..., begin:begin + 2] = replacement[..., begin:begin + 2]
            next_rank[..., u] = changed[..., u]
        wave = wire_values(wave, case.cap)
        bank.append(wave)
        layers.append(next_rank)
        kinds.append((requested, "seed"))
        if mode == "rank_only":
            continue
        for label, priority in profiles:
            update = shortlist(case, wave, next_rank, models, priority, parameters["preview_ridge"])
            for fraction in (.5, 1.):
                proposal = wire_values((1 - fraction) * wave + fraction * update, case.cap)
                bank.append(proposal)
                layers.append(next_rank)
                kinds.append((requested, f"{label}_{fraction:g}"))
    waves = np.stack(bank, axis=1)
    ranks = np.stack(layers, axis=1)
    for part, tags in zip(waves, ranks):
        ladder.previous.check_waves(part, tags, case.ctx)
    return waves, ranks, kinds


def choose(case, prefix, references, rates, waves):
    """Use the existing certified MILP over the two blocks' additive scores."""
    blocks, count, bands = waves.shape[:3]
    stations = len(case.cap)
    energy = np.zeros((count, blocks * bands, blocks * stations))
    for t, wave in enumerate(waves):
        energy[:, t * bands:(t + 1) * bands, t * stations:(t + 1) * stations] = ladder.energy(wave)
    frame = dict(weak=case.ctx.weak, cap=np.tile(case.cap, blocks), energy=energy, share=6 * case.post / 8)
    candidate, status, _ = source.select(frame, (np.concatenate(list(rates), axis=2), prefix, references))
    return (None if candidate is None else candidate.reshape(blocks, bands)), status

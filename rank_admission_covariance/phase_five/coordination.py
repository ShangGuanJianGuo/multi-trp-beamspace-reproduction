"""Interference controls with common TRP caps and a frozen rank-two reference."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_four" / "coherent"))
from online import layer_powers, rank_rates
from study import phy, directions

NUM_USERS = phy.USERS
NUM_STREAMS = phy.STREAMS
NUM_TRPS = phy.TRPS
PORTS = phy.TX
ALL_TWO = int(np.flatnonzero(np.all(phy.model.PATTERNS == 2, axis=1))[0])
RECEIVERS = np.arange(NUM_USERS)
MODEL_NOISE = 3.0
RB_SAMPLES = (0, 2, 5, 7)
ADJ = phy.model.adjoint
GRAM = phy.model.gram
INV = phy.model.inverse2
DET = phy.model.det2
IDENTITY = phy.model.IDENTITY


def merit(rate, weak, weight=2.0):
    return rate.mean(axis=-1) + weight * np.minimum(rate[..., weak], 5) + .5 * rate.min(axis=-1)


def fixed_reference(channel, context, weight=2.0):
    """The Phase 4 fixed-rank2 coherent policy using all five power priorities."""
    unit, powers = layer_powers(directions(channel, context, False), context.weak, np.array([ALL_TWO]))
    rates = rank_rates(channel, unit, powers, context)
    chosen = merit(rates, context.weak, weight).argmax(axis=1)
    return unit * np.sqrt(powers[np.arange(len(chosen)), chosen])[:, None, None]


def model_fields(channel, beams):
    """channel [band, sample, user*rx, total_tx], beams [band, total_tx, stream]."""
    return (channel @ beams[:, None]).reshape(*channel.shape[:2], NUM_USERS, phy.RX, NUM_STREAMS)


def availability(context):
    return context.availability[:, -1].reshape(len(context.blocks), -1)


def predicted_ranking(channel, beam, context):
    """Per-subband recovery when deleting an external beam, and a raw-power control."""
    weak = context.weak
    blocks = context.blocks
    fields = model_fields(phy.flat_channel(channel[blocks]), beam.reshape(len(blocks), -1, NUM_STREAMS))
    f = fields[..., weak, :, :]
    wanted = f[..., 2*weak:2*weak+2]
    others = np.flatnonzero(np.arange(NUM_STREAMS)//2 != weak)
    cross = f[..., others]
    per_stream = GRAM(cross.swapaxes(-2, -1)[..., None])
    inter = per_stream.sum(axis=-3)
    noise_floor = (MODEL_NOISE - 1) * IDENTITY
    dl = availability(context)
    base = phy.model.rates(wanted, inter + noise_floor, "linear_mmse")
    ideal = phy.model.rates(wanted, np.zeros_like(inter) + noise_floor, "linear_mmse")
    removed = phy.model.rates(wanted[..., None, :, :], inter[..., None, :, :] - per_stream + noise_floor, "linear_mmse")
    recoverable = ((removed - base[..., None]) * dl[..., None]).mean(axis=1)
    power = np.trace(per_stream, axis1=-2, axis2=-1).real.mean(axis=1)
    energy = (ideal - base) * dl
    relative = energy.mean() / max(float((base * dl).mean()), .1)
    return others, recoverable, power, float(relative)


def common_projection(beam, allowed, fixed):
    """Project mutable coefficients onto each station's residual power ball."""
    beam = np.where(allowed, beam, 0)
    remaining = np.maximum(1 - (abs(fixed)**2).sum(axis=(-2, -1)), 0)
    used = (abs(beam)**2).sum(axis=(-2, -1))
    factor = np.minimum(1, np.sqrt(remaining / np.maximum(used, 1e-30)))
    return fixed + beam * factor[..., None, None]


def select_streams(channel, beam, context, scoring, count):
    others, recovery, power, risk = predicted_ranking(channel, beam, context)
    scores = recovery if scoring == "rate" else power
    ordered = np.argsort(-scores, axis=1, kind="stable")
    chosen = np.take_along_axis(np.broadcast_to(others, scores.shape), ordered[:, :count], axis=1)
    active = (np.arange(NUM_STREAMS)[None, :, None] == chosen[:, None]).any(axis=-1)
    return active, risk


def null_directions(channel, ref, context, selected, strength, directional):
    """Suppress leakage across an RB group, preserving the sender's predicted fields."""
    weak = context.weak
    blocks = context.blocks
    weak_fields = model_fields(phy.flat_channel(channel[blocks]), ref.reshape(len(blocks), -1, NUM_STREAMS))[..., weak, :, :]
    own_slice = slice(2 * weak, 2 * weak + 2)
    weak_cross = weak_fields.copy()
    weak_cross[..., own_slice] = 0
    covariance = GRAM(weak_cross) + MODEL_NOISE * IDENTITY
    wanted = weak_fields[..., own_slice]
    # Each desired layer's interference-whitened combiner, treating the other
    # layer as interference. The largest eigenvector indicates rate sensitivity.
    sens = 0.
    for layer in (0, 1):
        h = wanted[..., layer, None]
        denominator = covariance + GRAM(wanted[..., 1 - layer, None])
        u = INV(denominator) @ h
        sinr = (ADJ(h) @ u).real[..., 0, 0]
        sens = sens + GRAM(u) / (1 + sinr)[..., None, None]
    _, v = np.linalg.eigh(sens[:, RB_SAMPLES])
    receiver = v[..., -1]
    out = ref.copy()
    for u, role in enumerate(context.online.roles):
        if u == weak:
            continue
        sl = slice(2*u, 2*u+2)
        if not selected[:, sl].any():
            continue
        def site_fields(user):
            h = channel[blocks[:, RB_SAMPLES]][:, :, user][:, :, role]
            return h.transpose(0, 1, 3, 2, 4).reshape(len(blocks), len(RB_SAMPLES), phy.RX, -1)
        direct = site_fields(u)
        leak = site_fields(weak)
        if directional:
            leak = receiver.conj()[..., None, :] @ leak
        direct = direct.reshape(len(blocks), -1, direct.shape[-1])
        leak = leak.reshape(len(blocks), -1, leak.shape[-1])
        ref_u = ref[:, role, :, sl].reshape(len(blocks), -1, 2)
        reg = np.maximum(np.mean(np.sum(abs(direct)**2, axis=-1), axis=-1) * 1e-6, 1e-5)
        own_gram = GRAM(direct) + reg[:, None, None] * np.eye(direct.shape[-2])
        perpendicular = ADJ(leak) - ADJ(direct) @ np.linalg.solve(own_gram, direct @ ADJ(leak))
        reg = np.maximum(np.mean(np.sum(abs(leak)**2, axis=-1), axis=-1) / strength, 1e-6)
        left = leak @ perpendicular + reg[:, None, None] * np.eye(leak.shape[-2])
        correction = perpendicular @ np.linalg.solve(left, leak @ ref_u)
        result = ref_u - correction * selected[:, None, sl]
        out[:, role, :, sl] = result.reshape(len(blocks), int(role.sum()), PORTS, 2)
    return out


def cross_null(channel, ref, context, scoring, count, strength, directional=True):
    selected, _ = select_streams(channel, ref, context, scoring, count)
    cand = null_directions(channel, ref, context, selected, strength, directional)
    allowed = selected[:, None, None, :] & role_mask(context)
    fixed = np.where(allowed, 0, ref)
    return common_projection(cand, allowed, fixed)


def role_mask(context):
    return context.online.roles.T.repeat(2, axis=-1)[None, :, None, :]


def gradient_and_rates(channel, beams, prelog, weak, weight, need_gradient=True, noise=MODEL_NOISE):
    """Mean linear-MMSE utility and its gradient with respect to complex beams."""
    shape = beams.shape
    flat = beams.reshape(shape[0], -1, shape[-1])
    fields = model_fields(channel, flat)
    cov = GRAM(fields) + noise * IDENTITY
    no_layer = []
    logs = np.log2(DET(cov))
    rate = np.zeros_like(logs)
    for l in (0, 1):
        own = np.stack([fields[..., u, :, 2*u+l] for u in RECEIVERS], axis=-2)[..., None]
        q = cov - GRAM(own)
        rate += logs - np.log2(DET(q))
        no_layer.append((q, own))
    rates = (rate * prelog[..., None]).mean(axis=1)
    utility = merit(rates, weak, weight)
    if not need_gradient:
        return utility, rates
    slope = np.full_like(rates, 1/NUM_USERS)
    slope[..., weak] += weight * (rates[..., weak] < 5)
    slope[np.arange(len(rates)), rates.argmin(axis=-1)] += .5
    inv = INV(cov)
    total = np.zeros_like(inv)
    additions = []
    for q, own in no_layer:
        leave = INV(q)
        total += inv - leave
        additions.append((leave @ own)[..., 0])
    field_grad = total @ fields
    for layer, addition in enumerate(additions):
        for u in RECEIVERS:
            field_grad[..., u, :, 2*u+layer] += addition[..., u, :]
    field_grad *= (prelog[..., None] * slope[:, None, :])[..., None, None]
    merged = field_grad.reshape(*channel.shape[:3], NUM_STREAMS)
    grad = (ADJ(channel) @ merged).mean(axis=1).reshape(shape) / np.log(2)
    return utility, grad


def design_samples(channel, context, alternate=None):
    idx = context.blocks[:, RB_SAMPLES]
    primary = phy.flat_channel(channel[idx])
    dl = availability(context)[:, RB_SAMPLES]
    if alternate is not None:
        primary = np.concatenate([primary, phy.flat_channel(alternate[idx])], axis=1)
        dl = np.tile(dl, (1, 2))
    return primary, dl


def fit_beams(samples, prelog, ref, context, allowed, weight, iterations, trust, noise=MODEL_NOISE):
    """Projected ascent with a per-band monotonic line search on observed CSI."""
    fixed = np.where(allowed, 0, ref)
    current = ref.copy()
    step = np.full(len(ref), .6)
    method = lambda w, grad: gradient_and_rates(samples, w, prelog, context.weak, weight, grad, noise)
    for _ in range(iterations):
        utility, direction = method(current, True)
        direction = np.where(allowed, direction, 0)
        norm = np.sqrt((abs(direction)**2).sum(axis=(1, 2, 3)))
        direction /= np.maximum(norm, 1e-12)[:, None, None, None]
        best = current.copy()
        accepted = np.zeros(len(ref), dtype=bool)
        trial_step = step.copy()
        for _ in range(8):
            trial = common_projection(current + trial_step[:, None, None, None] * direction, allowed, fixed)
            trial = (1 - trust) * ref + trust * trial
            score, _ = method(trial, False)
            take = (~accepted) & (score >= utility + 1e-10)
            best[take] = trial[take]
            accepted |= take
            if np.all(accepted):
                break
            trial_step[~accepted] *= .5
        current = best
        step = np.where(accepted, np.minimum(trial_step*1.45, 1.5), step*.5)
        if not np.any(accepted):
            break
    return current

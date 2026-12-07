"""Causal channel forecasts, optional one-mode sounding, and role-masked rank decisions."""
import numpy as np

from limited_precoding import PATTERNS, phy

WEIGHTS = (0., .125, .5, 1., 2.)
BOOST = (1., 2., 4., 8., 16.)
PROBES = ("own", "cross", "fixed", "adaptive")
MODES = ("current", "stale", "rotate", "smoothed", "forecast", "selective",
         "innovation", *PROBES)


def history_modes(history):
    # [UE, TRP, time, RB, RX, TX]. Pilot LS variance is one per complex entry.
    past = history.transpose(1, 2, 0, 5, 3, 4).astype(complex)
    flat = past.reshape(4, 4, -1, 32)
    vals, vec = np.linalg.eigh(flat.conj().swapaxes(-1, -2) @ flat / flat.shape[-2])
    basis = vec[..., -4:][..., ::-1]
    z = past @ basis[:, :, None, None]
    # Seven-RB triangular smoothing; explicitly truncate and renormalize near the edge.
    rb = np.arange(z.shape[3])
    kernel = np.maximum(4 - abs(rb[:, None] - rb), 0)
    kernel = kernel / kernel.sum(axis=1, keepdims=True)
    z = np.einsum("ij,uvtjrk->uvtirk", kernel, z, optimize=True)
    shrink = np.clip(1 - 1.5 / np.maximum(vals[..., -4:][..., ::-1], 1e-10), 0, 1)
    z *= shrink[:, :, None, None, None, :]
    pair = (z[:, :, 1:] * z[:, :, :-1].conj()).sum(axis=(2, 3, 4))
    phase = np.angle(pair)
    return basis, z, phase


def decode_forecast(context, history, scale):
    basis, z, phase = history_modes(history / scale)
    age = 1 + 2.25 / 4  # data midpoint relative to the last closed snapshot
    # Align all four noisy estimates to the midpoint before averaging.
    lag = age + np.arange(3, -1, -1)
    rotated = z * np.exp(1j * phase[:, :, None, None, None] * lag[None, None, :, None, None, None])
    predicted = rotated.mean(axis=2)
    residual = np.mean(abs(rotated - predicted[:, :, None])**2, axis=2)
    visible = context.online.visible.transpose(1, 2, 0, 3, 4)
    at_zero = visible @ basis[:, :, None]
    # Service links have a current observation. Filter it through the archived spatial support.
    current = at_zero * np.exp(1j * phase[:, :, None, None] * (age - 1))
    selected = context.online.roles[:, :, None, None, None]
    gain = np.where(selected, .7 * current + .3 * predicted, predicted)
    def reconstruct(coeff):
        return (coeff @ basis.conj().swapaxes(-2, -1)[:, :, None]).transpose(2, 0, 1, 3, 4)
    latest = reconstruct(z[:, :, -1])
    simple_phase = np.angle((z[:, :, 1:] * z[:, :, :-1].conj()).sum(axis=(2, 3, 4, 5)))
    rotate = latest * np.exp(1j * age * simple_phase)[None, :, :, None, None]
    simple = np.where(selected.transpose(2, 0, 1, 3, 4), context.online.visible, latest)
    simple_rotate = np.where(selected.transpose(2, 0, 1, 3, 4), context.online.visible, rotate)
    base = dict(current=context.online.visible, stale=simple, rotate=simple_rotate, forecast=reconstruct(gain))
    base["smoothed"] = reconstruct(np.where(selected, .7 * at_zero + .3*z.mean(axis=2), z.mean(axis=2)))
    # Protect the identified user's receive directions while retaining sharp service CSI elsewhere.
    base["selective"] = simple_rotate.copy()
    base["selective"][:,context.weak] = base["forecast"][:,context.weak]
    # Keep current-service spatial detail where the history subspace omits measurable energy.
    residual_service = context.online.visible - reconstruct(at_zero)
    correction = np.exp(1j * (age - 1) * simple_phase)[None,:,:,None,None]
    base["innovation"] = base["forecast"] + .75 * residual_service * correction
    return base, basis, gain, residual, phase


def request_modes(context, gain, residual):
    # Measured mode power is a proxy for leakage; no unsounded instantaneous
    # interference or deployed data-time receive filter is available here.
    roles = context.online.roles
    req = {key: [] for key in PROBES}
    for block in context.blocks:
        power = (abs(gain[:, :, block])**2).mean(axis=(2, 3))
        err = residual[:, :, block].mean(axis=(2, 3))
        served = roles[..., None]
        indices = np.arange(gain.shape[-1])
        own_mask = served & (indices > 0)
        cross_mask = (~served) & roles.any(axis=0)[None, :, None]
        weak = np.ones((4, 1, 1))
        weak[context.weak] = 3
        uncertainty = weak * np.sqrt(np.maximum(power, 0.) * (err + .05))
        def top(score, mask):
            if not np.any(mask):
                return None
            return tuple(int(x) for x in np.unravel_index(np.argmax(np.where(mask, score, -np.inf)), power.shape))
        req["own"].append(top(weak * power, own_mask))
        req["cross"].append(top(weak * power, cross_mask))
        req["fixed"].append(top(weak * power, own_mask | cross_mask))
        req["adaptive"].append(top(uncertainty, own_mask | cross_mask))
    return req


def pilot_report(acquisition, basis, block, item, noise):
    """Single addressed UE projects four repeated pilots at two RBs onto both RX ports."""
    u, l, k = item
    pilots = block[[1, 6]]
    values = acquisition[u, l][:, :, pilots].transpose(2, 0, 1) @ basis[u, l, :, k]
    observed = values + noise
    # A six-bit log scale and four signed six-bit I/Q pairs (two RBs x two Rx).
    peak = max(abs(observed.real).max(), abs(observed.imag).max(), 1e-12)
    exponent = int(np.clip(np.ceil(4 * np.log2(peak)) + 24, 0, 63))
    unit = 2.**((exponent - 24) / 4) / 31
    def quant(x):
        return np.clip(np.rint(x / unit), -31, 31).astype(np.int8)
    return (quant(observed.real) + 1j * quant(observed.imag)) * unit


def update_forecast(base, basis, gain, phase, blocks, items, reports):
    out = base.copy()
    for b, (block, item, report) in enumerate(zip(blocks, items, reports, strict=True)):
        if item is None:
            continue
        u, l, k = item
        y = report * np.exp(1j * phase[u, l, k] * 2.25/4)
        prior = gain[u, l, block, :, k]
        error = y - prior[[1, 6]]
        mix = np.clip((np.arange(len(block))-1)/5, 0, 1)[:, None]
        update = .8 * ((1-mix) * error[0] + mix * error[1])
        out[block, u, l] += update[..., None] * basis[u, l, :, k].conj()
    return out


def beam_bank(channel, context):
    """Regularized signal-to-leakage beam directions on the user's serving TRPs."""
    center = channel[context.blocks[:, 4]]
    beam = np.zeros((6, 4, 32, 8), complex)
    for u, role in enumerate(context.online.roles):
        stack = center[:, :, role].transpose(0, 1, 3, 2, 4).reshape(6, 4, 2, -1)
        target = stack[:, u]
        other = stack[:, np.arange(4) != u].reshape(6, 6, -1)
        adj = lambda a: a.conj().swapaxes(-2, -1)
        # Woodbury solve in six interfering receive dimensions.
        v = adj(target) - adj(other) @ np.linalg.solve(
            other @ adj(other) + 4.*np.eye(6), other @ adj(target))
        _, rotation = np.linalg.eigh(target @ v)
        directions = (v @ rotation[..., ::-1]).reshape(6, role.sum(), 32, 2)
        beam[:, role, :, 2*u:2*u+2] = directions / np.maximum(
            np.linalg.norm(directions, axis=2, keepdims=True), 1e-14)
    allocations = []
    for boost in BOOST:
        priority = np.ones(4)
        priority[context.weak] = boost
        shares = context.online.roles.T * priority
        shares /= np.maximum(shares.sum(axis=1, keepdims=True), 1)
        power = (shares[None] / PATTERNS[:, None]).repeat(2, axis=-1) * phy.ACTIVE[:, None]
        allocations.append(power)
    power = np.concatenate(allocations)
    assert power.sum(axis=-1).max() < 1 + 1e-12
    beams = beam[:, None] * np.sqrt(power)[None, :, :, None]
    return beams, power


def decisions(channel, context, beams):
    rb = np.arange(48)//8
    fields = phy.beam_fields(phy.flat_channel(channel)[:, None], beams[rb])
    own, interference = phy.desired_and_interference(fields)
    # Fixed reservation gives comparisons the same number of data RE at all ranks.
    rate = phy.model.rates(own, interference + 2.*phy.model.IDENTITY, "linear_mmse")
    rate = (rate * context.availability[:, -1, None, None]).reshape(6,8,-1,4).mean(axis=1)
    choices = [np.argmax(rate.mean(-1) + weight * rate[..., context.weak], axis=-1) for weight in WEIGHTS]
    equal_power = [np.argmax(rate[:,:16].mean(-1) + weight * rate[:,:16,context.weak], axis=-1) for weight in WEIGHTS]
    return np.asarray(choices), np.asarray(equal_power)

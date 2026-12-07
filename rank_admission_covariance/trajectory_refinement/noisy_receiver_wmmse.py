"""Rank and beam updates that account for DMRS estimation errors."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

import frequency_rank_study as freq
import restoring_wmmse as restore


solver = freq.port.solver
phy = freq.ladder.phy
adjoint = freq.moves.adjoint


def pilot_draws(seed, slots, rb_count, draws, salt):
    rng = np.random.default_rng(np.random.SeedSequence([salt, seed]))
    shape = (slots, rb_count, draws, phy.USERS, phy.RX, phy.STREAMS)
    return .5 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def samples(view, channels, pilots, interval):
    blocks = view.ctx.blocks
    begin, end = interval
    selected = np.asarray(solver.spacetime.flatten(view, channels, interval, True))
    expanded = np.repeat(selected, pilots.shape[2], axis=2)
    noise = pilots[begin:end, blocks].swapaxes(0, 1)
    return expanded, noise.reshape(len(blocks), -1, *pilots.shape[-3:])


def pilot_receiver(fields, pilots, rank):
    h, b, s, users, receive, streams = fields.shape
    active = (np.arange(receive) < rank[..., None]).reshape(b, streams)
    observed = fields + pilots[None] * active[None, :, None, None, None, :]
    layout = observed.reshape(h, b, s, users, receive, users, receive).swapaxes(-3, -2)
    return phy.estimate_combiners(layout, rank[None, :, None], 2)


def mse_auxiliary(channels, wave, pilots, rank):
    h, b, s, ends, dims = channels.shape
    users, receive = ends // phy.RX, phy.RX
    native = channels.reshape(h, b, s, users, receive, dims)
    fields = native @ wave[None, :, None, None]
    receive_weights = pilot_receiver(fields, pilots, rank)
    combined = adjoint(receive_weights) @ fields
    wanted = np.stack([combined[..., u, :, receive * u:receive * (u + 1)]
                       for u in range(users)], axis=-3)
    desired = np.diagonal(wanted, axis1=-2, axis2=-1)
    total = (abs(combined)**2).sum(-1) + (abs(receive_weights)**2).sum(-2)
    mse = np.divide(total - abs(desired)**2, total, out=np.ones_like(total), where=total > 1e-30)
    mse = np.maximum(mse, 1e-12)
    scaling = np.divide(desired, total, out=np.zeros_like(desired), where=total > 1e-30)
    return native, receive_weights * scaling[..., None, :], mse


def per_band(model, wave, rank):
    channels, pilots = model
    weight = wave.reshape(*wave.shape[:-3], -1, wave.shape[-1])
    _, _, mse = mse_auxiliary(channels, weight, pilots, rank)
    return -np.log2(mse).sum(-1).mean(2)


class ReceiverBound(solver.RateBound):
    """Quadratic rate objective with each virtual receiver frozen at the current beam."""

    def __init__(self, model, wave, rank, share):
        channels, pilots = model
        h, bands, draws, ends, dims = channels.shape
        receive = phy.RX
        users = ends // receive
        native, fixed, mse = mse_auxiliary(channels, wave, pilots, rank)
        alpha = 1 / mse
        effective = adjoint(native) @ fixed
        norm = (abs(fixed)**2).sum(-2)
        scale = share / (bands * draws * np.log(2))
        self.constant = scale * (np.log(alpha) + 1 - alpha * (1 + norm)).sum((1, 2, 4))
        weighted = effective * alpha[..., None, :]
        self.quadratic = scale * np.einsum("hbsuik,hbsujk->hubij", weighted, effective.conj(), optimize=True)
        self.linear = np.zeros((h, users, bands, dims, ends), dtype=complex)
        pulled = scale * weighted.sum(2)
        for u in range(users):
            self.linear[:, u, ..., receive * u:receive * (u + 1)] = pulled[:, :, u]


def support(view, rank, shape):
    sites, ports, streams = shape[-3:]
    owners = np.repeat(np.eye(sites), ports, axis=0)
    roles = view.ctx.online.roles.T.repeat(ports, axis=0).repeat(phy.RX, axis=-1)
    rank_mask = (np.arange(phy.RX) < rank[..., None]).reshape(*rank.shape[:2], streams)
    legal = roles[None, None] & rank_mask[..., None, :]
    return legal, owners


def preview(view, models, wave, rank, profile):
    legal, owners = support(view, rank, wave.shape)
    shape = wave.shape
    base = wave.reshape(*shape[:2], -1, shape[-1])
    ridge = solver.RIDGE
    result = np.zeros_like(base)
    diagonal = np.arange(base.shape[-2])
    supports = solver.common_support(legal)
    for block, (model, anchor, mask) in enumerate(zip(models, base, rank)):
        bound = ReceiverBound(model, anchor, mask, 1.)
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
    return freq.half_round(result.reshape(shape), view.cap)


def optimize(view, models, initial, rank, prefix, references, config):
    """First recover noisy-receiver QoS. Recompute the noisy rates at every accepted step."""
    legal, owners = support(view, rank, initial.shape)
    original_shape = initial.shape
    wave = initial.copy()
    beam = wave.reshape(*wave.shape[:2], -1, wave.shape[-1])
    shares = [(b - a) * view.post / 8 for a, b in solver.BLOCKS]
    weak = view.ctx.weak
    target = restore.floors(references, weak)
    peers, floor, mean_floor = target
    adjusted = peers, floor - prefix[:, peers], mean_floor - prefix.mean(-1)

    def rates(x):
        return prefix + sum(s * per_band(model, w, ranks).mean(1)
                            for s, model, w, ranks in zip(shares, models, x, rank))

    def deficit(value):
        violation = np.maximum(-restore.margins(value, target), 0.)
        return float(violation.sum() + violation[:, -1].sum())

    state = rates(wave)
    trace = [state.tolist()]
    emitted_path = [wave]
    warm, was_feasible = None, False
    for _ in range(config["iterations"]):
        hard = restore.feasible(state, target)
        if hard != was_feasible:
            warm, was_feasible = None, hard
        weights = (state[:, weak] <= state[:, weak].min() + .03).astype(float)
        weights /= weights.sum()
        bounds = [ReceiverBound(h, v, r, s) for h, v, r, s in zip(models, beam, rank, shares)]
        if hard:
            update, warm = solver.solve_bounded(bounds, beam, legal, owners, weak, adjusted[1], adjusted[2],
                                                view.cap, weights, warm)
        else:
            update, warm = restore.soft_step(bounds, beam, legal, owners, weak, adjusted, view.cap,
                                             config["repair_weak_weight"] * weights, config, warm)
        current_deficit = deficit(state)
        for fraction in (1., .5, .25, .125, .0625):
            trial = freq.half_round((beam + fraction * (update - beam)).reshape(original_shape), view.cap)
            measured = rates(trial)
            legal_rate = restore.feasible(measured, target)
            if hard:
                accept = legal_rate and measured[:, weak].min() > state[:, weak].min() + 1e-7
            else:
                accept = legal_rate or deficit(measured) < current_deficit - 1e-7
            if accept:
                wave, state = trial, measured
                beam = wave.reshape(beam.shape)
                trace.append(state.tolist())
                emitted_path.append(wave)
                break
        else:
            break
    assert not np.any(beam[~legal])
    return wave, state, trace, emitted_path

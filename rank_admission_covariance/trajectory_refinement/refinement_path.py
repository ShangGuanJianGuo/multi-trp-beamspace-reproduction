"""Keep the feasible intermediate steps of the locked Phase 49 iteration."""

from time import perf_counter

import numpy as np

from projected_csi import permitted
from rate_constrained import evaluate as model_rate
from window_mmse import RateBound, expand, fit_modes, power, solve_bound


CHECKPOINTS = (0, 2, 4, 8, 12)


def refine_path(case, models, wave, rank, forecast, references):
    start = perf_counter()
    weak = case.ctx.weak
    peers = np.arange(rank.shape[-1]) != weak
    layers = (np.arange(2) < rank[..., None]).reshape(len(rank), -1)
    allowed = permitted(case.ctx, case.modes) & layers[:, None, None, :]
    beam, active, model, indices, ownership = fit_modes(case, models, wave, allowed)
    share = 6 * case.post / 8
    values = np.full(model.shape[1:3], share)
    peer_floor = .9 * references[:, :, peers].max(1)
    mean_floor = references.mean(2).max(1) - .02
    offset = forecast - model_rate(model, values, beam)
    states = {0: (wave, perf_counter() - start)}
    best = forecast
    dual = None
    steps = 0

    def feasible(rates):
        return ((rates[:, peers] >= peer_floor - 2e-7).all()
                and (rates.mean(1) >= mean_floor - 2e-7).all())

    if not feasible(best):
        return states, steps, perf_counter() - start
    for step in range(1, CHECKPOINTS[-1] + 1):
        objective = (best[:, weak] < best[:, weak].min() + .03).astype(float)
        objective /= objective.sum()
        bound = RateBound(model, beam, share)
        candidate, dual = solve_bound(bound, beam, active, ownership, weak,
                                      peer_floor - offset[:, peers], mean_floor - offset.mean(1),
                                      case.cap, objective, .02, dual)
        for scale in (1., .5, .25, .125, .0625):
            proposed = beam + scale * (candidate - beam)
            next_score = model_rate(model, values, proposed) + offset
            if not feasible(next_score) or next_score[:, weak].min() <= best[:, weak].min() + 1e-7:
                continue
            beam, best = proposed, next_score
            steps = step
            if step in CHECKPOINTS:
                states[step] = (expand(beam, wave.shape, indices), perf_counter() - start)
            break
        else:
            break

    mass = power(beam, ownership)
    assert (mass <= 1 + 2e-7).all() and (mass.sum(0) <= case.cap + 2e-7).all()
    assert (beam[~active] == 0).all()
    duration = perf_counter() - start
    if steps not in states:
        states[steps] = (expand(beam, wave.shape, indices), duration)
    return states, steps, duration

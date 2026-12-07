"""Joint beam refinement with independent desired and interfering channel models."""
import numpy as np

from coordination import ADJ, DET, GRAM, IDENTITY, INV, NUM_STREAMS, NUM_USERS, PORTS, RECEIVERS, merit

STREAM_OWNER = np.arange(NUM_STREAMS) // 2
DESIRED_MASK = (RECEIVERS[:, None, None] == STREAM_OWNER[None, None])
NOISE = 3.0


def rates_and_gradient(desired, cross, available, beams, weak, weight, need_gradient=False):
    """Linear-MMSE total rate and Wirtinger gradient for gated effective fields."""
    flat = beams.reshape(len(beams), -1, NUM_STREAMS)
    shape = (*desired.shape[:2], NUM_USERS, 2, NUM_STREAMS)
    self_field = (desired @ flat[:, None]).reshape(shape)
    external_field = (cross @ flat[:, None]).reshape(shape)
    effective = np.where(DESIRED_MASK, self_field, external_field)
    covariance = GRAM(effective) + NOISE * IDENTITY
    total_log = np.log2(DET(covariance))
    rate = np.zeros_like(total_log)
    removal = []
    for layer in (0, 1):
        h = effective[..., RECEIVERS, :, 2 * RECEIVERS + layer]
        h = np.moveaxis(h, 0, -2)[..., None]
        remaining = covariance - GRAM(h)
        rate += total_log - np.log2(DET(remaining))
        removal.append((remaining, h))
    rate = (rate * available[..., None]).mean(axis=1)
    utility = merit(rate, weak, weight)
    if not need_gradient:
        return utility, rate

    slope = np.full_like(rate, 1 / NUM_USERS)
    slope[:, weak] += weight * (rate[:, weak] < 5)
    slope[np.arange(len(rate)), rate.argmin(axis=-1)] += .5
    inverse = INV(covariance)
    field_term = np.zeros_like(inverse)
    corrections = []
    for remain, h in removal:
        reduced = INV(remain)
        field_term += inverse - reduced
        corrections.append((reduced @ h)[..., 0])
    gradient = field_term @ effective
    for layer, correction in enumerate(corrections):
        for user in range(NUM_USERS):
            gradient[..., user, :, 2*user + layer] += correction[..., user, :]
    gradient *= (available[..., None] * slope[:, None])[..., None, None]
    direct_grad = np.where(DESIRED_MASK, gradient, 0).reshape(*desired.shape[:3], NUM_STREAMS)
    other_grad = np.where(DESIRED_MASK, 0, gradient).reshape(*cross.shape[:3], NUM_STREAMS)
    beam_gradient = (ADJ(desired) @ direct_grad + ADJ(cross) @ other_grad).mean(axis=1)
    return utility, beam_gradient.reshape(beams.shape) / np.log(2)


def energy(beams):
    return (abs(beams)**2).sum(axis=(-2, -1))


def project(proposed, reference, change):
    """Apply the station's per-band peak and complete-interval energy budget."""
    fixed = np.where(change, 0, reference)
    delta = np.where(change, proposed, 0)
    fixed_power = energy(fixed)
    limit_band = np.maximum(1 - fixed_power, 0)
    p = energy(delta)
    factor = np.minimum(1, np.sqrt(limit_band / np.maximum(p, 1e-30)))
    delta = delta * factor[..., None, None]
    limit_window = np.maximum(energy(reference).sum(axis=0) - fixed_power.sum(axis=0), 0)
    factor_window = np.minimum(1, np.sqrt(limit_window / np.maximum(energy(delta).sum(axis=0), 1e-30)))
    return fixed + delta * factor_window[None, :, None, None]


def field_seed(desired, cross, ref, roles, change):
    """Leakage-aware aggregate direction for each supported two-stream link."""
    beam = np.zeros_like(ref)
    samples = desired.shape[1]
    for ue, role in enumerate(roles):
        ports = (np.flatnonzero(role)[:, None] * PORTS + np.arange(PORTS)).ravel()
        receivers = np.arange(NUM_USERS * 2) // 2
        h = desired[:, :, receivers == ue][..., ports].reshape(len(ref), -1, len(ports))
        c = cross[:, :, receivers != ue][..., ports].reshape(len(ref), -1, len(ports))
        inverse = ADJ(c) @ c / samples + NOISE * np.eye(len(ports))
        response = np.linalg.solve(inverse, ADJ(h))
        metric = h @ response
        _, vectors = np.linalg.eigh((metric + ADJ(metric)) * .5)
        streams = slice(ue*2,ue*2+2)
        direction = (response @ vectors[..., -1:-3:-1]).reshape(len(ref), int(role.sum()), PORTS, 2)
        magnitude = (abs(direction)**2).sum(axis=(1,2),keepdims=True)
        budget = (abs(ref[..., streams])**2).sum(axis=(1,2),keepdims=True)
        beam[:, role, :, streams] = direction * np.sqrt(budget/np.maximum(magnitude,1e-20))
    return project(beam, ref, change)


def ascend(desired, cross, available, ref, start, change, weak, weight, iterations=18):
    """Whole-interval projected ascent with a monotone backtracking line search."""
    candidate = start
    step = .8
    for _ in range(iterations):
        objective, gradient = rates_and_gradient(desired,cross,available,candidate,weak,weight,True)
        gradient = np.where(change,gradient,0)
        norm = np.sqrt((abs(gradient)**2).sum(axis=(1,2,3),keepdims=True))
        gradient = gradient / np.maximum(norm,1e-14)
        for _ in range(9):
            trial = project(candidate + step * gradient, ref, change)
            new_value, _ = rates_and_gradient(desired,cross,available,trial,weak,weight)
            if new_value.mean() > objective.mean() + 1e-10:
                candidate = trial
                step = min(1.2, step*1.4)
                break
            step *= .5
        else:
            break
    return candidate


def alternatives(desired, cross, available, reference, roles, change, weak):
    seed = field_seed(desired,cross,reference,roles,change)
    bank = [seed]
    for start, weight in ((reference,2.), (seed,0.), (seed,4.)):
        bank.append(ascend(desired,cross,available,reference,start,change,weak,weight))
    return bank

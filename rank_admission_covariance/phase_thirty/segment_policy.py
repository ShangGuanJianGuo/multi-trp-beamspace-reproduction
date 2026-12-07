"""Segment-aware rate accounting and mixed-integer selection for real waveforms."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from hybrid_precoding import energy


def wire_values(waves, cap):
    """Round to the announced coefficient format, with a deterministic local limiter."""
    raw = np.ascontiguousarray(waves, dtype="<c8")
    value = raw.astype(complex)
    peak = energy(value)
    limiter = np.minimum(1, 1 / np.sqrt(np.maximum(peak, 1e-30)))
    value *= limiter[..., None, None]
    total = energy(value).sum(axis=-2)
    limiter = np.minimum(1, np.sqrt(cap / np.maximum(total, 1e-30)))
    value *= limiter[..., None, :, None, None]
    return value


def send(segments, reference, cap):
    """Return the wire-decoded values and charge the complete two-message payload."""
    words = np.ascontiguousarray(segments, dtype="<c8")
    if len(words) == 1:
        words = np.repeat(words, 2, axis=0)
    binary = words.tobytes(order="C")
    assert len(binary) * 8 == 2 * reference.size * 64
    assembled = np.frombuffer(binary, dtype="<c8").reshape(words.shape)
    return wire_values(assembled[:len(segments)], cap), len(binary) * 8


def select_segments(rates, waves, prefix, fraction, floors, weak, cap, limit=1):
    """Use a single feasible policy on the whole interval."""
    # rates[t][action,band,user]. Each band has one independent action per segment.
    segments = len(rates)
    bands, users = rates[0].shape[1:]
    counts = np.asarray([x.shape[0] * bands for x in rates])
    by_segment = np.r_[0, np.cumsum(counts)]
    station_count = len(cap)
    segments_rows = segments * station_count
    occupancy = np.zeros((segments * bands, by_segment[-1]))
    power = np.zeros((segments_rows, by_segment[-1]))
    effect = np.zeros((users, by_segment[-1]))
    for i, (table, beam) in enumerate(zip(rates, waves)):
        m = len(table)
        left, right = by_segment[i:i+2]
        occupancy[i * bands:(i + 1) * bands, left:right] = np.kron(np.eye(bands), np.ones((1, m)))
        power[i * station_count:(i + 1) * station_count, left:right] = (
            energy(beam).transpose(2, 1, 0).reshape(station_count, -1))
        effect[:, left:right] = table.transpose(2, 1, 0).reshape(users, -1) * fraction[i] / bands
    other = np.arange(users) != weak
    matrix = np.vstack((occupancy, effect[other], effect.mean(axis=0), power))
    lo = np.r_[np.ones(len(occupancy)), .9 * floors[other] - prefix[other],
               floors.mean() - .02 - prefix.mean(), np.zeros(segments_rows)]
    hi = np.r_[np.ones(len(occupancy)), np.full(users, np.inf), np.tile(cap + 4e-8, segments)]
    response = milp(-effect[weak], integrality=np.ones(by_segment[-1]), bounds=Bounds(0, 1),
                    constraints=LinearConstraint(matrix, lo, hi),
                    options={"time_limit": limit, "mip_rel_gap": .001})
    if response.x is None:
        return None, False
    chosen = np.rint(response.x)
    certificate = matrix @ chosen
    if np.any(certificate < lo - 7e-8) or np.any(certificate > hi + 7e-8):
        return None, False
    index = [chosen[l:r].reshape(bands, -1).argmax(axis=1) for l, r in zip(by_segment[:-1], by_segment[1:])]
    return index, response.success

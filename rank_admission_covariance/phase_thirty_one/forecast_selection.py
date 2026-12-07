"""Protect predicted service under both channel hypotheses."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from hybrid_precoding import energy


def select_forecast(tables, waves, prefix, weights, baseline, weak, cap):
    hypotheses, _, bands, users = tables[0].shape
    stations = len(cap)
    segments = len(waves)
    breaks = np.r_[0, np.cumsum([len(w) * bands for w in waves])]
    n = breaks[-1]
    one = np.zeros((segments * bands, n))
    power = np.zeros((segments * stations, n))
    value = np.zeros((hypotheses, users, n))
    for i, (table, bank, w) in enumerate(zip(tables, waves, weights)):
        lo, hi = breaks[i:i+2]
        one[i*bands:(i+1)*bands, lo:hi] = np.kron(np.eye(bands), np.ones((1, len(bank))))
        power[i*stations:(i+1)*stations, lo:hi] = energy(bank).transpose(2, 1, 0).reshape(stations, -1)
        value[:, :, lo:hi] = table.transpose(0, 3, 2, 1).reshape(hypotheses, users, -1) * w / bands
    peers = np.arange(users) != weak
    matrix = np.concatenate((one, value[:, peers].reshape(-1, n), value.mean(axis=1), power))
    low = np.r_[np.ones(len(one)), (.9*baseline[:, peers]-prefix[:, peers]).ravel(),
                baseline.mean(axis=1)-.02-prefix.mean(axis=1), np.zeros(len(power))]
    high = np.r_[np.ones(len(one)), np.full(hypotheses*users, np.inf), np.tile(cap+4e-8, segments)]
    optimum = milp(-value[:, weak].mean(axis=0), integrality=np.ones(n), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(matrix, low, high),
                   options={"time_limit": 1, "mip_rel_gap": .001})
    if optimum.x is None:
        return None
    picked = np.rint(optimum.x)
    actual = matrix @ picked
    if np.any(actual < low-7e-8) or np.any(actual > high+7e-8):
        return None
    return [picked[a:b].reshape(bands, -1).argmax(axis=1) for a,b in zip(breaks[:-1],breaks[1:])]

"""A common deterministic workload for all candidate and reference comparisons."""

import warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def select(row, values, margin=(0., 0.)):
    table, prefix, comparisons = values
    h, actions, bands, users = table.shape
    weak = int(row["weak"])
    peers = np.arange(users) != weak
    cap = row["cap"]
    scale = float(row["share"]) / bands
    size = bands * actions
    value = table.transpose(0, 3, 2, 1).reshape(h, users, size) * scale
    occupancy = np.kron(np.eye(bands), np.ones((1, actions)))
    power = row["energy"].transpose(2, 1, 0).reshape(len(cap), size)
    floor = .9 * comparisons[:, :, peers].max(1) - prefix[:, peers] + margin[0]
    mean = comparisons.mean(2).max(1) - .02 - prefix.mean(1) + margin[1]
    a = np.vstack((occupancy, value[:, peers].reshape(-1, size), value.mean(1), power))
    lower = np.r_[np.ones(bands), floor.ravel(), mean, np.zeros(len(cap))]
    upper = np.r_[np.ones(bands), np.full(h * users, np.inf), cap + 4e-8]
    options = {"node_limit": 2048, "threads": 1, "mip_rel_gap": 1e-7, "mip_feasibility_tolerance": 1e-8}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*mip_feasibility_tolerance",
                                category=RuntimeWarning)
        result = milp(-value[:, weak].mean(0), integrality=np.ones(size), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(a, lower, upper), options=options)
    picked = None
    if result.x is not None:
        indicator = np.rint(result.x)
        audit = a @ indicator
        if np.all(audit >= lower - 7e-8) and np.all(audit <= upper + 7e-8):
            picked = indicator.reshape(bands, actions).argmax(1)
    dual = getattr(result, "mip_dual_bound", None)
    return picked, int(result.status), None if dual is None or not np.isfinite(dual) else float(dual)

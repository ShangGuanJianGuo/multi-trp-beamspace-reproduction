"""Score the dual-protected finite library with strict solver tolerances."""

import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import rank_joint_policy as parent


def choose(effect, energy, prefix, weak, cap, controls):
    candidates, bands, users = effect.shape
    rates = effect.transpose(2, 1, 0).reshape(users, -1)
    power = energy.transpose(2, 1, 0).reshape(len(cap), -1)
    peers = np.arange(users) != weak
    occupancy = np.kron(np.eye(bands), np.ones((1, candidates)))
    matrix = np.vstack((occupancy, rates[peers], rates.mean(0), power))
    minimum = np.r_[np.ones(bands), .9 * controls[:, peers].max(0) - prefix[peers],
                    controls.mean(1).max() - .02 - prefix.mean(), np.zeros(len(cap))]
    maximum = np.r_[np.ones(bands), np.full(users, np.inf), cap + 4e-8]
    size = rates.shape[1]
    options = {"time_limit": 5., "mip_rel_gap": 1e-7, "mip_feasibility_tolerance": 1e-8}
    with warnings.catch_warnings():
        # SciPy forwards this HiGHS option while reporting it as unrecognized.
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*mip_feasibility_tolerance",
                                category=RuntimeWarning)
        response = milp(-rates[weak], integrality=np.ones(size), bounds=Bounds(0, 1),
                        constraints=LinearConstraint(matrix, minimum, maximum), options=options)
    selection = None
    if response.x is not None:
        rounded = np.rint(response.x)
        verified = matrix @ rounded
        violation = np.maximum(minimum - verified, verified - maximum).max()
        if violation > 7e-8:
            raise ValueError(f"Uncertified integer waveform, maximum violation {violation:.3g}")
        selection = rounded.reshape(bands, candidates).argmax(1)
    dual = getattr(response, "mip_dual_bound", None)
    bound = float(prefix[weak] - dual) if dual is not None and np.isfinite(dual) else None
    return selection, int(response.status), bound


def scored(case, bank, raw, matched, wide):
    bands = len(case.ctx.blocks)
    weak = case.ctx.weak
    rates = raw * (6 * case.post / 8 / bands)
    controls = np.stack((matched, wide))
    energy = parent.ladder.energy(bank[3])
    index, status, bound = choose(rates, energy, case.prefix, weak, case.cap, controls)
    rate, bits = parent.score_selected(case, bank, index, matched)
    protected = parent.ceiling.protected
    if index is not None:
        reference = case.prefix + rates[index, np.arange(bands)].sum(0)
        np.testing.assert_allclose(rate, reference, rtol=0, atol=parent.ceiling.EPSILON)
        assert protected(rate, controls, weak)
        if protected(matched, controls, weak) and matched[weak] > rate[weak]:
            rate, bits = matched, None
    return dict(rate=rate.tolist(), status=status, bound=bound,
                transmitted_bits=bits, protected=protected(rate, controls, weak))

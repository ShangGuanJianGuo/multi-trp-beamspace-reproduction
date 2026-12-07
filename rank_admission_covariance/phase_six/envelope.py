"""Optimistic rate-region diagnostic for a finite bank of physical waveforms."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def lower_tail_envelope(rates, weak, service_fraction, mean_loss):
    """Relax one waveform per subband to fractional time sharing across that subband."""
    cases, modes, bands, users = rates.shape
    ref = rates[:, 0].mean(axis=1)
    tail_count = (cases + 4) // 5
    weak_ref = ref[np.arange(cases), weak]
    first_tail = float(np.sort(weak_ref)[:tail_count].mean())
    weighted = rates.transpose(0, 2, 1, 3) / bands
    weak_rate = np.take_along_axis(weighted, weak[:, None, None, None], axis=-1)[..., 0]
    other_users = np.stack([np.flatnonzero(np.arange(users) != u) for u in weak])
    other_rates = np.take_along_axis(weighted, other_users[:, None, None, :], axis=-1)

    weights = cases * bands * modes
    variables = weights + 1 + cases
    columns = np.arange(weights).reshape(cases, bands, modes)
    scene = np.arange(cases)
    assignments = np.arange(cases * bands).repeat(modes)
    simplex = coo_matrix((np.ones(weights), (assignments, columns.ravel())),
                         shape=(cases * bands, variables)).tocsr()
    service_rows = 1 + np.arange(cases * (users - 1)).reshape(cases, 1, 1, users - 1)
    tail_rows = 1 + cases * (users - 1) + scene
    inequalities = coo_matrix((
        np.concatenate((-weighted.mean(axis=-1).ravel(), -other_rates.ravel(), -weak_rate.ravel(),
                        np.ones(cases), -np.ones(cases))),
        (np.concatenate((np.zeros(weights, dtype=int),
                         np.broadcast_to(service_rows, other_rates.shape).ravel(),
                         np.repeat(tail_rows, bands * modes), tail_rows, tail_rows)),
         np.concatenate((columns.ravel(), np.broadcast_to(columns[..., None], other_rates.shape).ravel(),
                         columns.ravel(), np.full(cases, weights), weights + 1 + scene)))),
        shape=(1 + cases * users, variables)).tocsr()
    minima = np.take_along_axis(ref, other_users, axis=-1) * service_fraction
    rhs = np.r_[-cases * (ref.mean() - mean_loss), -minima.ravel(), np.zeros(cases)]
    objective = np.r_[np.zeros(weights), -1., np.full(cases, 1 / tail_count)]
    result = linprog(objective, A_ub=inequalities, b_ub=rhs, A_eq=simplex,
                     b_eq=np.ones(cases * bands), bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(result.message)

    upper = float(-result.fun)
    return dict(reference_tail=first_tail, relaxed_tail=upper,
                absolute_upper=upper-first_tail, relative_upper=upper/first_tail-1,
                mean_floor=float(ref.mean()-mean_loss), modes=modes, scenes=cases)

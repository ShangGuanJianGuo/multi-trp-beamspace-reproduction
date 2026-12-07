"""Select delay/angle atoms that also explain coherent archived motion."""

import numpy as np
from scipy.fft import fftn
from scipy.optimize import minimize

from joint_refinement import joint_fit
from ray_prediction import aperture, tone
from spectral_prediction import MAX_PHASE


def refine_support(residual, axis, start, bounds):
    scale = np.sqrt(len(axis))

    def objective(state):
        atom = np.exp(1j * (axis @ state)) / scale
        product = residual @ atom.conj()
        jacobian = -1j * (residual @ (atom.conj()[:, None] * axis))
        value = -np.vdot(product, product).real
        gradient = -2 * np.real(product.conj() @ jacobian)
        return float(value), gradient

    fit = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                   options=dict(maxiter=16, ftol=1e-8, gtol=1e-5))
    return fit.x if np.isfinite(fit.fun) else start


def select_support(history, points):
    past, receivers, delay, nx, ny = history.shape
    shape = (past, delay, nx, ny)
    padded = (4 * past, 2 * delay, 2 * nx, 2 * ny)
    temporal = 2 * np.pi * np.fft.fftfreq(padded[0])
    f, x, y = (np.fft.fftfreq(m) * n for m, n in zip(padded[1:], shape[1:]))
    tf, df, xf, yf = np.ix_(temporal, f, x / nx, y / ny)
    valid = ((abs(tf) <= MAX_PHASE) & (df <= 0) & (xf ** 2 + yf ** 2 <= .25 + 1e-12))
    dates = np.repeat(np.arange(-past, 0, dtype=float), len(points))
    axis = np.column_stack((np.tile(2 * np.pi * points, (past, 1)), dates))
    count = 13
    threshold = 2 * np.log1p(count * np.count_nonzero(valid))
    bounds = [(-delay / 2, 0.), (-nx / 2, nx / 2), (-ny / 2, ny / 2), (-MAX_PHASE, MAX_PHASE)]
    samples = history.swapaxes(0, 1).reshape(receivers, -1)
    residual = samples.copy()
    atoms = []
    states = []
    for _ in range(count):
        spectrum = fftn(residual.reshape(receivers, *shape).astype(np.complex64),
                        s=padded, axes=(1, 2, 3, 4))
        beam_power = np.sum(abs(spectrum) ** 2, axis=0) / samples.shape[-1]
        beam_power[~valid] = -np.inf
        for _ in range(4):
            peak = np.unravel_index(beam_power.argmax(), padded)
            if beam_power[peak] < threshold:
                return np.asarray(states).reshape(-1, 4)
            ti, fi, xi, yi = peak
            initial = np.asarray([f[fi], x[xi], y[yi], temporal[ti]])
            state = refine_support(residual, axis, initial, bounds)
            vector = np.exp(1j * (axis @ state)) / np.sqrt(len(axis))
            if not atoms or np.max(abs(np.asarray(atoms).conj() @ vector)) < .98:
                break
            beam_power[peak] = -np.inf
        else:
            break
        states.append(state)
        atoms.append(vector)
        basis = np.stack(atoms, axis=1)
        gram = basis.conj().T @ basis + .015 * np.eye(len(atoms))
        gain = np.linalg.solve(gram, (samples @ basis.conj()).T).T
        residual = samples - gain @ basis.T
    return np.asarray(states).reshape(-1, 4)


def forecast_link(archive, response, probes, blocks, times, points):
    past, rx, ports, rbs = archive.shape
    assert (ports, rbs) == (32, 48)
    history = archive.transpose(0, 1, 3, 2).reshape(past, rx, rbs, 4, 8)
    state = select_support(history, points)
    if len(state) == 0:
        return np.zeros_like(archive), np.zeros((len(times), rbs, rx, ports), complex), 0
    library = np.stack([tone(points, row[:3]) for row in state], axis=1)
    measured = response.transpose(1, 0, 2).reshape(rx, -1)
    atoms, slopes, gain, _ = joint_fit(history, measured, library, state, points, probes, blocks)
    time = np.r_[np.arange(-past, 0), times]
    signal = (np.exp(1j * time[:, None] * slopes)[:, None] * gain) @ atoms.T
    signal = signal.reshape(len(time), rx, rbs, ports)
    return signal[:past].transpose(0, 1, 3, 2), signal[past:].transpose(0, 2, 1, 3), len(state)


def predict(observation, ladder):
    decoded = [packet.decode(2, modes, observation.ctx.blocks, observation.sample_0.shape)
               for modes, packet in zip(observation.halves, observation.messages)]
    centers = [np.concatenate((a, b), axis=-1) for a, b in zip(*decoded)]
    residual = observation.history.astype(complex) / observation.scale
    times = np.arange(9) / 8
    points = aperture((48, 4, 8))
    direct = np.zeros_like(observation.prior)
    count = np.zeros(residual.shape[1:3], dtype=int)
    for user, station in np.ndindex(residual.shape[1:3]):
        modes = observation.modes[station]
        if modes.shape[-1]:
            fitted, future, n = forecast_link(residual[:, user, station], centers[station][:, user],
                                             modes, observation.ctx.blocks, times, points)
            residual[:, user, station] -= fitted
            direct[:, :, user, station] = future
            count[user, station] = n

    empty = np.zeros_like(observation.prior[0])
    mask = np.zeros_like(observation.ctx.online.roles)
    noise_forecast = ladder.physical.forecast(residual, empty, mask, 1., times)["pencil"]
    predicted = ladder.projected_truth(direct + noise_forecast, observation.ctx.blocks, observation.modes)
    phase = ladder.past_phase(residual, observation.modes, observation.ctx.blocks, 1.)
    reports = []
    for station, modes in enumerate(observation.modes):
        received = centers[station]
        if modes.shape[-1]:
            average = predicted[0, :, :, station, :, :modes.shape[-1]][observation.ctx.blocks].mean(1)
            error = received - average
            variance = np.mean(abs(error) ** 2, axis=(2, 3), keepdims=True)
            factor = np.clip(1 - .125 / np.maximum(variance, 1e-12), 0, 1)
            received = average + error * factor
        reports.append(received)
    forecast = ladder.timing.prior.innovation_model(predicted, observation.ctx, observation.modes,
                                                    reports, phase, times[1:])
    return forecast, count

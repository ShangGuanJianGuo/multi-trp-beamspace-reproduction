"""Causal delay/array denoising and short-horizon Doppler prediction."""
import numpy as np

PREDICTION_TIMES = np.asarray((.125, 1.))
MAX_PHASE = 1.55  # Radians per four milliseconds, fixed for both layouts.


def denoise_projection(history, current):
    """Return snapshots in a common historical transmit subspace."""
    impulse = np.fft.ifft(history,axis=-1,norm="ortho")
    delay_power = np.mean(abs(impulse)**2,axis=(0,1,2))
    delay = np.maximum(1 - 1.08/np.maximum(delay_power,1e-20),0)
    cleaned = np.fft.fft(impulse*delay,axis=-1,norm="ortho").transpose(0,3,1,2)
    rows = cleaned.reshape(-1,cleaned.shape[-1])
    covariance = rows.conj().T @ rows / len(rows)
    value,basis = np.linalg.eigh(covariance)
    residual_noise = float(np.mean(delay**2))
    keep = value > 1.45*residual_noise + 1e-12
    if not keep.any():
        return None
    basis = basis[:,keep]
    shrink = 1-residual_noise / value[keep]
    samples = cleaned @ basis * shrink
    last = None
    if current is not None:
        cir = np.fft.ifft(current,axis=-1,norm="ortho") * delay
        spatial = np.fft.fft(cir,axis=-1,norm="ortho").transpose(2,0,1)
        last = spatial @ basis * shrink
    return samples,last,basis


def component_doppler(samples, current, at):
    """Estimate one Doppler pole per transmit component and anchor measured links at t=0."""
    history_time = np.arange(-len(samples),0)
    lag = (samples[1:] * samples[:-1].conj()).sum(axis=(0,1,2))
    phase = np.clip(np.angle(lag),-MAX_PHASE,MAX_PHASE)
    aligned = samples * np.exp(-1j*history_time[:,None,None,None]*phase)
    weights = np.arange(1.,len(samples)+1)**.5
    origin = np.average(aligned,axis=0,weights=weights)
    if current is not None:
        origin = .40*origin + .60*current
    return origin * np.exp(1j*at[:,None,None,None]*phase)


def poles(values, order):
    """Temporal signal-space invariance over shared frequency and antenna snapshots."""
    u = np.linalg.eigh(values)[1][:,-order:]
    evolution = np.linalg.lstsq(u[:-1],u[1:],rcond=1e-6)[0]
    roots = np.linalg.eigvals(evolution)
    return roots


def link_pencil(samples, current, at):
    t = len(samples)
    y = samples.reshape(t,-1)
    covariance = y @ y.conj().T / y.shape[1]
    eigvals = np.linalg.eigvalsh(covariance)
    candidate = poles(covariance,2)
    distinguish = abs(np.angle(candidate[0]*candidate[1].conj())) >= .18
    if eigvals[-2] / max(eigvals[-1],1e-20) < .035 or not distinguish or min(abs(candidate)) < .55:
        candidate = poles(covariance,1)
    angles = np.clip(np.angle(candidate),-MAX_PHASE,MAX_PHASE)
    measured_times = np.arange(-t,0)
    weights = np.ones(t)
    if current is not None:
        measured_times = np.r_[measured_times,0]
        weights = np.r_[weights,3.]
        y = np.concatenate((y,current.reshape(1,-1)),axis=0)
    design = np.exp(1j*measured_times[:,None]*angles)
    adjoint = design.conj().T * weights
    coefficients = np.linalg.solve(adjoint@design + .025*np.eye(len(angles)),adjoint@y)
    values = np.exp(1j*at[:,None]*angles) @ coefficients
    return values.reshape(len(at),*samples.shape[1:])


def forecast(history, visible, roles, scale, time=PREDICTION_TIMES, latest=None):
    """Predict channels using four arrived snapshots and actual service-link input.

    An optionally received dense packet is considered time zero only at its
    arrival. The caller controls when that forecast may be dispatched.
    """
    future = np.asarray(time,dtype=float)
    visible = visible.transpose(1,2,3,4,0)
    if latest is not None:
        latest = latest.transpose(1,2,3,4,0)
    users,stations,rx,tx,rb = history.shape[1:]
    outputs = {key:np.zeros((len(future),rb,users,stations,rx,tx),dtype=complex)
               for key in ("static","phase","pencil")}
    for ue,trp in np.ndindex(roles.shape):
        known = visible[ue,trp] if roles[ue,trp] else None
        if latest is not None:
            known = .5*known + .5*latest[ue,trp] if known is not None else latest[ue,trp]
        latent = denoise_projection(history[:,ue,trp]/scale,known)
        if latent is None:
            if known is not None:
                for output in outputs.values():
                    output[:,:,ue,trp] = known.transpose(2,0,1)
            continue
        samples,current,basis = latent
        stale = samples[-1] if current is None else .40*samples[-1]+.60*current
        static = np.broadcast_to(stale,(len(future),*stale.shape))
        for key, estimate in (("static",static),("phase",component_doppler(samples,current,future)),
                              ("pencil",link_pencil(samples,current,future))):
            outputs[key][:,:,ue,trp] = estimate @ basis.conj().T
    return outputs

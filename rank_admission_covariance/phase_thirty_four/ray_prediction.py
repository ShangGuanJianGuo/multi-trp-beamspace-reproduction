"""Fit per-path temporal slopes using spatial and wideband structure."""
import numpy as np
from scipy.optimize import minimize

from spectral_prediction import MAX_PHASE


def aperture(shape):
    """Centered index positions, with one parameter per aperture length."""
    axes = [(np.arange(n) - (n-1)/2) / n for n in shape]
    return np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)


def tone(points, params):
    return np.exp(2j*np.pi*(points @ params)) / np.sqrt(len(points))


def continuous_center(samples, points, start, bounds):
    def evaluate(value):
        v = tone(points,value)
        observed = samples @ v.conj()
        part = -2j*np.pi*(samples @ (v.conj()[:,None]*points))
        return -float(np.vdot(observed,observed).real), -2*(observed.conj() @ part).real

    out = minimize(evaluate,start,jac=True,bounds=bounds,method="L-BFGS-B",
                   options=dict(maxiter=14,ftol=1e-9,gtol=1e-5))
    return out.x if np.isfinite(out.fun) else start


def modal_geometry(group, points, maximum=9):
    """Joint-support pursuit over historical dates and the two receive ports."""
    shape = group.shape[-3:]
    matrix = group.reshape(-1,np.prod(shape))
    rest = matrix.copy()
    window = tuple(2*n for n in shape)
    grid = [np.fft.fftfreq(k)*n for k,n in zip(window,shape)]
    freq, x, y = np.meshgrid(*grid,indexing="ij")
    valid = (freq<=0) & ((x/shape[1])**2+(y/shape[2])**2<=.25+1e-12)
    bounds = [(-shape[0]/2,0),(-shape[1]/2,shape[1]/2),(-shape[2]/2,shape[2]/2)]
    model = []
    complex_variance = 1.
    least = 6 * len(matrix)*complex_variance
    for _ in range(maximum):
        fft = np.fft.fftn(rest.reshape(-1,*shape),s=window,axes=(-3,-2,-1))
        strength = np.sum(abs(fft)**2,axis=0)/len(points)
        strength[~valid] = -np.inf
        idx = np.unravel_index(strength.argmax(),strength.shape)
        if strength[idx] < least:
            break
        initial = np.asarray([gr[c] for gr,c in zip(grid,idx)])
        ongoing = tone(points,continuous_center(rest,points,initial,bounds))
        if model and np.max(abs(np.asarray(model).conj() @ ongoing)) > .94:
            break
        model.append(ongoing)
        atoms = np.stack(model,axis=1)
        gram = atoms.conj().T @ atoms
        coeff = np.linalg.solve(gram+.015*np.eye(len(model)),(matrix @ atoms.conj()).T).T
        rest = matrix - coeff @ atoms.T
    if not model:
        return np.empty((len(points),0),complex)
    return np.stack(model,axis=1)


def band_observation(atoms, span, blocks):
    """Evaluate the same projected band means sent by each receiver."""
    ports = span.shape[1]
    paths = atoms.shape[-1]
    field = atoms.reshape(blocks.size,ports,paths).transpose(2,0,1)
    return np.concatenate([(field[:,rb] @ span[b]).mean(1) for b,rb in enumerate(blocks)],axis=1).T


def fit_doppler(history, atoms, design, target, weight):
    """Variable projection fits slopes while solving the complex amplitudes exactly."""
    d,r = history.shape[:2]
    ages = np.arange(-d,0,dtype=float)
    y = history.reshape(d,r,-1) @ atoms.conj()
    gram = atoms.conj().T @ atoms
    modes = len(gram)
    eye = np.eye(modes)
    old = np.linalg.solve(gram+.015*eye,y.reshape(-1,modes).T).T.reshape(d,r,modes)
    lag = (old[1:]*old[:-1].conj()).sum(axis=(0,1))
    start = np.clip(np.angle(lag),-MAX_PHASE,MAX_PHASE)
    prior_penalty = .06*np.mean(abs(old)**2,axis=(0,1))
    measurement_gram = design.conj().T @ design
    measurement_inner = target @ design.conj()
    stable = weight*measurement_gram + .03*eye
    center = weight*measurement_inner

    def profile(phase, return_amplitudes=False):
        rot = np.exp(1j*ages[:,None]*phase)
        system = (rot.conj().T @ rot)*gram + stable
        product = (y*rot[:,None].conj()).sum(0) + center
        a = np.linalg.solve(system,product.T).T
        if return_amplitudes:
            return a
        coefficient = rot[:,None]*a
        residual_projection = y - coefficient @ gram.T
        separation = phase-start
        # Constant observation energy is omitted.
        loss = -np.vdot(a,product).real + np.sum(prior_penalty*separation**2)
        gradient = -2*np.real((residual_projection.conj()*(1j*ages[:,None,None]*coefficient)).sum(axis=(0,1)))
        gradient += 2*prior_penalty*separation
        return loss,gradient

    fit = minimize(profile,start,jac=True,bounds=[(-MAX_PHASE,MAX_PHASE)]*modes,method="L-BFGS-B",
                   options=dict(maxiter=32,ftol=2e-10,gtol=2e-5))
    selected = fit.x if np.isfinite(fit.fun) and fit.fun<=profile(start)[0]+1e-8 else start
    return selected,profile(selected,True)


def predict_link(arch, response, span, blocks, times, points):
    past, rx, ports, rbs = arch.shape
    assert (ports,rbs)==(32,48)
    trace = arch.transpose(0,1,3,2).reshape(past,rx,rbs,4,8)
    basis = modal_geometry(trace,points)
    if basis.shape[1]==0:
        return np.zeros_like(arch),np.zeros((len(times),rbs,rx,ports),complex),0
    sight = band_observation(basis,span,blocks)
    obs = response.transpose(1,0,2).reshape(rx,-1)
    period, amplitude = fit_doppler(trace,basis,sight,obs,blocks.shape[1])
    all_times = np.r_[np.arange(-past,0),times]
    temporal = np.exp(1j*all_times[:,None]*period)
    fields = (temporal[:,None]*amplitude) @ basis.T
    fields = fields.reshape(len(all_times),rx,rbs,ports)
    return fields[:past].transpose(0,1,3,2),fields[past:].transpose(0,2,1,3),len(period)


def phase_model(case, projector, phase_estimator, innovation, physical):
    """Use only archived samples and the same decoded center reports as the control."""
    decoded = [p.decode(2,q,case.ctx.blocks,case.sample_0.shape) for q,p in zip(case.halves,case.messages)]
    centers = [np.concatenate((a,b),axis=-1) for a,b in zip(*decoded)]
    archive = case.history.astype(complex)/case.scale
    times = np.arange(9)/8
    points = aperture((48,4,8))
    left = archive.copy()
    rays = np.zeros_like(case.prior)
    ranks = np.zeros(archive.shape[1:3],int)
    for u,l in np.ndindex(archive.shape[1:3]):
        p = case.modes[l]
        if p.shape[-1]==0:
            continue
        prior, forecasts, rank = predict_link(archive[:,u,l],centers[l][:,u],p,case.ctx.blocks,times,points)
        left[:,u,l] -= prior
        rays[:,:,u,l] = forecasts
        ranks[u,l] = rank
    blank = np.zeros_like(case.prior[0])
    remain = physical.forecast(left,blank,np.zeros_like(case.ctx.online.roles),1.,times)["pencil"]
    field = projector(rays+remain,case.ctx.blocks,case.modes)
    phase = phase_estimator(left,case.modes,case.ctx.blocks,1.)
    anchored = []
    for l,basis in enumerate(case.modes):
        full = centers[l]
        if basis.shape[-1]:
            prior = field[0,:,:,l,:,:basis.shape[-1]][case.ctx.blocks].mean(axis=1)
            delta = full-prior
            level = np.mean(abs(delta)**2,axis=(2,3),keepdims=True)
            shrink = np.clip(1-.125/np.maximum(level,1e-12),0,1)
            full = prior+shrink*delta
        anchored.append(full)
    return innovation(field,case.ctx,case.modes,anchored,phase,times[1:]),ranks

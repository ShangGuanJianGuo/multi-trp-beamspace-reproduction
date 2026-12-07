"""Jointly refine the parameters of the paths selected from received history."""
import numpy as np
from scipy.optimize import minimize

from ray_prediction import aperture, band_observation, fit_doppler, modal_geometry
from spectral_prediction import MAX_PHASE


def initial_centers(atoms, spatial):
    shaped = atoms.reshape(*spatial,atoms.shape[-1])
    estimates = []
    for axis,n in enumerate(spatial):
        forward = np.take(shaped,np.arange(1,n),axis=axis)
        back = np.take(shaped,np.arange(n-1),axis=axis)
        phase = np.angle((forward*back.conj()).sum(axis=(0,1,2)))
        estimates.append(phase*n/(2*np.pi))
    return np.stack(estimates,axis=1)


def joint_fit(observation, report, basis, parameters, aperture_points, probes, blocks):
    """Variable projection with gradients from both history and projected reports."""
    dates, receivers, *spatial = observation.shape
    raw = observation.reshape(dates,receivers,-1)
    count = len(parameters)
    tau = np.arange(-dates,0,dtype=float)
    width = blocks.shape[1]
    n = len(aperture_points)
    spread = np.asarray([.6,.4,.4,.45])
    minima = np.asarray([-spatial[0]/2,-spatial[1]/2,-spatial[2]/2,-MAX_PHASE])
    maxima = np.asarray([0,spatial[1]/2,spatial[2]/2,MAX_PHASE])
    low = np.maximum(parameters-spread,minima)
    high = np.minimum(parameters+spread,maxima)
    # The negative half of the delay interval is the prescribed simulator convention.
    parameters = np.maximum(np.minimum(parameters,high),low)
    bound = list(zip(low.ravel(),high.ravel()))
    ridge = .03*np.eye(count)
    energy0 = np.mean(abs(raw @ basis.conj())**2,axis=(0,1))
    prior_weight = .04*np.maximum(energy0[:,None],1.) / spread[None]**2

    def profile(vector, amplitudes=False):
        state = vector.reshape(count,4)
        atoms = np.exp(2j*np.pi*(aperture_points @ state[:,:3].T))/np.sqrt(n)
        sight = band_observation(atoms,probes,blocks)
        phase = np.exp(1j*tau[:,None]*state[:,3])
        y = raw @ atoms.conj()
        normal = (phase.conj().T @ phase)*(atoms.conj().T @ atoms)
        normal += width*sight.conj().T @ sight + ridge
        rhs = (y*phase[:,None].conj()).sum(0) + width*(report @ sight.conj())
        gains = np.linalg.solve(normal,rhs.T).T
        if amplitudes:
            return atoms,state[:,3],gains
        coef = phase[:,None]*gains
        error = raw-coef @ atoms.T
        missed = report-gains @ sight.T
        archived = error.conj().reshape(-1,n)
        packed = coef.reshape(-1,count)
        derivative = np.empty_like(state)
        for i in range(3):
            forward = 2j*np.pi*aperture_points[:,i,None]*atoms
            term = np.sum(packed*(archived @ forward),axis=0)
            observed = np.sum(gains*(missed.conj() @ band_observation(forward,probes,blocks)),axis=0)
            derivative[:,i] = -2*np.real(term+width*observed)
        derivative[:,3] = -2*np.real(np.sum(1j*tau[:,None,None]*coef*(error.conj() @ atoms),axis=(0,1)))
        delta = state-parameters
        penalty = np.sum(prior_weight*delta**2)
        derivative += 2*prior_weight*delta
        value = (np.vdot(error,error).real + width*np.vdot(missed,missed).real
                 + .03*np.vdot(gains,gains).real + penalty)
        return float(value),derivative.ravel()

    start = parameters.ravel()
    baseline = profile(start)[0]
    result = minimize(profile,start,jac=True,bounds=bound,method="L-BFGS-B",
                      options=dict(maxiter=38,ftol=1e-9,gtol=1e-4))
    chosen = result.x if np.isfinite(result.fun) and result.fun<=baseline else start
    value = profile(chosen)[0]
    assert value <= baseline+1e-7
    col, speed, strength = profile(chosen,True)
    return col,speed,strength,1-value/max(baseline,1e-30)


def refined_link(arch, response, q, blocks, times, points):
    n,r,p,f = arch.shape
    assert (p,f)==(32,48)
    data = arch.transpose(0,1,3,2).reshape(n,r,f,4,8)
    a = modal_geometry(data,points)
    if a.shape[1]==0:
        return np.zeros_like(arch),np.zeros((len(times),f,r,p),complex),0,0.
    samples = response.transpose(1,0,2).reshape(r,-1)
    previous = band_observation(a,q,blocks)
    velocity,_ = fit_doppler(data,a,previous,samples,blocks.shape[1])
    spatial = initial_centers(a,(f,4,8))
    # Avoid numerical wrapping just at the bounded delay/spatial endpoints.
    spatial[:,0] = np.clip(spatial[:,0],-f/2,0)
    state = np.column_stack((spatial,velocity))
    atoms, slopes, amplitude, objective_gain = joint_fit(data,samples,a,state,points,q,blocks)
    dates = np.r_[np.arange(-n,0),times]
    result = (np.exp(1j*dates[:,None]*slopes)[:,None]*amplitude) @ atoms.T
    result = result.reshape(len(dates),r,f,p)
    return result[:n].transpose(0,1,3,2),result[n:].transpose(0,2,1,3),len(slopes),objective_gain


def predict(case, toolkit):
    decoded = [p.decode(2,q,case.ctx.blocks,case.sample_0.shape) for q,p in zip(case.halves,case.messages)]
    centers = [np.concatenate((a,b),axis=-1) for a,b in zip(*decoded)]
    archive = case.history.astype(complex)/case.scale
    times = np.arange(9)/8
    points = aperture((48,4,8))
    residual = archive.copy()
    inferred = np.zeros_like(case.prior)
    count = np.zeros(archive.shape[1:3],int)
    achieved = np.zeros(archive.shape[1:3])
    for u,l in np.ndindex(archive.shape[1:3]):
        span = case.modes[l]
        if span.shape[-1]:
            fitted,future,rank,delta = refined_link(archive[:,u,l],centers[l][:,u],span,case.ctx.blocks,times,points)
            residual[:,u,l] -= fitted
            inferred[:,:,u,l] = future
            count[u,l] = rank
            achieved[u,l] = delta
    empty = np.zeros_like(case.prior[0])
    extra = toolkit.physical.forecast(residual,empty,np.zeros_like(case.ctx.online.roles),1.,times)["pencil"]
    projection = toolkit.projected_truth(inferred+extra,case.ctx.blocks,case.modes)
    phase = toolkit.past_phase(residual,case.modes,case.ctx.blocks,1.)
    reports = []
    for l,q in enumerate(case.modes):
        datum = centers[l]
        if q.shape[-1]:
            baseline = projection[0,:,:,l,:,:q.shape[-1]][case.ctx.blocks].mean(axis=1)
            delta = datum-baseline
            variance = np.mean(abs(delta)**2,axis=(2,3),keepdims=True)
            shrink = np.clip(1-.125/np.maximum(variance,1e-12),0,1)
            datum = baseline+delta*shrink
        reports.append(datum)
    forecast = toolkit.timing.prior.innovation_model(projection,case.ctx,case.modes,reports,phase,times[1:])
    return forecast,count,achieved

"""Scalable causal CSI frontend and full-network reference waveforms."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import beamspace_receiver_wmmse as bw
import codebook_2d_dft as cb
from phase_one_geometry import circular_noise
from spectral_prediction import denoise_projection, link_pencil
from upstream_inputs import closed_archive, open_reference
from scale_geometry import ray_scene
import numpy as np
import json


UPSTREAM = Path(os.environ.get("MULTITRP_REFERENCE",str(HERE.parents[2]/"reference")))
BANDS = np.arange(48).reshape(12,4)
SCHEDULE = np.repeat([0,1],3)


def initialize(sites, users):
    # The historical receiver caches these indices at import. Each worker runs one
    # scale at a time. Other historical globals (e.g. exhaustive rank patterns) are unused.
    phy = bw.phy
    phy.TRPS, phy.USERS, phy.STREAMS = sites, users, 2*users
    phy.INDICES = np.arange(users)
    phy.model.NONDESIRED = 1-np.eye(users)
    previous = bw.freq.ladder.previous
    previous.USERS, previous.STREAMS = users, 2*users
    cfg = json.loads((HERE.parents[1]/"phase_one"/"protocol.json").read_text())
    cfg["grid"].update(trps=sites, users=users)
    return cfg, open_reference(UPSTREAM, cfg)


def predicted_history(archive):
    times = np.arange(9)/8
    users, sites = archive.shape[1:3]
    out = np.zeros((9,48,users,sites,2,32), dtype=np.complex64)
    for u,l in np.ndindex(users,sites):
        latent = denoise_projection(archive[:,u,l]/.1, None)
        if latent is not None:
            samples, _, basis = latent
            out[:,:,u,l] = link_pencil(samples,None,times) @ basis.conj().T
    return out


def measurement(archive, observed, roles, modes):
    users,sites = roles.shape
    recovered = np.zeros_like(observed)
    projectors = np.zeros((sites,32,32),complex)
    bits = 0
    for l in range(sites):
        past = archive[:,:,l].transpose(0,1,2,4,3).reshape(-1,32)
        _, basis = np.linalg.eigh(past.conj().T @ past)
        basis = basis[:,-modes:]
        projectors[l] = basis @ basis.conj().T
        for u in np.flatnonzero(roles[:,l]):
            low = (observed[:,u,l] @ basis).reshape(12,4,2,modes).mean(1)
            components = np.stack((low.real,low.imag),axis=-1)
            scale = np.float32(max(abs(components).max()/31,1e-12))
            levels = np.rint(components/scale).astype(np.int8).astype(np.int16)+31
            shifts = np.arange(5,-1,-1)
            packed = np.packbits(((levels[...,None]>>shifts)&1).ravel()).tobytes()
            packet = scale.astype("<f4").tobytes()+packed
            bits += len(packet)*8
            decoded = (np.unpackbits(np.frombuffer(packet[4:],np.uint8)).reshape(-1,6)
                       @ (2**shifts) - 31).reshape(components.shape)
            value = np.frombuffer(packet[:4],"<f4")[0]*(decoded[...,0]+1j*decoded[...,1])
            recovered[:,u,l] = np.repeat(value @ basis.conj().T,4,axis=0)
    return recovered, projectors, bits


def anchor(pred, report, proj, roles):
    correction = (report - np.einsum("bulrt,ltj->bulrj",pred[0],proj,optimize=True))
    correction *= roles[None,:,:,None,None]
    return np.asarray(pred[1:]+correction[None],dtype=np.complex64)


def reference_wave(field, roles, cap):
    """User-centric RZF: each UE's two columns share one solve on its serving sites;
    rows for all other UEs enter that same solve. Coherent columns retain site phases."""
    bands, users, sites, rx, tx = field.shape
    wave = np.zeros((bands,sites,tx,2*users),complex)
    for u, mask in enumerate(roles):
        h = field[:,:,mask].transpose(0,1,3,2,4).reshape(bands,2*users,-1)
        ah = h.conj().swapaxes(-1,-2)
        regularized = h @ ah + np.eye(2*users)
        rhs = np.broadcast_to(np.eye(2*users)[:,2*u:2*u+2],(bands,2*users,2))
        columns = ah @ np.linalg.solve(regularized,rhs)
        norms = np.linalg.norm(columns,axis=1,keepdims=True)
        columns /= np.maximum(norms,1e-12)
        wave[:,mask,:,2*u:2*u+2] = columns.reshape(bands,mask.sum(),tx,2)
    power = (abs(wave)**2).sum(axis=(-2,-1),keepdims=True)
    return wave*np.sqrt(cap[None,:,None,None]/(bands*np.maximum(power,1e-12)))


def slot_rate(data, dmrs, view, wave):
    rank=np.full((12,view.ctx.online.roles.shape[0]),2,dtype=np.uint8)
    return bw.freq.ladder.timing.slot_rates(data,dmrs,view.ctx,wave,rank)


def prefix_rate(data,noise,view,start,modes):
    rates=slot_rate(data[:2],noise[:2],view,start)
    return ((view.post-modes/168)*rates[0]+view.post*rates[1])/8


def control_rate(data, noise,view,start,waves,modes):
    prefix=prefix_rate(data,noise,view,start,modes)
    values=[slot_rate(data[a:b],noise[a:b],view,w) for (a,b),w in zip(bw.BLOCKS,waves)]
    return prefix+view.post*np.concatenate(values).sum(0)/8


def setup(cfg,upstream,seed,group):
    users,sites=cfg["grid"]["users"],cfg["grid"]["trps"]
    geometry=dict(cfg["geometry"])
    if group=="shift_uniform":
        geometry.update(spacing_m=235.,speed_mps=[1.5,5.])
    frame={**cfg,"geometry":geometry,"grid":{**cfg["grid"],"history_snapshots":8}}
    scene=ray_scene(seed,group.split("_")[1],frame)
    archive=closed_archive(scene,seed,frame,upstream)
    ages=4*np.arange(4,0,-1)
    plan=upstream.pipeline.plan_interval(archive[-4:],np.ones((users,sites),bool),upstream.noise_power,ages)
    roles=plan.stage2.sparse_role.copy()
    assert roles.shape==(users,sites) and np.all(roles.sum(1)==2)
    hist_power=(abs(archive[-4:])**2).sum(axis=(0,3,4,5))
    weak=int(np.argmin((hist_power*roles).sum(1)))
    ctx=SimpleNamespace(blocks=BANDS,weak=weak,availability=np.ones((48,1)),
                        online=SimpleNamespace(roles=roles))
    view=SimpleNamespace(ctx=ctx,post=1-4*users/168,cap=np.ones(sites))
    obs=np.moveaxis(scene.acquisition,-1,0)
    observed=obs+circular_noise(np.random.default_rng(np.random.SeedSequence([seed,141951])),obs.shape,1.)
    sparse,wide=[measurement(archive[-4:],observed,roles,n) for n in (6,12)]
    assert 12*sites+4*users <= 168
    old=[predicted_history(archive[-count:]) for count in (4,8)]
    h=[anchor(pred,sparse[0],sparse[1],roles) for pred in old]
    start=reference_wave(old[0][1].reshape(12,4,users,sites,2,32).mean(1),roles,view.cap)
    def compose(channel):
        return np.stack([reference_wave(channel[a:b].mean(0).reshape(12,4,users,sites,2,32).mean(1),roles,view.cap)
                         for a,b in bw.BLOCKS])
    actual_plans=[]; model_plans=[]
    for pred, sparse_h in zip(old,h):
        sparse_w=compose(sparse_h)
        actual_plans.extend([sparse_w,compose(anchor(pred,wide[0],wide[1],roles))])
        # No wide report at launch. Predict its innovation only from the sparse view.
        estimated_current=old[0][0]+sparse[0]-np.einsum("bulrt,ltj->bulrj",old[0][0],sparse[1],optimize=True)
        projected_current=np.einsum("bulrt,ltj->bulrj",estimated_current,wide[1],optimize=True)
        band_report=np.repeat(projected_current.reshape(12,4,users,sites,2,32).mean(1),4,axis=0)
        virtual_wide=anchor(pred,band_report,wide[1],roles)
        model_plans.extend([sparse_w,compose(virtual_wide)])
    shape=(8,48,users,2,2*users)
    noise=circular_noise(np.random.default_rng(np.random.SeedSequence([seed,703])),shape,.5)
    virtual=circular_noise(np.random.default_rng(np.random.SeedSequence([seed,842189])),shape,.5)
    data=np.moveaxis(scene.data,-1,1)
    modes=[sites*n for n in (6,12,6,12)]
    controls=np.stack([control_rate(data,noise,view,start,w,n) for w,n in zip(actual_plans,modes)])
    modeled=np.asarray([[control_rate(f,virtual,view,start,w,n) for w,n in zip(model_plans,modes)] for f in h])
    pref=np.stack([prefix_rate(f,virtual,view,start,6*sites) for f in h])
    receiver=SimpleNamespace(**vars(view),data=data,noise=noise,prefix=prefix_rate(data,noise,view,start,6*sites))
    risk=float(np.linalg.norm(h[0]-h[1])/max(np.linalg.norm(h[0]),1e-12))
    return view,receiver,h,pref,modeled,controls,actual_plans[0],risk,[sparse[2],wide[2]],scene.positions_m

"""Independent checks of geometry parity, full interference, IA and frozen evidence."""
import json
import sys
import hashlib
from pathlib import Path
from scale_entry import study
import frontend
from frontend import HERE, np, bw
from phase_one_geometry import ray_scene as frozen_ray


def direct_receiver(h, waves, eps):
    # Separate UE/TRP loop and a general linear solve, independent of the optimized
    # receiver's packed dimensions, NONDESIRED mask, inverse2 and rate evaluator.
    users,sites=h.shape[:2]
    streams=2*users
    out=[]
    cross=[]
    for u in range(users):
        z=sum(h[u,l] @ waves[l] for l in range(sites))
        own=np.arange(2*u,2*u+2)
        other=np.delete(np.arange(streams),own)
        observed=z+eps[u]
        cov=observed[:,other]@observed[:,other].conj().T-(streams-2)*np.eye(2)/2
        vals,mat=np.linalg.eigh(cov)
        cov=(mat*np.maximum(vals,0))@mat.conj().T+np.eye(2)
        useful=observed[:,own]
        filters=np.linalg.solve(cov+useful@useful.conj().T,useful)
        combined=filters.conj().T@z
        desired=abs(combined[np.arange(2),own])**2
        interference=(abs(combined)**2).sum(1)-desired
        out.append(np.log2(1+desired/(interference+(abs(filters)**2).sum(0))).sum())
        cross.append(float((abs(combined[:,other])**2).sum()))
    return np.array(out),np.array(cross)


def check_scale(sites,users):
    cfg,_=frontend.initialize(sites,users)
    rng=np.random.default_rng(9343)
    if sites==users==4:
        for layout in ("uniform","central"):
            left=frontend.ray_scene(9022,layout,cfg)
            right=frozen_ray(9022,layout,cfg)
            for key in vars(left):
                np.testing.assert_array_equal(getattr(left,key),getattr(right,key))
    def random(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    h=random((users,sites,2,32))
    roles=np.zeros((users,sites),bool)
    for u in range(users):
        roles[u,[u%sites,(u+1)%sites]]=True
    w=random((sites,32,2*users))*roles.T.repeat(2,1)[:,None]/(2*np.sqrt(users*32))
    eps=random((users,2,2*users))/np.sqrt(2)
    actual,_=direct_receiver(h,w,eps)
    input_channel=bw.phy.flat_channel(h)
    phi=bw.phy.beam_fields(input_channel,w)
    own,inter=bw.phy.desired_and_interference(phi)
    noise=eps.reshape(users,2,users,2).swapaxes(-3,-2)
    fil=bw.phy.estimate_combiners(phi+noise,np.full(users,2),2)
    legacy=bw.phy.fixed_receiver_rate(own,inter,fil)
    np.testing.assert_allclose(actual,legacy,atol=1e-12,rtol=0)
    isolated=h.copy()
    isolated[~roles]=0
    isolated_rate,_=direct_receiver(isolated,w,eps)
    sensitivity=float(abs(isolated_rate-actual).max())
    assert sensitivity>1e-4
    # 32-dimensional orthonormal representation preserves the full port transmission.
    base=np.repeat(study.cb.build_dft_2d(4,8,1,1)[None],sites,axis=0)
    c=study.cb.project_wave_to_beamspace(w,base)
    recovered=study.cb.reconstruct_wave_from_beamspace(c,base)
    np.testing.assert_allclose(w,recovered,rtol=0,atol=1e-12)
    # Compare IA selected IDs with independent direct per-UE marginal log-dets.
    snap=random((1,1,2,users,sites,2,32))
    _,fast=study.ia_basis(snap,roles,np.ones(sites))
    rows=np.arange(2*users)
    for l in range(sites):
        field=snap[:,:,:,:,l].reshape(-1,2*users,32)/np.sqrt(12*2*users)
        served=np.flatnonzero(roles[:,l])
        energy=(abs(field@study.BOOK)**2).reshape(2,users,2,128).mean((0,2))
        top=energy[served].argmax(1)
        ids=[int(j) for j in top if (top==j).sum()==1][:8]
        while len(ids)<8:
            q=study.cb.orthogonalize_indices(study.BOOK,ids)
            pool=study.BOOK-q@(q.conj().T@study.BOOK)
            norm=np.linalg.norm(pool,axis=0)
            usable=norm>1e-5
            usable[ids]=False
            trial=field@(pool/np.maximum(norm,1e-12))
            past=field@q
            gram=np.eye(2*users)+past@past.conj().swapaxes(1,2)
            def increment(index):
                g=gram[:,index][:,:,index]
                t=trial[:,index]
                return np.log1p((t.conj()*np.linalg.solve(g,t)).sum(1).real)
            full=increment(rows)
            score=sum((full-increment(rows[rows//2!=u])).mean(0) for u in served)
            ids.append(int(np.argmax(np.where(usable,score,-np.inf))))
        assert ids==fast[l]
    return dict(scale=[sites,users],receiver_max_error=float(abs(actual-legacy).max()),
                nonserving_link_removal_max_rate_change=sensitivity,full_basis_wave_error=float(abs(w-recovered).max()),
                independent_ia_indices_match=True)


def main():
    result=dict(new_signature=study.signature(),
                scales=[check_scale(*sizes) for sizes in study.SCALES.values()])
    folder=HERE/"results"; folder.mkdir(exist_ok=True)
    (folder/"invariants.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


if __name__=="__main__":
    main()

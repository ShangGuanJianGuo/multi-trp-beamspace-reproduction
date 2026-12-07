"""Global beamspace scale study. All geometry, stream and byte checks are per window."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

from frontend import HERE, BANDS, initialize, setup, bw, cb, np
import learning_setup as learned

GROUPS = learned.CLIENTS
SCALES = {"4x4":(4,4),"8x8":(8,8),"8x12":(8,12)}
BOOK = cb.build_dft_2d(4,8,2,2)
EXTRA = (("B","weight",.55,.67,True),("C","prior",.55,.67,True),
         ("E","ia",.55,.67,True),("Efull","ia_full",.55,.67,True))
PHYS = {"A":"energy_strong","B":"B","C":"C","D":"role_strong","E":"E","Efull":"Efull"}
STATE = None


def ia_basis(snapshot,roles,cap):
    """All other users enter the virtual uplink Gram. Principal-submatrix removal
    via its 2-by-2 Schur complement avoids a separate large inverse for every UE."""
    users,sites=roles.shape
    streams=2*users
    bases=[]; ids=[]
    for l in range(sites):
        served=np.flatnonzero(roles[:,l])
        h=snapshot[:,:,:,:,l].reshape(-1,streams,32)*np.sqrt(cap[l]/(12*streams))
        strength=(abs(h@BOOK)**2).reshape(-1,users,2,128).mean(axis=(0,2))
        top=strength[served].argmax(1)
        chosen=[int(j) for j in top if (top==j).sum()==1][:8]
        basis=cb.orthogonalize_indices(BOOK,chosen)
        while len(chosen)<8:
            residual=BOOK-basis@(basis.conj().T@BOOK)
            norm=np.linalg.norm(residual,axis=0)
            valid=norm>1e-5
            valid[chosen]=False
            unit=residual/np.maximum(norm,1e-12)
            score=np.zeros(128)
            for i in range(0,len(h),48):
                batch=h[i:i+48]
                trials=batch@unit
                if not len(served):
                    score+=(abs(trials)**2).sum((0,1))
                    continue
                past=batch@basis
                inv=np.linalg.inv(np.eye(streams)+past@past.conj().swapaxes(-2,-1))
                z=inv@trials
                total=(trials.conj()*z).sum(1).real
                for u in served:
                    sl=slice(2*u,2*u+2)
                    part=z[:,sl]
                    diff=(part.conj()*(bw.phy.model.inverse2(inv[:,sl,sl])@part)).sum(1).real
                    other=np.maximum(0,total-diff)
                    score+=np.log1p(np.maximum(0,diff)/(1+other)).sum(0)
            chosen.append(int(np.argmax(np.where(valid,score,-np.inf))))
            basis=cb.orthogonalize_indices(BOOK,chosen)
        ids.append(chosen); bases.append(basis)
    return np.stack(bases),ids


def roster():
    return [(262401000+1000*i+j,g) for i,g in enumerate(GROUPS) for j in range(32)]


def signature():
    digest=hashlib.sha256()
    for name in ("frontend.py","scale_geometry.py","study.py","protocol.md"):
        digest.update((HERE/name).read_bytes())
    for module in (bw,cb,learned,learned.ctrl):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def init_worker(scale):
    global STATE
    STATE=initialize(*SCALES[scale])


def small_models(fields, basis, pilots):
    out=[]
    for t in (3,6):
        h=fields[:,t,2::4].transpose(0,1,2,4,3,5)
        h=np.einsum("hburld,ldk->hburlk",h,basis,optimize=True)
        h=h.reshape(*h.shape[:2],1,h.shape[2]*2,-1)
        noise=pilots[t,2::4]
        out.append((np.repeat(h,len(noise[0]),axis=2),noise))
    return out


def solve(view,models,prior,basis,rank,prefix,refs,guard,bank,budget):
    service=bw.freq.port.BASE.field.trajectory.parent.guarded_references(refs,view.ctx.weak,guard)
    target=bw.restore.floors(service,view.ctx.weak)
    base=bw._project_preserve_power(prior,basis,view.cap)
    base_scores=prefix+sum(3*view.post/8*bw.rx.per_band(m,c,r).mean(1) for m,c,r in zip(models,base,rank))
    choice,status=bw.beamspace_seed_choice(view,bank,prefix,service,8,7,budget)
    t,f=np.indices(choice.shape)
    tags=bank["ranks"][t,choice,f]
    assert np.array_equal(tags,rank)
    start=bw.fp16_beam_round(bank["coeffs"][t,choice,f],view.cap)
    coeff,scores,_=bw.beamspace_optimize(view,models,start,tags,prefix,service,learned.WMMSE_CFG)
    def priority(s):
        deficits=np.maximum(-bw.restore.margins(s,target),0)
        return -float(deficits.sum()+deficits[:,-1].sum()),float(s[:,view.ctx.weak].min())
    fallback=priority(scores)<priority(base_scores)
    return (base if fallback else coeff),(base_scores if fallback else scores),int(status),bool(fallback),target


def run(seed,group):
    begin=time.perf_counter()
    view,rx,channels,prefix,refs,ctrl,prior,risk,feedback,positions=setup(*STATE,seed,group)
    roles=view.ctx.online.roles; weak=view.ctx.weak
    users,sites=roles.shape
    rank=np.full((2,12,users),2,dtype=np.uint8)
    pilots=bw.rx.pilot_draws(seed,8,48,3,842189)
    budget=cb.beamspace_packet_bits(roles,rank,8,7)
    raw_target=bw.restore.floors(refs,weak)
    true_target=bw.restore.floors(ctrl[None],weak)
    fields=np.asarray(channels)
    guarded=bw.freq.port.BASE.field.trajectory.parent.guarded_references(refs,weak,(.55,.67))
    modes=list(learned.ACTION_MENU[:6])+list(EXTRA)
    result={}
    for mode in dict.fromkeys(a[1] for a in modes):
        if mode in ("ia","ia_full"):
            snapshot=fields[:,2:] if mode=="ia_full" else fields[:,[2,5]][:,:,2::4]
            basis,ids=ia_basis(snapshot,roles,view.cap)
            capture={}
        else:
            basis,ids,capture=cb.select_trp_bases(BOOK,fields,roles,weak,8,
                mode=mode if mode in ("energy","wide_null") else "role_aware",prior_wave=prior,
                weak_boost=1. if mode=="prior" else 1.6,prior_weight=0. if mode=="weight" else .45)
        assert cb.verify_unitary_bases(basis)<1e-10
        models=small_models(fields,basis,pilots)
        bank=bw.make_beamspace_bank(view,models,channels,basis,prior,rank,prefix,guarded,arm="locked")
        overlap,ratio=learned._beam_angular_overlap(channels,basis,roles,weak)
        for name,kind,rp,rm,_ in modes:
            if kind!=mode:
                continue
            coeff,estimate,status,fallback,target=solve(view,models,prior,basis,rank,prefix,refs,(rp,rm),bank,budget)
            rates,bits,sent=bw.send_beamspace_packet(rx,BOOK,ids,coeff,rank,budget)
            assert bits==budget
            actual=bw.restore.margins(rates[None],true_target)[0]
            m=bw.restore.margins(estimate,raw_target)
            wk=estimate[:,weak]-refs[:,2,weak]
            peers=m[:,:-1].min(1); net=m[:,-1]
            base=[float(wk.mean()),float(peers.min()),float(net.min())]
            action=dict(name=name,rate=rates.tolist(),bits=bits,indices=ids,protected=bool(actual.min()>=-4e-7),
                        actual=[float(rates[weak]-ctrl[2,weak]),float(actual[:-1].min()),float(actual[-1])],
                        base=base,status=status,fallback=fallback,capture=capture)
            if name in [a[0] for a in modes[:6]]:
                action["first22"]=[base[0],*peers,*net,*base[1:],float(np.maximum(-m,0).sum()),
                    float(bw.restore.feasible(estimate,target)),float(fallback),float(abs(np.diff(wk)[0])),
                    float(abs(np.diff(peers)[0])),float(abs(np.diff(net)[0])),capture["energy_capture_total"],
                    capture["energy_capture_weak"],capture["energy_capture_leak"],ratio,overlap,risk,2.,
                    float((abs(coeff)**2).sum()/(2*view.cap.sum())),rp+rm]
            result[name]=action
    actions=[result[a[0]] for a in modes[:6]]
    avg=np.mean([a["base"] for a in actions],axis=0)
    for i,(action,meta) in enumerate(zip(actions,modes)):
        action["x"]=[*action.pop("first22"),*(np.array(action["base"])-avg),*meta[2:4],*np.eye(6)[i]]
        assert len(action["x"])==33
    return dict(seed=seed,group=group,weak=weak,users=users,sites=sites,positions=positions.tolist(),
                roles=roles.astype(int).tolist(),controls=ctrl.tolist(),bits=budget,feedback_bits=feedback,
                dmrs_re_per_slot=4*users,sounding_re=[6*sites,12*sites],all_physical_links=users*sites,
                elapsed=time.perf_counter()-begin,methods=result,signature=signature())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("scale",choices=SCALES)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    folder=HERE/("pilots" if args.pilot else "windows")/args.scale
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[(262399999,"regular_uniform")] if args.pilot else roster()
    pending=[]
    for seed,group in jobs:
        path=folder/f"{seed}.json"
        if path.exists():
            record=json.loads(path.read_text())
            assert (record["seed"],record["group"],record["signature"])==(seed,group,signature())
        else:
            pending.append((seed,group))
    with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(args.scale,)) as pool:
        tasks=[pool.submit(run,*job) for job in pending]
        for i,future in enumerate(as_completed(tasks)):
            row=future.result()
            path=folder/f"{row['seed']}.json"
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,allow_nan=False),encoding="utf8")
            tmp.replace(path)
            print(args.scale,i+1,len(pending),row["seed"],round(row["elapsed"],1),flush=True)


if __name__=="__main__":
    main()

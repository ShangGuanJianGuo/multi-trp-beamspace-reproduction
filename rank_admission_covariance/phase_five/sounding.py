"""Physically timed, finite-bit probing of DFT modes at four calibrated TRPs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse

import numpy as np

import experiment as base
from coordination import (ALL_TWO, NUM_STREAMS, availability, design_samples, fit_beams, fixed_reference,
                          gradient_and_rates, merit, phy, predicted_ranking, role_mask)
from study import decode_forecast, file_hash, read_json, realized, write_json
from evaluate import compare, summarize, tail

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "sounding_protocol.json"
LOCK = ROOT / "sounding_lock.json"
DFT = phy.model.DFT


def identity():
    return {"prior":base.identity(),"code":file_hash(Path(__file__)), "protocol":file_hash(PROTOCOL)}


def select_modes(channel, context, ref, n, rating):
    """Both selectors see identical inputs and use the same configured DFT codebook."""
    others, damage, _, _ = predicted_ranking(channel, ref, context)
    x = (abs(DFT.conj().T @ ref[..., others])**2)
    if rating == "damage":
        x = x * (damage[:, None, None] + .005)
    strength = (abs(channel[context.blocks, context.weak] @ DFT)**2).mean(axis=(1, 3))
    importance = x.sum(axis=-1) * (strength + .05)
    return np.argsort(-importance.reshape(len(context.blocks), -1), axis=-1, kind="stable")[:, :n]


def encode_complex(z):
    """Six-bit signed-offset I/Q and one little-endian float16 step for a packet."""
    i_q = np.stack([z.real,z.imag], axis=-1)
    step = np.float16(max(float(abs(i_q).max())/31, 2**-20))
    q = np.clip(np.rint(i_q / float(step)), -31, 31).astype(np.int16) + 31
    bits = ((q.reshape(-1,1) >> np.arange(5,-1,-1)) & 1).astype(np.uint8)
    return np.asarray(step,dtype="<f2").tobytes() + np.packbits(bits).tobytes()


def decode_complex(packet, shape):
    count = 2 * int(np.prod(shape))
    assert len(packet)*8 == 16 + 6*count
    scale = float(np.frombuffer(packet[:2],dtype="<f2")[0])
    bits = np.unpackbits(np.frombuffer(packet[2:],dtype=np.uint8)).reshape(-1,6).astype(int)
    q = (bits @ (2**np.arange(5,-1,-1))).reshape(*shape,2) - 31
    return scale*(q[...,0]+1j*q[...,1])


def pilots(acquisition, scaled_history, context, notes, seed):
    """Simulate t=0 downlink pilots, then expose only selected decoded reports."""
    cfg=read_json(PROTOCOL)["resources"]
    offsets=np.asarray(cfg["rb_offsets"])
    acquisition=acquisition.transpose(4,0,1,2,3)
    samples=acquisition[context.blocks[:,offsets]] @ DFT
    previous=np.moveaxis(scaled_history,-1,1)[-2:,:] @ DFT
    source=previous[:,context.blocks]
    # [two times, six bands, eight RBs, UE, TRP, RX, mode]
    motion=np.angle((source[1]*source[0].conj()).sum(axis=(1,4)))
    rng=np.random.default_rng(np.random.SeedSequence([seed,89766]))
    noise=phy.circular_noise(rng,samples.shape,1/cfg["pilot_repetitions"])
    by_user=(samples+noise).transpose(0,1,2,4,3,5).reshape(*samples.shape[:3],2,128)
    rot=np.exp(.5625j*motion.reshape(6,4,128))
    out=[];bits=[]
    for modes in notes:
        zz=[];nbytes=0
        for k,mode in enumerate(modes):
            raw=by_user[k][..., mode]
            packets=[encode_complex(raw[:,u]) for u in range(4)]
            zz.append(np.stack([decode_complex(p,raw[:,u].shape) for u,p in enumerate(packets)],axis=1))
            nbytes+=sum(len(p) for p in packets)
        out.append(np.stack(zz))
        bits.append(nbytes*8)
    return out, rot, bits


def update(channel, context, mode, observations, rot, mobility):
    updated=(channel[context.blocks] @ DFT).transpose(0,1,2,4,3,5).reshape(6,8,4,2,128)
    for band, m in enumerate(mode):
        y=observations[band]
        if mobility:
            y=y*rot[band][:,m][None,:,None]
        old=updated[band][[0,7]][...,m]
        delta=y-old
        alpha=np.linspace(0,1,8)[:,None,None,None]
        updated[band][...,m]+=.8*((1-alpha)*delta[:1]+alpha*delta[1:])
    return (updated.reshape(48,4,2,4,32).transpose(0,1,3,2,4) @ DFT.conj().T)


def operate(channel, context, ref, samples, mode, alternative=None):
    h, prelog=design_samples(channel,context,alternative)
    mask=role_mask(context)
    external=mask & (np.arange(NUM_STREAMS)//2!=context.weak)
    allowed=external if mode in ("cross","extern_fast") else mask
    weight=0. if mode=="unweighted" else 4.
    trust=.88 if mode=="full_fresh" else .78
    if mode=="extern_fast":
        weight=3.
        trust=.64
    return fit_beams(h,prelog,ref,context,allowed,weight,14,trust,noise=2.)


def delayed(real, untouched, n, cfg, context):
    """Use the old data action during feedback, and charge only occupied REs."""
    out=real[0].copy()
    out[:cfg["feedback_wait_slots"]]=untouched[0,:cfg["feedback_wait_slots"]]
    per_rb=np.zeros(48)
    anchors=context.blocks[:,cfg["rb_offsets"]].ravel()
    per_rb[anchors]=n*cfg["pilot_repetitions"]
    assert np.all(per_rb/168 <= context.availability[:,-1])
    out[0]-=untouched[2,0] * (per_rb[:,None]/168)
    assert out.min()>-1e-10
    return out.mean(axis=(0,1))


def job(spec):
    seed, group, path, development=spec
    cfg=read_json(PROTOCOL)["resources"]
    frame,(ctx,inputs)=base.eval_context(seed,group)
    forecasts=decode_forecast(ctx,inputs.history,frame["observations"]["csi_scale"])[0]
    channel=forecasts["selective"]; prior=forecasts["rotate"]
    ref=fixed_reference(channel,ctx)
    data=np.moveaxis(inputs.rays.data,-1,1)
    noise=phy.receiver_noise(seed,frame)
    ranks=np.full(len(ref),ALL_TWO)
    original=realized(data,noise,ctx,ref,ranks)
    s={}
    meta={}
    s["baseline"]=original[0].mean(axis=(0,1)).tolist()
    def record(name, beam, count):
        assert (abs(beam)**2).sum(axis=(-1,-2)).max()<=1+2e-8
        np.testing.assert_allclose(beam,np.where(role_mask(ctx),beam,0),atol=1e-13,rtol=0)
        assert np.all((abs(beam)**2).sum(axis=(1,2))>0)
        if name.split("_")[-1] in ("cross","fast"):
            sl=slice(ctx.weak*2,ctx.weak*2+2)
            np.testing.assert_allclose(beam[...,sl],ref[...,sl],rtol=0,atol=1e-12)
        r=realized(data,noise,ctx,beam,ranks)
        s[name]=(delayed(r,original,count,cfg,ctx) if count else r[0].mean(axis=(0,1))).tolist()
    record("prior_cross",operate(channel,ctx,ref,cfg,"cross",prior),0)
    record("prior_joint",operate(channel,ctx,ref,cfg,"joint",prior),0)
    specs=[(str(n),k) for n in cfg["mode_counts"] for k in ("power","damage")]
    notes=[select_modes(channel,ctx,ref,int(n),k) for n,k in specs]
    reports,rot,cost=pilots(inputs.rays.acquisition,inputs.history/frame["observations"]["csi_scale"],ctx,notes,seed)
    for i,(n,k) in enumerate(specs):
        n=int(n)
        prefix=f"{k}_{n}"
        h=update(channel,ctx,notes[i],reports[i],rot,True)
        alt=update(channel,ctx,notes[i],reports[i],rot,False)
        record(prefix+"_cross",operate(h,ctx,ref,cfg,"cross",alt),n)
        record(prefix+"_joint",operate(h,ctx,ref,cfg,"joint",alt),n)
        record(prefix+"_fresh",operate(h,ctx,ref,cfg,"full_fresh"),n)
        meta[prefix]=dict(pilot_re=2*n*6*cfg["pilot_repetitions"],report_bits=cost[i],
                          index_bits=6*n*cfg["mode_index_bits"],modes=notes[i].tolist())
    if development:
        truth=inputs.rays.acquisition.transpose(4,0,1,2,3)
        cw=channel.copy()
        cw[:,ctx.weak]=truth[:,ctx.weak]
        record("ideal_current_weak_cross",operate(cw,ctx,ref,cfg,"cross",None),0)
        record("ideal_current_all_cross",operate(truth,ctx,ref,cfg,"cross",None),0)
        record("ideal_current_all_joint",operate(truth,ctx,ref,cfg,"full_fresh",None),0)
        record("data_truth_cross",base.truth_candidate(data,ref,ctx),0)
    _,_,_,risk=predicted_ranking(channel,ref,ctx)
    row=dict(seed=seed,group=group,weak=ctx.weak,risk=risk,ledger=ctx.resource_ledger,score=s,resource=meta)
    if path is not None:
        write_json(path,row)
    return row


def roster(part):
    return [(seed,g,ROOT/f"probe_{part}"/f"{seed}.json")
            for g,(start,end) in read_json(PROTOCOL)["splits"][part].items() for seed in range(start,end)]


def bank(part):
    files=roster(part)
    folder=files[0][2].parent
    receipt=read_json(folder/"receipt.json")
    assert receipt["identity"]==identity()
    if part!="development":
        assert receipt["policy_sha256"]==file_hash(LOCK)
    manifest=read_json(folder/"manifest.json")
    assert set(manifest)=={path.name for _,_,path in files}
    rows=[]
    for seed,g,p in files:
        assert file_hash(p)==manifest[p.name]
        v=read_json(p)
        assert (v["seed"],v["group"])==(seed,g)
        rows.append(v)
    return rows


def collect(part,reference,workers):
    files=roster(part)
    folder=files[0][2].parent
    folder.mkdir(exist_ok=True)
    receipt=folder/"receipt.json"
    b=dict(identity=identity())
    if part!="development":
        lock=read_json(LOCK)
        assert lock["identity"]==identity()
        b["policy_sha256"]=file_hash(LOCK)
    if receipt.exists() and read_json(receipt)!=b:
        raise ValueError("The probe bank corresponds to a different method.")
    write_json(receipt,b)
    pending=[(*r,part=="development") for r in files if not r[-1].exists()]
    start=perf_counter()
    if pending:
        with ProcessPoolExecutor(workers,initializer=base.init,initargs=(reference,)) as pool:
            for i,r in enumerate(pool.map(job,pending),1):
                if i==1 or i%32==0 or i==len(pending):
                    print(part,i,len(pending),r["seed"],round(perf_counter()-start,1),flush=True)
    write_json(folder/"manifest.json",{p.name:file_hash(p) for _,_,p in files})


def panel(rows,g,cut=None):
    subset=[v for v in rows if v["group"].startswith(g) and (cut is None or v["risk"]>=cut)]
    rates={k:np.array([r["score"][k] for r in subset]) for k in subset[0]["score"]}
    weak=np.array([r["weak"] for r in subset])
    return subset,rates,weak


def fit():
    rows=bank("development")
    geos=("regular","shift")
    cuts={g:float(np.median([r["risk"] for r in rows if r["group"].startswith(g)])) for g in geos}
    stats={}
    for g in geos:
        stats[g]={}
        for sl,cut in (("all",None),("high",cuts[g])):
            _,rates,weak=panel(rows,g,cut)
            stats[g][sl]={k:summarize(v,weak) for k,v in rates.items()}
    opts=[k for k in rows[0]["score"] if k.startswith(("power_","damage_"))]
    def quality(key,refs):
        net=min(stats[g][scope][key]["mean"]-stats[g][scope][ref]["mean"]
                for scope in ("all","high") for ref in refs for g in geos)
        tailgain=min(stats[g]["high"][key]["weak_tail"]/stats[g]["high"][ref]["weak_tail"]-1
                     for ref in refs for g in geos)
        return net>=-.02,tailgain if net>=-.02 else net,net,tailgain
    bestcontrols={str(n):max([k for k in opts if k.startswith(f"power_{n}_")],
                             key=lambda k:quality(k,["baseline"]))
                  for n in read_json(PROTOCOL)["resources"]["mode_counts"]}
    winner=max([k for k in opts if k.startswith("damage_")],
               key=lambda k:quality(k,["baseline","prior_joint",bestcontrols[k.split("_")[1]]]))
    frozen=dict(primary=winner,control=bestcontrols[winner.split("_")[1]],threshold=cuts,
                all_choices=opts,baseline_controls=bestcontrols,development=stats,
                identity=identity(),dev_sha256=file_hash(ROOT/"probe_development"/"manifest.json"))
    if LOCK.exists() and read_json(LOCK)!=frozen:
        raise ValueError("Cannot replace the frozen probe policy.")
    write_json(LOCK,frozen)
    print(winner,frozen["control"],flush=True)
    for g in geos:
        print(g,[(m,round(v["mean"],4),round(v["weak_tail"],4)) for m,v in stats[g]["high"].items()],flush=True)


def evaluate(part):
    frozen=read_json(LOCK)
    assert frozen["identity"]==identity()
    assert frozen["dev_sha256"]==file_hash(ROOT/"probe_development"/"manifest.json")
    rows=bank(part)
    main=frozen["primary"]
    prefix=main.rsplit("_",1)[0]
    control=frozen["control"]
    cut=frozen["threshold"]
    req=read_json(PROTOCOL)["gates"]
    info=dict(rows=len(rows),tested_policy=main,control=control,lock_sha256=file_hash(LOCK),
              resource=rows[0]["resource"][prefix].copy(),outcomes={})
    info["resource"].pop("modes")
    for g in ("regular","shift"):
        info["outcomes"][g]={}
        for name,threshold in (("all",None),("high",cut[g])):
            grp,rate,weak=panel(rows,g,threshold)
            d=base.old.bootstrap_indices(np.array([r["group"] for r in grp]),8000,111301)
            diffs={k:compare(rate[main],v,weak,d) for k,v in rate.items() if k!=main}
            def highgain(v):
                return bool(v["relative"]["value"]>=req["relative_tail"] and v["tail"]["value"]>=req["absolute_tail"]
                            and v["tail"]["ci95"][0]>0 and v["mean"]["ci95"][0]>=req["mean_ci_lower"])
            stats={k:{**summarize(v,weak),"actual_worst_tail":float(tail(v.min(1)))} for k,v in rate.items()}
            info["outcomes"][g][name]=dict(n=len(grp),metrics=stats,differences=diffs,
                                           passes={k:highgain(diffs[k]) for k in ("baseline",control,"prior_joint")})
            print(g,name,len(grp),[(k,round(diffs[k]["mean"]["value"],4),round(diffs[k]["relative"]["value"],4))
                                   for k in ("baseline",control,"prior_joint")],flush=True)
    write_json(ROOT/f"probe_{part}_results.json",info)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("step",choices=("smoke","development","confirmation","replication","fit","evaluate"))
    cli.add_argument("--upstream",type=Path)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--part",default="confirmation")
    a=cli.parse_args()
    if a.step=="smoke":
        base.init(a.upstream)
        row=job((1140000,"regular_uniform",None,True))
        print([(k,round(np.mean(v),4),round(v[row["weak"]],4)) for k,v in row["score"].items()])
    elif a.step=="fit":
        fit()
    elif a.step=="evaluate":
        evaluate(a.part)
    else:
        collect(a.step,a.upstream,a.workers)

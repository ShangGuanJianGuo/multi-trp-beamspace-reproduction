"""Continuous multi-TRP evaluation with actual projected-state feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_twelve"))
import physical_study as parent
from basis_codec import decode_basis
from beamspace_probe import observe,serialize,unpack
from coordination import design_samples,phy
from hybrid_precoding import alternatives,energy
from projected_csi import coordinates,forecast_response,outbound,permitted,transmit
from rate_constrained import constrained_start
from refresh_packet import (average_repetitions,current_to_archive,dense_snapshot,observed_correction,
                            past_phase,phase_encoding,phase_forecast)
from sounding import decode_complex,encode_complex
from study import file_hash,read_json,write_json

PROTO=ROOT/"protocol.json"
DATA=ROOT/"development"
MODES=("dense_full","sparse_once","sparse_checkpoint","sparse_repeat","sparse_phase")
prior=parent.design
exp=parent.exp
previous=parent.previous


def identity():
    return dict(parent=parent.identity(),components={p.name:file_hash(p) for p in (
        Path(__file__),PROTO,ROOT/"refresh_packet.py")})


def roster():
    return [(seed,g,DATA/f"{seed}.json")
            for g,span in read_json(PROTO)["development"].items() for seed in range(*span)]


def timeline(seed,layout,frame,epochs):
    """Use an existing constant-rate ray trajectory on a continuous 0.5 ms grid."""
    grid=frame["grid"]
    slots=grid["slots_per_csi_interval"]
    staged={**frame,"grid":{**grid,"history_snapshots":(epochs+4)*slots,"slots_per_csi_interval":1}}
    ray=parent.ray_scene(seed,layout,staged,include_data=False)
    frames=np.concatenate((ray.archive,ray.acquisition[None]),axis=0)
    warm=frames[np.arange(4)*slots]
    return warm, np.moveaxis(frames,-1,1)


def bound_reference(w,cap):
    magnitude=energy(w)
    limit=np.minimum(np.sqrt(cap/np.maximum(magnitude.sum(axis=0),1e-30)),
                     1/np.sqrt(np.maximum(magnitude.max(axis=0),1e-30)))
    return w*limit[None,:,None,None]


def null_noise(view,basis):
    return [np.zeros((q.shape[0],view,phy.USERS,phy.RX,q.shape[-1])) for q in basis]


def full_bases(number):
    return [np.broadcast_to(np.eye(phy.TX,dtype=complex),(number,phy.TX,phy.TX))
            for _ in range(phy.TRPS)]


def sparse_qos(ctx,span,head,alt,avail,ref):
    z=coordinates(ref,span)
    allowed=permitted(ctx,span)
    seeds=alternatives(head,head,avail,z,ctx.online.roles,allowed,ctx.weak)
    v,n=constrained_start([head,alt],avail,z,seeds,allowed,ctx.weak)
    rank=np.full((len(ctx.blocks),phy.USERS),2,dtype=np.uint8)
    return dict(qos=(transmit(v,span),rank)),n


def capture(seed,epoch,delta,source):
    rng=np.random.default_rng(np.random.SeedSequence([seed,1+epoch,delta,142907]))
    return source.astype(complex)+parent.circular_noise(rng,source.shape,1.)


def update(mode,ctx,frame,history,latest,earlier,epoch,common,setting):
    """Use two already measured snapshots at most, never the outbound data channel."""
    scale=frame["observations"]["csi_scale"]
    n=frame["grid"]["slots_per_csi_interval"]
    wait=setting["wait_slots"]
    times=np.asarray(((wait+1)/n,1.))
    ref,predicted,_,index,_=parent.planned_wave(history,ctx,frame,np.r_[0.,times])
    ref=bound_reference(ref,common)
    roles=ctx.online.roles
    bands=ctx.blocks
    # The indexing packet is transmitted with the actual (rescaled) reference.
    span=decode_basis(ref,roles,parent.BOOK,index["sensitivity"])
    width=bands.shape[1]
    pilot_count=sum(x.shape[-1] for x in span)
    repeat=mode in ("sparse_repeat","sparse_phase")
    checkpoint=mode=="sparse_checkpoint" and (epoch+1)%setting["periodic_dense_every"]==0
    dense=mode=="dense_full" or checkpoint
    overhead=0
    if dense:
        arch_state,packet=dense_snapshot(latest)
        assert len(packet)*8==setting["reports"]["dense_snapshot"]
        # The current estimator also reuses this one fully decoded snapshot.
        span=full_bases(len(bands))
        y=observe(arch_state,bands,span,null_noise(width,span))
        decoded=[m.mean(axis=1) for m in y]
        pilot_count=phy.TRPS*phy.TX
        bits=len(packet)*8
        slope=None
    else:
        known=past_phase(history,span,bands,scale)
        y=observe(latest,bands,span,null_noise(width,span))
        if repeat:
            step=setting["two_probe_separation_slots"]/n
            older=observe(earlier,bands,span,null_noise(width,span))
            proposed=observed_correction(y,older,known,step) if mode=="sparse_phase" else known
            field,slope=phase_encoding(proposed)
            y=average_repetitions(y,older,slope,step)
            pilot_count*=2
        else:
            field,slope=phase_encoding(known)
        short,used=serialize(y,encode_complex,setting["reports"]["single_or_double_projection"]//8)
        assert used<=setting["reports"]["single_or_double_projection"]
        assert len(field)*8==setting["reports"]["band_phase_field"]
        bits=(len(field)+len(short))*8
        decoded=unpack(short,span,phy.USERS,phy.RX,decode_complex)
        arch_state=current_to_archive(predicted["pencil"][0],bands,span,decoded)
        overhead=len(index["sensitivity"])*8

    pencil,rotate=forecast_response(history,predicted["pencil"][1:],span,decoded,bands,scale,times)
    if repeat:
        adjusted=phase_forecast(rotate,decoded,slope,times,bands,span)
        pencil=.62*pencil+.38*adjusted
        rotate=adjusted
    h,avail=design_samples(pencil[0],ctx,pencil[1])
    alt,_=design_samples(rotate[0],ctx,rotate[1])
    if mode=="dense_full":
        choices,_=outbound(previous,ctx,span,h,alt,avail,ref,pencil,.9,.02)
    else:
        choices,_=sparse_qos(ctx,span,h,alt,avail,ref)
    budget=dict(pilot_re=int(pilot_count),response_bits=int(bits),basis_bits=overhead,reload=dense)
    return ref, choices, arch_state, budget


def interval_rate(early,late,pilot,model):
    # Charge both pilot occasions to the same traffic window. The extra
    # pre-boundary probe is not assigned to a post-boundary slot.
    total=model["slots_per_interval"]
    re=model["symbols_per_slot"]*model["re_per_symbol"]
    raw=(early.sum(axis=0)+(total-len(early))*late)/total
    fraction=1-(model["dmrs_per_rb_per_slot"]+pilot/total)/re
    return dict(raw=raw.tolist(),uniform=(fraction*raw).tolist())


def run_trajectory(seed,group,mode,warm,series,base,setting,common,roles,weak):
    frame,up=parent.frame_for(group)
    ns=frame["grid"]["slots_per_csi_interval"]
    scale=frame["observations"]["csi_scale"]
    wait=setting["wait_slots"]
    separation=setting["two_probe_separation_slots"]
    history=warm.copy()
    entries=[]
    for t in range(setting["epochs"]):
        point=(4+t)*ns
        layout=parent.reserve_context(frame,up,history,base,fixed_roles=roles)
        layout.weak=weak
        last=capture(seed,t,0,series[point])
        first=capture(seed,t,1,series[point-separation]) if mode in ("sparse_repeat","sparse_phase") else None
        ref,choices,arch,budget=update(mode,layout,frame,history,last,first,t,common,setting)
        history=np.concatenate((history[1:],np.moveaxis(arch,0,-1)[None]*scale),axis=0)
        data=series[point+1:point+1+ns]
        noise=phy.receiver_noise(seed+1000003*t,frame)
        frozen=np.full((len(layout.blocks),phy.USERS),2,dtype=np.uint8)
        rx=parent.receiver_context(layout)
        early=np.stack([previous.realized_library(data[s:s+1],noise[s:s+1],rx,ref[None],frozen[None])[0].mean(0)
                        for s in range(wait)])
        result={}
        for name,(wave,ranks) in choices.items():
            previous.check_waves(wave[None],ranks[None],layout)
            assert (energy(wave).sum(axis=0)<=common+8e-7).all()
            late=previous.realized_library(data[wait:],noise[wait:],rx,wave[None],ranks[None])[0].mean(0)
            result[name]=interval_rate(early,late,budget["pilot_re"],base["physical_scope"])
            if mode=="sparse_once":
                result["dense_same_information"]=interval_rate(early,late,128,base["physical_scope"])
        shadow=series[point]
        error=float(np.sum(abs(shadow-arch)**2) / np.sum(abs(shadow)**2))
        entries.append(dict(clock=t,arms=result,resource=budget,archive_nmse=error))
    return entries


def job(task):
    seed,g,path=task
    frame,up=parent.frame_for(g)
    setting=read_json(PROTO)
    baseline=read_json(parent.PROTO)
    warm,frames=timeline(seed,g.split("_")[1],frame,setting["epochs"])
    archive=parent.closed_archive(SimpleNamespace(archive=warm),seed,frame,up)
    ctx=parent.reserve_context(frame,up,archive,baseline)
    ref,_,_,_,risk=parent.planned_wave(archive,ctx,frame,(0.,.375,1.))
    common=energy(ref).sum(axis=0)
    temporal={name:run_trajectory(seed,g,name,archive,frames,baseline,setting,common,
                                   ctx.online.roles,ctx.weak) for name in MODES}
    row=dict(seed=seed,group=g,weak=ctx.weak,risk=risk,cap=common.tolist(),run=temporal)
    if path is not None:
        write_json(path,row)
    return row


def collect(upstream,workers):
    exp.check_lock()
    DATA.mkdir(exist_ok=True)
    exact=identity()
    audit=DATA/"receipt.json"
    if audit.exists() and read_json(audit)!=exact:
        raise ValueError("The trajectory setup changed.")
    write_json(audit,exact)
    cases=roster()
    todo=[r for r in cases if not r[-1].exists()]
    delta=perf_counter()
    if todo:
        with ProcessPoolExecutor(workers,initializer=exp.init,initargs=(upstream,)) as pool:
            for i,row in enumerate(pool.map(job,todo),1):
                if i==1 or i%8==0 or i==len(todo):
                    print(i,len(todo),row["seed"],round(perf_counter()-delta,1),flush=True)
    write_json(DATA/"manifest.json",{p.name:file_hash(p) for _,_,p in cases})


def read_rows():
    assert read_json(DATA/"receipt.json")==identity()
    index=read_json(DATA/"manifest.json")
    assert set(index)=={p.name for _,_,p in roster()}
    rows=[]
    for seed,group,p in roster():
        assert file_hash(p)==index[p.name]
        row=read_json(p)
        assert (row["seed"],row["group"])==(seed,group)
        rows.append(row)
    return rows


def rates_of(row):
    table={}
    for mode,entries in row["run"].items():
        for name in entries[0]["arms"]:
            key=name if name=="dense_same_information" else f"{mode}_{name}"
            values=np.asarray([r["arms"][name]["uniform"] for r in entries])
            table[key]=values
    return table


def measure(rows):
    labels=np.array([r["weak"] for r in rows])
    boot=exp.old.bootstrap_indices(np.array([r["group"] for r in rows]),8000,1429901)
    cov=[rates_of(r) for r in rows]
    t={k:np.array([row[k] for row in cov]) for k in cov[0]}
    score={k:v.mean(axis=1) for k,v in t.items()}
    compare=("dense_full_qos","dense_full_rank12","dense_same_information",
             "sparse_repeat_qos","sparse_once_qos")
    check={k:{mode:prior.compare(v,score[k],labels,boot) for mode,v in score.items() if mode!=k}
           for k in compare}
    tail={k:prior.summarize(v,labels) for k,v in score.items()}
    by_epoch={k:[prior.summarize(v[:,i],labels) for i in range(v.shape[1])] for k,v in t.items()}
    mask=labels[:,None,None]!=np.arange(phy.USERS)[None,None,:]
    violations={k:int((((v<.9*t["dense_full_qos"]-1e-8)&mask).any(axis=-1)).sum()) for k,v in t.items()}
    budgets={}
    fields=("pilot_re","response_bits","basis_bits")
    for mode in rows[0]["run"]:
        entries=np.asarray([[tuple(w["resource"][key] for key in fields)
                             for w in r["run"][mode]] for r in rows])
        means=entries.mean(axis=(0,1))
        budgets[mode]=dict(zip(("pilot_re_per_rb","response_bits","basis_bits"),means.tolist()))
    history={m:np.mean([[item["archive_nmse"] for item in row["run"][m]] for row in rows],axis=0).tolist()
             for m in rows[0]["run"]}
    return dict(n=len(rows),metrics=tail,comparisons=check,per_interval=by_epoch,declines=violations,
                budget=budgets,archive_nmse_by_interval=history)


def evaluate():
    panel=read_rows()
    risk=exp.check_lock()["threshold"]
    result={}
    for g in ("regular","shift"):
        inside=[r for r in panel if r["group"].startswith(g)]
        result[g]={}
        for label,rows in (("all",inside),("high",[r for r in inside if r["risk"]>=risk[g]])):
            if not rows:
                result[g][label]=dict(n=0)
                continue
            d=measure(rows)
            result[g][label]=d
            print(g,label,len(rows),{k:round(100*v["relative"]["value"],2)
                  for k,v in d["comparisons"]["dense_full_qos"].items()},flush=True)
    write_json(ROOT/"development_results.json",dict(identity=identity(),results=result,
                                                     manifest=file_hash(DATA/"manifest.json")))


def smoke(upstream):
    exp.init(upstream)
    seed=1419941
    frame,up=parent.frame_for("shift_uniform")
    settings={**read_json(PROTO),"epochs":2}
    baseline=read_json(parent.PROTO)
    warm,series=timeline(seed,"uniform",frame,2)
    archive=parent.closed_archive(SimpleNamespace(archive=warm),seed,frame,up)
    ctx=parent.reserve_context(frame,up,archive,baseline)
    ref,_,_,_,_=parent.planned_wave(archive,ctx,frame,(0.,.375,1.))
    paths={name:run_trajectory(seed,"shift_uniform",name,archive,series,baseline,settings,
                              energy(ref).sum(axis=0),ctx.online.roles,ctx.weak)
           for name in ("dense_full","sparse_once","sparse_phase")}
    for entry in paths["sparse_once"]:
        np.testing.assert_array_equal(entry["arms"]["qos"]["raw"],entry["arms"]["dense_same_information"]["raw"])
    for main in paths.values():
        assert len(main)==2 and np.isfinite(main[-1]["archive_nmse"])
    print("Continuous causal archive, actual emitted packets, and the exact dense emulation verified.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("smoke","collect","evaluate"))
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if args.action=="smoke":
        smoke(args.upstream)
    elif args.action=="collect":
        collect(args.upstream,args.workers)
    else:
        evaluate()

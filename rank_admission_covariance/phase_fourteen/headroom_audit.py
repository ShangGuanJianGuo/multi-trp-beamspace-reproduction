"""Energy-matched true-channel and receiver diagnostics for the Phase 12 study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_twelve"))
import physical_study as parent
from beamspace_probe import observe, pilot_bases
from coordination import design_samples, phy, RB_SAMPLES
from hybrid_precoding import alternatives, energy
from projected_csi import coordinates, permitted, projected_truth, transmit
from rate_constrained import constrained_start
from study import file_hash,read_json,write_json

DATA=ROOT/"development"
PROTO=ROOT/"protocol.json"
exp=parent.exp
previous=parent.previous
design=parent.design


def identity():
    return dict(parent=parent.identity(),manifest=file_hash(parent.DATA/"manifest.json"),
                source=file_hash(Path(__file__)),protocol=file_hash(PROTO))


def roster():
    return [(seed,group,old,DATA/f"{seed}.json") for seed,group,old in parent.roster()]


def ideal_rate(data,ctx,wave):
    quota=(abs(wave)**2).sum(axis=-2)
    sent=phy.model.power_project(wave.astype(np.complex64).astype(complex),quota)
    ids=np.repeat(np.arange(len(ctx.blocks)),ctx.blocks.shape[1])
    fields=phy.beam_fields(phy.flat_channel(data),sent[ids])
    own,cross=phy.desired_and_interference(fields)
    filter=phy.model.inverse2(phy.model.IDENTITY+cross+phy.model.gram(own))@own
    return phy.fixed_receiver_rate(own,cross,filter).mean(axis=(0,1))


def true_samples(data,ctx):
    view=data[:,ctx.blocks[:,RB_SAMPLES]].swapaxes(0,1)
    compact=phy.flat_channel(view.reshape(len(ctx.blocks),-1,*data.shape[-4:]))
    prelog=np.tile(ctx.availability[:, -1].reshape(len(ctx.blocks),-1)[:,RB_SAMPLES],(1,len(data)))
    return compact,prelog


def emitted_candidates(data,ctx,basis,ref):
    known=projected_truth(data,ctx.blocks,basis)
    field,pre=true_samples(known,ctx)
    anchor=coordinates(ref,basis)
    support=permitted(ctx,basis)
    seeds=alternatives(field,field,pre,anchor,ctx.online.roles,support,ctx.weak)
    main,count=constrained_start([field],pre,anchor,seeds,support,ctx.weak,iterations=30)
    return [transmit(x,basis) for x in [*seeds,main]],count


def actual_pick(data,noise,ctx,valid,ref,rank):
    emitted=np.stack([ref,*valid])
    ranks=np.broadcast_to(rank,(len(emitted),*rank.shape))
    previous.check_waves(emitted,ranks,ctx)
    power=energy(emitted)
    assert (power.sum(axis=1)<=power[0].sum(axis=0)+8e-7).all()
    matrix=previous.realized_library(data,noise,parent.receiver_context(ctx),emitted,ranks)
    k,_=previous.select(matrix,ctx.weak,np.arange(len(matrix)),.90,.02,power)
    available=matrix[k,np.arange(len(ctx.blocks))].mean(axis=0)
    return available,k.tolist()


def trial(item):
    seed,group,prior_file,dst=item
    configuration=read_json(parent.PROTO)
    scope=configuration["physical_scope"]
    frame,up=parent.frame_for(group)
    rays=parent.ray_scene(seed,group.split("_")[1],frame,include_data=True)
    history=parent.closed_archive(rays,seed,frame,up)
    ctx=parent.reserve_context(frame,up,history,configuration)
    wait=scope["wait_slots"]
    n=scope["slots_per_interval"]
    periods=np.asarray(((wait+1)/n,1.))
    start,archive,bases,_,risk=parent.planned_wave(history,ctx,frame,np.r_[0.,periods])
    span=bases["sensitivity"]
    snapshot=np.moveaxis(rays.acquisition,-1,0)
    rng=np.random.default_rng(np.random.SeedSequence([seed,141951]))
    on_wire=snapshot.astype(complex)+parent.circular_noise(rng,snapshot.shape,1.)
    stages=[np.zeros((len(q),ctx.blocks.shape[1],phy.USERS,phy.RX,q.shape[-1])) for q in span]
    measurement=observe(on_wire,ctx.blocks,span,stages)
    h,alt,pre,_,_,_=parent.late_models(history,archive["pencil"][1:],ctx,span,measurement,frame,periods,1760)
    ref=coordinates(start,span)
    allowed=permitted(ctx,span)
    proposals=alternatives(h,h,pre,ref,ctx.online.roles,allowed,ctx.weak)
    v,_=constrained_start([h,alt],pre,ref,proposals,allowed,ctx.weak)
    locked=transmit(v,span)

    data=np.moveaxis(rays.data,-1,1)
    shape=np.full((len(ctx.blocks),phy.USERS),2,dtype=np.uint8)
    noise=phy.receiver_noise(seed,frame)
    raw=parent.receiver_context(ctx)
    early=np.stack([previous.realized_library(data[s:s+1],noise[s:s+1],raw,start[None],shape[None])[0].mean(0)
                    for s in range(wait)])
    late=previous.realized_library(data[wait:],noise[wait:],raw,locked[None],shape[None])[0].mean(0)
    baseline=parent.combine(early,late,128,0,scope)
    observed=read_json(prior_file)
    for label in ("raw","uniform","slot_placed"):
        np.testing.assert_allclose(baseline[label],observed["scores"]["dense_reused_sensitivity_qos"][label],
                                   atol=3e-10,rtol=0)
    assert risk==observed["risk"] and ctx.weak==observed["weak"]

    remaining=data[wait:]
    receiver_known=ideal_rate(data[:wait],ctx,start)
    receiver_late=ideal_rate(remaining,ctx,locked)
    eta=1-(scope["dmrs_per_rb_per_slot"]+128/n)/(scope["symbols_per_slot"]*scope["re_per_symbol"])
    oracle_rx=eta*(wait*receiver_known+(n-wait)*receiver_late)/n
    all_directions=[np.broadcast_to(np.eye(phy.TX,dtype=complex),(len(ctx.blocks),phy.TX,phy.TX))
                    for _ in range(phy.TRPS)]
    chosen,count=emitted_candidates(remaining,ctx,all_directions,locked)
    _,new_span=pilot_bases(locked,ctx.online.roles,remaining[0][ctx.blocks],[chosen[-1]])
    same,n_same=emitted_candidates(remaining,ctx,span,locked)
    widened,n_wide=emitted_candidates(remaining,ctx,new_span,locked)
    procedures={"truth_full":chosen,"truth_fixed_span":same,"truth_adapted_span":widened}
    scores={"causal_dense_reused":baseline["uniform"],"ideal_receiver":oracle_rx.tolist()}
    allocations={}
    for label,transmissions in procedures.items():
        rate,k=actual_pick(remaining,noise[wait:],ctx,transmissions,locked,shape)
        scores[label]=parent.combine(early,rate,128,0,scope)["uniform"]
        allocations[label]=k
    result=dict(seed=seed,group=group,weak=ctx.weak,risk=risk,scores=scores,actions=allocations,
                calls=[count,n_same,n_wide],old_modes=sum(q.shape[-1] for q in span),
                new_modes=sum(q.shape[-1] for q in new_span))
    if dst is not None:
        write_json(dst,result)
    return result


def collect(upstream,workers):
    parent.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp=DATA/"receipt.json"
    proof=identity()
    if stamp.exists() and read_json(stamp)!=proof:
        raise ValueError("The diagnostic conditions changed.")
    write_json(stamp,proof)
    items=roster()
    tasks=[r for r in items if not r[-1].exists()]
    start=perf_counter()
    if tasks:
        with ProcessPoolExecutor(workers,initializer=exp.init,initargs=(upstream,)) as pool:
            for i,res in enumerate(pool.map(trial,tasks),1):
                if i==1 or i%16==0 or i==len(tasks):
                    print(i,len(tasks),res["seed"],round(perf_counter()-start,1),flush=True)
    write_json(DATA/"manifest.json",{p.name:file_hash(p) for _,_,_,p in items})


def read_rows():
    assert read_json(DATA/"receipt.json")==identity()
    md=read_json(DATA/"manifest.json")
    rows=[]
    for seed,group,_,file in roster():
        assert file_hash(file)==md[file.name]
        r=read_json(file)
        assert (r["seed"],r["group"])==(seed,group)
        rows.append(r)
    return rows


def evaluate():
    rows=read_rows()
    threshold=exp.check_lock()["threshold"]
    panels={}
    for geo in ("regular","shift"):
        available=[r for r in rows if r["group"].startswith(geo)]
        panels[geo]={}
        for name,sel in (("all",available),("high",[r for r in available if r["risk"]>=threshold[geo]])):
            weak=np.asarray([r["weak"] for r in sel])
            bootstrap=exp.old.bootstrap_indices(np.asarray([r["group"] for r in sel]),8000,1407651)
            value={k:np.array([r["scores"][k] for r in sel]) for k in sel[0]["scores"]}
            bench=value["causal_dense_reused"]
            deltas={k:design.compare(values,bench,weak,bootstrap) for k,values in value.items()
                   if k!="causal_dense_reused"}
            panels[geo][name]=dict(n=len(sel),metrics={k:design.summarize(v,weak) for k,v in value.items()},
                                   comparison=deltas)
            print(geo,name,len(sel),{k:round(v["relative"]["value"]*100,2) for k,v in deltas.items()},flush=True)
    write_json(ROOT/"results.json",dict(identity=identity(),results=panels,manifest=file_hash(DATA/"manifest.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("smoke","collect","evaluate"))
    cli.add_argument("--upstream",type=Path)
    cli.add_argument("--workers",type=int,default=6)
    opt=cli.parse_args()
    if opt.action=="smoke":
        exp.init(opt.upstream)
        seed,group,old,_=roster()[0]
        record=trial((seed,group,old,None))
        assert record["old_modes"]==record["new_modes"]<=24
        print("Identical causal replay, exact transmitted power and separate truth modes checked.",flush=True)
    elif opt.action=="collect":
        collect(opt.upstream,opt.workers)
    else:
        evaluate()

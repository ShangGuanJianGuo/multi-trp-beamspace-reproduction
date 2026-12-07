"""Run the same-packet, explicit-QoS waveform study and report paired results."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_ten"))
import window_study as previous
import run_attribution as design
from coordination import design_samples, phy, role_mask
from hybrid_precoding import alternatives, energy, rates_and_gradient
from rate_constrained import constrained_start, rate_jacobian
from short_report import collect_reports
from spectral_prediction import forecast
from study import decode_forecast, file_hash, read_json, write_json

DATA = ROOT/"development_replayed"
PROTOCOL = ROOT/"protocol.json"


def identity():
    return dict(parent=previous.identity(),prior_manifest=file_hash(previous.DATA/"manifest.json"),
                protocol=file_hash(PROTOCOL),code=file_hash(Path(__file__)),core=file_hash(ROOT/"rate_constrained.py"))


def roster():
    return [(seed,g,old,DATA/f"{seed}.json") for seed,g,_,old in previous.roster()]


def replay_lead(channel,ref,rank,control,control_rank,ctx,selected):
    basis,pre=design_samples(channel[0],ctx,channel[1])
    alt=alternatives(basis,basis,pre,ref,ctx.online.roles,role_mask(ctx),ctx.weak)
    bank=np.stack([ref,control,*alt])
    ranks=np.stack([rank,control_rank,*([rank]*len(alt))])
    bands=np.arange(len(ctx.blocks))
    wave=bank[selected,bands]
    layers=ranks[selected,bands]
    design.previous.check_waves(wave[None],layers[None],ctx)
    assert (energy(wave).sum(0)<=energy(ref).sum(0)+8e-7).all()
    return wave,layers


def trial(item):
    seed,geo,source,output=item
    frame,(ctx,inp)=design.exp.eval_context(seed,geo)
    scale=frame["observations"]["csi_scale"]
    base=decode_forecast(ctx,inp.history,scale)[0]
    ref,rank,risk,controls=design.controls(base["selective"],base["rotate"],ctx,read_json(design.PROTOCOL))
    control,control_rank,_=controls["rank12_equal_energy"]
    n=frame["grid"]["slots_per_csi_interval"]
    scheduled=read_json(previous.PROTOCOL)["slots"]["pre_feedback"]
    time=previous.times(scheduled,n)
    old=read_json(source)
    assert (old["seed"],old["group"],old["weak"],old["risk"])==(seed,geo,ctx.weak,risk)
    early=forecast(inp.history,ctx.online.visible,ctx.online.roles,scale,time)["pencil"][:2]
    initial,prior_rank=replay_lead(early,ref,rank,control,control_rank,ctx,old["early_choice"])
    prediction,packets=collect_reports(inp.history,inp.pilots,inp.plan.stage1.pilot_masks,ctx.blocks,scale,time[2:])
    assert set(len(b)*8 for b in packets.values())=={4864}
    fitted=prediction["filtered_pencil"]
    heading,availability=design_samples(fitted[0],ctx,fitted[1])
    rotating,_=design_samples(prediction["filtered_rotate"][0],ctx,prediction["filtered_rotate"][1])
    change=role_mask(ctx)
    starts=alternatives(heading,heading,availability,ref,ctx.online.roles,change,ctx.weak)
    modes={}
    for name,models in (("explicit_one",[heading]),("explicit_robust",[heading,rotating])):
        modes[name]=constrained_start(models,availability,ref,starts,change,ctx.weak)
    beams=np.stack([w for w,_ in modes.values()])
    phase_rank=np.stack([rank]*len(beams))
    design.previous.check_waves(beams,phase_rank,ctx)
    assert (energy(beams).sum(axis=1)<=energy(ref).sum(axis=0)+2e-8).all()

    data=np.moveaxis(inp.rays.data,-1,1)
    receiver=design.previous.realized_library
    noise=phy.receiver_noise(seed,frame)
    lead=receiver(data[:scheduled],noise[:scheduled],ctx,initial[None],prior_rank[None])[0].mean(axis=0)
    base_lead=receiver(data[:scheduled],noise[:scheduled],ctx,control[None],control_rank[None])[0].mean(axis=0)
    np.testing.assert_allclose((scheduled/n)*(lead-base_lead),old["early_gain"],rtol=0,atol=1e-10)
    after=receiver(data[scheduled:],noise[scheduled:],ctx,beams,phase_rank).mean(axis=1)
    result=(scheduled*lead+(n-scheduled)*after)/n
    scores={name:value.tolist() for name,value in zip(modes,result)}
    scores.update({k:old["rates"][k] for k in read_json(PROTOCOL)["primary_controls"]})
    entry=dict(seed=seed,group=geo,weak=ctx.weak,risk=risk,scores=scores,reference=old["reference"],
               iterations={name:steps for name,(w,steps) in modes.items()},
               used_energy=energy(beams).sum(axis=1).tolist(),allowed_energy=energy(ref).sum(0).tolist())
    if output is not None:
        write_json(output,entry)
    return entry


def collect(upstream,workers):
    spec=identity()
    DATA.mkdir(exist_ok=True)
    receipt=DATA/"receipt.json"
    if receipt.exists() and read_json(receipt)!=spec:
        raise ValueError("Incompatible constraint experiment receipt.")
    write_json(receipt,spec)
    all_cases=roster()
    remaining=[r for r in all_cases if not r[-1].exists()]
    started=perf_counter()
    if remaining:
        with ProcessPoolExecutor(workers,initializer=design.exp.init,initargs=(upstream,)) as pool:
            for i,row in enumerate(pool.map(trial,remaining),1):
                if i==1 or i%16==0 or i==len(remaining):
                    print(i,len(remaining),row["seed"],round(perf_counter()-started,1),flush=True)
    write_json(DATA/"manifest.json",{p.name:file_hash(p) for _,_,_,p in all_cases})


def evaluate():
    assert read_json(DATA/"receipt.json")==identity()
    fingerprints=read_json(DATA/"manifest.json")
    stem=roster()
    old=read_json(previous.DATA/"manifest.json")
    assert set(fingerprints)=={p.name for _,_,_,p in stem}
    rows=[]
    for seed,g,source,p in stem:
        assert fingerprints[p.name]==file_hash(p) and old[source.name]==file_hash(source)
        row=read_json(p)
        assert (row["seed"],row["group"])==(seed,g)
        rows.append(row)
    proof={}
    risk=design.exp.check_lock()["threshold"]
    controls=read_json(PROTOCOL)["primary_controls"]
    for geo in ("regular","shift"):
        all_cases=[r for r in rows if r["group"].startswith(geo)]
        proof[geo]={}
        for subset,cases in (("all",all_cases),("high",[r for r in all_cases if r["risk"]>=risk[geo]])):
            weak=np.asarray([r["weak"] for r in cases])
            draws=design.exp.old.bootstrap_indices(np.asarray([r["group"] for r in cases]),8000,143303)
            rates={k:np.asarray([r["scores"][k] for r in cases]) for k in cases[0]["scores"]}
            comp={b:{k:design.compare(v,rates[b],weak,draws) for k,v in rates.items() if k!=b}
                  for b in controls}
            base=.9*np.asarray([r["reference"] for r in cases])
            other=weak[:,None]!=np.arange(phy.USERS)
            misses={k:int((((v<base-1e-8)&other).any(axis=1)).sum()) for k,v in rates.items()}
            proof[geo][subset]=dict(n=len(cases),comparisons=comp,misses=misses,
                              metrics={k:design.summarize(v,weak) for k,v in rates.items()})
            print(geo,subset,len(cases),{
                k:round(v["relative"]["value"]*100,2)
                for k,v in comp["rank12_equal_energy"].items()},flush=True)
    write_json(ROOT/"development_results.json",dict(sources=identity(),results=proof,
               manifest=file_hash(DATA/"manifest.json")))


def smoke(upstream):
    design.exp.init(upstream)
    rng=np.random.default_rng(1536)
    h=rng.normal(size=(3,5,8,128))+1j*rng.normal(size=(3,5,8,128))
    w=(rng.normal(size=(3,4,32,8))+1j*rng.normal(size=(3,4,32,8)))*.06
    delta=rng.normal(size=w.shape)+1j*rng.normal(size=w.shape)
    delta/=np.linalg.norm(delta)
    pre=np.ones(h.shape[:2])
    rates,grad=rate_jacobian(h,pre,w,True)
    model=rates_and_gradient(h,h,pre,w,0,2.)[1]
    np.testing.assert_allclose(rates,model.mean(axis=0),rtol=0,atol=1e-10)
    plus=rate_jacobian(h,pre,w+delta*1e-4,False)
    minus=rate_jacobian(h,pre,w-delta*1e-4,False)
    np.testing.assert_allclose((plus-minus)/2e-4,2*(grad.conj()*delta).real.sum(axis=(1,2,3,4)),
                               rtol=1e-5,atol=1e-7)
    seed,g,source,_=roster()[0]
    row=trial((seed,g,source,None))
    assert np.isfinite(row["scores"]["explicit_robust"]).all()
    print("Individual rate gradients, observed-input baseline replay and explicit constraint checks passed.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("smoke","collect","evaluate"))
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    a=parser.parse_args()
    if a.action=="smoke":
        smoke(a.upstream)
    elif a.action=="collect":
        collect(a.upstream,a.workers)
    else:
        evaluate()

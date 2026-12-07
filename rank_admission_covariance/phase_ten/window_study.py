"""Closed-loop timing check with a causal forecast during the feedback wait."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_nine"))
import arrival_study as feedback
import run_attribution as design
from coordination import design_samples, phy, role_mask
from hybrid_precoding import alternatives, energy, rates_and_gradient
from spectral_prediction import forecast
from study import decode_forecast, file_hash, read_json, write_json

PROTOCOL = ROOT/"protocol.json"
DATA = ROOT/"development"
UPDATED = ("spatial_rank12","raw_rank12","filtered_rotate","filtered_full",
           "filtered_cross","filtered_weak_cross")


def identity():
    return dict(phase_nine=feedback.identity(),late_manifest=file_hash(feedback.DATA/"manifest.json"),
                protocol=file_hash(PROTOCOL),code=file_hash(Path(__file__)))


def roster():
    return [(seed,g,old,DATA/f"{seed}.json") for seed,g,old in feedback.roster()]


def action(data,ref,rank,control,control_rank,context):
    phase7 = read_json(design.PROTOCOL)
    h,dl = design_samples(data[0],context,data[1])
    allowed = role_mask(context)
    wave = [ref,control,*alternatives(h,h,dl,ref,context.online.roles,allowed,context.weak)]
    labels = np.stack([rank,control_rank,*([rank]*(len(wave)-2))])
    modeled = np.stack([rates_and_gradient(h,h,dl,w,context.weak,2.)[1] for w in wave])
    waves = np.stack(wave)
    caps = energy(waves)
    decision,_ = design.choose(modeled,caps,range(len(waves)),context,phase7)
    band = np.arange(len(context.blocks))
    chosen = waves[decision,band]
    ranks = labels[decision,band]
    design.previous.check_waves(chosen[None],ranks[None],context)
    assert (energy(chosen).sum(axis=0)<=caps[0].sum(axis=0)+8e-7).all()
    return chosen,ranks,decision


def trial(item):
    seed,group,source,path = item
    frame,(ctx,inp) = design.exp.eval_context(seed,group)
    r0 = read_json(PROTOCOL)["slots"]["pre_feedback"]
    n = frame["grid"]["slots_per_csi_interval"]
    scale = frame["observations"]["csi_scale"]
    base = decode_forecast(ctx,inp.history,scale)[0]
    ref,rank,risk,controls = design.controls(base["selective"],base["rotate"],ctx,read_json(design.PROTOCOL))
    fixed, fixrank, _ = controls["rank12_equal_energy"]
    temporal = forecast(inp.history,ctx.online.visible,ctx.online.roles,scale,times(r0,n))["pencil"]
    initial,irank,early_id = action(temporal[:2],ref,rank,fixed,fixrank,ctx)
    later, lrank, late_id = action(temporal[2:],ref,rank,fixed,fixrank,ctx)

    data = np.moveaxis(inp.rays.data,-1,1)
    noise = phy.receiver_noise(seed,frame)
    receiver = design.previous.realized_library
    before = receiver(data[:r0],noise[:r0],ctx,np.stack((fixed,initial)),np.stack((fixrank,irank))).mean(axis=1)
    kept = receiver(data[r0:],noise[r0:],ctx,later[None],lrank[None])[0].mean(axis=0)
    old = read_json(source)
    assert (old["seed"],old["group"])==(seed,group) and old["weak"]==ctx.weak and old["risk"]==risk
    np.testing.assert_allclose(old["scores"]["rank12_equal_energy"],
        receiver(data,noise,ctx,fixed[None],fixrank[None])[0].mean(axis=0),rtol=0,atol=1e-10)
    portion = r0/n
    increment = portion*(before[1]-before[0])
    complete = {f"warm_{name}":np.asarray(old["scores"][name])+increment for name in UPDATED}
    complete["two_window_history"] = portion*before[1]+(1-portion)*kept
    complete.update({name:np.asarray(old["scores"][name]) for name in
                     ("rank12_equal_energy","history_pencil_full","history_same_solver",*UPDATED)})
    motion = old["resource"]["report_bits"]["filtered"]
    # Reserve a maximum-payload two-bandwidth-wide-beam dispatch for both windows.
    coordination_bits = 2*len(ctx.blocks)*phy.USERS*2*phy.TX*2*64
    result=dict(seed=seed,group=group,weak=ctx.weak,risk=risk,
                rates={name:v.tolist() for name,v in complete.items()},early_choice=early_id.tolist(),
                late_history_choice=late_id.tolist(),early_gain=increment.tolist(),reference=old["reference"],
                feedback_bits=motion,coordination_bits_reserved=coordination_bits)
    if path is not None:
        write_json(path,result)
    return result


def times(early,total):
    """Use the actual first and last sample instants of each planned waveform."""
    return (1/total,early/total,(early+1)/total,1.)


def collect(upstream,workers):
    feedback.read_bank()
    DATA.mkdir(exist_ok=True)
    manifest = DATA/"receipt.json"
    version = identity()
    if manifest.exists() and read_json(manifest)!=version:
        raise ValueError("Cannot reuse another time split.")
    write_json(manifest,version)
    cases=roster()
    pending=[it for it in cases if not it[-1].exists()]
    timer=perf_counter()
    if pending:
        with ProcessPoolExecutor(workers,initializer=design.exp.init,initargs=(upstream,)) as exe:
            for i,row in enumerate(exe.map(trial,pending),1):
                if i==1 or i%16==0 or i==len(pending):
                    print(i,len(pending),row["seed"],round(perf_counter()-timer,1),flush=True)
    write_json(DATA/"manifest.json",{out.name:file_hash(out) for s,g,original,out in cases})


def evaluate():
    assert read_json(DATA/"receipt.json")==identity()
    rows = []
    proof = read_json(DATA/"manifest.json")
    assert set(proof)=={out.name for _,_,_,out in roster()}
    for seed,group,_,out in roster():
        assert proof[out.name]==file_hash(out)
        found=read_json(out)
        assert (found["seed"],found["group"])==(seed,group)
        rows.append(found)
    out={}
    thresholds=design.exp.check_lock()["threshold"]
    reference=("rank12_equal_energy","history_pencil_full","two_window_history","warm_raw_rank12","warm_filtered_rotate")
    for geo in ("regular","shift"):
        whole=[r for r in rows if r["group"].startswith(geo)]
        out[geo]={}
        for subset,bank in (("all",whole),("high",[r for r in whole if r["risk"]>=thresholds[geo]])):
            label=np.asarray([r["weak"] for r in bank])
            layout=np.asarray([r["group"] for r in bank])
            draw=design.exp.old.bootstrap_indices(layout,8000,139480)
            rates={k:np.asarray([r["rates"][k] for r in bank]) for k in bank[0]["rates"]}
            pair={ref:{k:design.compare(y,rates[ref],label,draw) for k,y in rates.items() if k!=ref}
                  for ref in reference}
            floor=.90*np.asarray([r["reference"] for r in bank])
            other=np.arange(phy.USERS)[None]!=label[:,None]
            misses={name:int((((y < floor-1e-8)&other).any(axis=1)).sum()) for name,y in rates.items()}
            out[geo][subset]=dict(n=len(bank),metrics={k:design.summarize(y,label) for k,y in rates.items()},
                                  comparisons=pair,misses=misses)
            print(geo,subset,len(bank),{k:round(100*v["relative"]["value"],2) for k,v in pair["rank12_equal_energy"].items()
                                       if k.startswith(("two_","warm_"))},flush=True)
    write_json(ROOT/"development_results.json",dict(sources=identity(),results=out,
               manifest=file_hash(DATA/"manifest.json"),coordinator_bits=rows[0]["coordination_bits_reserved"],
               feedback_bits=rows[0]["feedback_bits"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("smoke","collect","evaluate"))
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if args.action=="smoke":
        design.exp.init(args.upstream)
        seed,g,old,_=roster()[0]
        trial((seed,g,old,None))
        print("Paired baseline replay, pre-report data path and independent energy bounds checked.",flush=True)
    elif args.action=="collect":
        collect(args.upstream,args.workers)
    else:
        evaluate()

"""Collect development policies, freeze a joint choice, then score on untouched scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from collect import (LOCK, full_forecasts, load_upstream, old, phy, prepare, projected_nominal,
                     read_json, realized, write_json, file_hash)
from evaluate import compare, summarize, tail
from spatial_policy import beam_bank, decisions, decode_forecast
from physics import directions, form_candidates, rank_scores

CONTRACT=HERE/"protocol.json"
FROZEN=HERE/"policy.json"
ANCHORS=("full_mean","full_physical","calibrated_calibrated","locked_rotate","locked_matched")
# Tail utility saturates after the protected user's predicted target has been met.
# Each triplet specifies weak weight, saturation level and ordinary worst-user weight.
UTILITIES=((0.,12.,0.),(.5,6.,.25),(1.,5.,.25),(2.,5.,.5),(2.,6.5,.25),
           (2.,8.,.25),(2.,12.,0.),(1.,6.5,.5))
STYLES=("per_stream","site","coherent")
STATE=None


def signature():
    return {str(p.relative_to(HERE.parent)):file_hash(p) for p in
            (CONTRACT,HERE/"physics.py",Path(__file__),LOCK,HERE.parent/"spatial_policy.py",HERE.parent/"collect.py")}


def init(reference):
    global STATE
    _,_,frame=old.contracts()
    STATE=frame,*load_upstream(reference,frame),read_json(LOCK),read_json(old.FIT)


def job(spec):
    seed,group,path,planned=spec
    frame,upstream,recover,prior,old_fit=STATE
    layout=group.split("_")[1]
    if group.startswith("shift"):
        frame={**frame,"geometry":{**frame["geometry"],"spacing_m":235,"speed_mps":[1.5,5.]}}
    ctx,inputs=prepare(seed,layout,frame,upstream,recover,include_data=True)
    bidx=np.arange(6)
    nominal,features,b=full_forecasts(ctx)
    panel=dict(nominal=nominal[None],features=features[None],weak=np.array([ctx.weak]),
               projected=projected_nominal(ctx,b[:,-1])[None])
    actions,_=old.saved_actions(panel,old_fit,"budget")
    data=np.moveaxis(inputs.rays.data,-1,1);noise=phy.receiver_noise(seed,frame)
    scores={};schedule={}
    def record(key,beams,rank):
        y=realized(data,noise,ctx,beams,rank)
        scores[key]=y.mean(axis=(1,2)).tolist()
        schedule[key]=dict(rank=rank.tolist(),beam_bits=int((phy.model.PATTERNS[rank]@ctx.online.roles.astype(int)).sum()*2048))
    for nm in ANCHORS[:3]:
        a=actions[nm][0];record(nm,b[bidx,a],a)
    risk=float(nominal[bidx,actions["full_mean"][0],ctx.weak].mean())
    base,*_=decode_forecast(ctx,inputs.history,frame["observations"]["csi_scale"])
    for src,nm in (("rotate","locked_rotate"),("selective","locked_matched")):
        rule=prior["settings"]["rotate"] if src=="rotate" else prior["challenge_rule"]
        b,_=beam_bank(base[src],ctx)
        a=decisions(base[src],ctx,b)[0][rule["low"] if risk<=rule["cutoff"] else rule["high"]]
        record(nm,b[bidx,a],a%16)
    for src in ("rotate","selective"):
        for robust in (0,1):
            d=None
            for style in STYLES:
                prefix=f"{src}-{robust}-{style}-"
                if planned is not None and not any(v.startswith(prefix) for v in planned):
                    continue
                if d is None:
                    d=directions(base[src],ctx,robust)
                b=form_candidates(d,ctx,style)
                rate=rank_scores(b,base[src],ctx)
                cache={}
                for k,(w,cap,ordinary) in enumerate(UTILITIES):
                    utility=rate.mean(-1)+w*np.minimum(rate[...,ctx.weak],cap)+ordinary*rate.min(-1)
                    for group_name,idx in (("adaptive",np.arange(80)),("rank1",np.arange(0,80,16)),
                                           ("rank2",np.arange(15,80,16)),("equal_power",np.arange(16))):
                        key=f"{prefix}{k}-{group_name}"
                        if planned is None and group_name!="adaptive":
                            continue
                        if planned is not None and key not in planned:
                            continue
                        a=idx[utility[:,idx].argmax(-1)]
                        if a.tobytes() in cache:
                            other=cache[a.tobytes()]
                            scores[key],schedule[key]=scores[other],schedule[other]
                        else:
                            record(key,b[bidx,a],a%16);cache[a.tobytes()]=key
                        schedule[key]={**schedule[key],"boost_indices":(a//16).tolist()}
    write_json(path,dict(seed=seed,group=group,weak=ctx.weak,scores=scores,schedule=schedule))
    return seed


def roster(split):
    return [(s,g,HERE/split/f"{s}.json") for g,(a,b) in read_json(CONTRACT)[split].items() for s in range(a,b)]


def collect(split,reference,workers):
    receipt=signature();planned=None
    if split=="confirmation":
        lock=read_json(FROZEN)
        assert lock["sources"]==receipt
        receipt["lock"]=file_hash(FROZEN)
        planned=set(lock["controls"])|{lock["primary"]}
    folder=HERE/split;folder.mkdir(exist_ok=True)
    path=folder/"receipt.json"
    if path.exists() and read_json(path)!=receipt:
        raise ValueError("Scenario receipt mismatch.")
    write_json(path,receipt)
    specs=roster(split)
    jobs=[(*s,planned) for s in specs if not s[-1].exists()]
    start=perf_counter()
    with ProcessPoolExecutor(workers,initializer=init,initargs=(reference,)) as pool:
        for ix,seed in enumerate(pool.map(job,jobs),1):
            if ix==1 or ix%64==0 or ix==len(jobs):
                print(split,ix,len(jobs),seed,round(perf_counter()-start,1),flush=True)
    write_json(folder/"manifest.json",{p.name:file_hash(p) for _,_,p in specs})


def rows(split):
    files=roster(split);manifest=read_json(HERE/split/"manifest.json")
    expected=signature()
    if split=="confirmation":
        expected["lock"]=file_hash(FROZEN)
    assert read_json(HERE/split/"receipt.json")==expected
    assert set(manifest)=={p.name for _,_,p in files}
    out=[]
    for seed,group,path in files:
        assert file_hash(path)==manifest[path.name]
        v=read_json(path);assert (v["seed"],v["group"])==(seed,group)
        out.append(v)
    return out


def indices(rows,group):
    return [r for r in rows if r["group"].startswith(group)]


def fit():
    dev=rows("development");metrics={}
    for g in ("regular","shift"):
        sub=indices(dev,g);weak=np.asarray([s["weak"] for s in sub])
        metrics[g]={key:summarize(np.array([s["scores"][key][0] for s in sub]),weak) for key in sub[0]["scores"]}
    def priority(key):
        margins=[s[key]["mean"]-max(s["full_mean"]["mean"]+.10,s["locked_rotate"]["mean"]+.05)
                 for s in metrics.values()]
        gain=min(s[key]["weak_tail"]/s["locked_rotate"]["weak_tail"]-1 for s in metrics.values())
        return (min(margins)>=0,gain if min(margins)>=0 else min(margins),min(margins))
    names=list(metrics["regular"])
    best=lambda options:max(options,key=priority)
    main=best(k for k in names if k.startswith("selective-"))
    simple=best(k for k in names if k.startswith("rotate-"))
    src,robust,style,k,_=main.split("-")
    controls=[simple,f"rotate-{robust}-{style}-{k}-adaptive",
              f"{src}-{robust}-per_stream-{k}-adaptive",f"{src}-0-{style}-{k}-adaptive",
              *(main.replace("adaptive",tag) for tag in ("rank1","rank2","equal_power"))]
    frozen=dict(sources=signature(),dev_sha256=file_hash(HERE/"development"/"manifest.json"),
                primary=main,best_simple=simple,controls=sorted(set(controls)-{main}),dev_priority=priority(main))
    if FROZEN.exists() and read_json(FROZEN)!=frozen:
        raise ValueError("Cannot overwrite a different frozen policy.")
    write_json(HERE/"development_metrics.json",metrics);write_json(FROZEN,frozen);print(frozen)


def evaluate():
    bank=rows("confirmation");f=read_json(FROZEN);assert f["sources"]==signature()
    main=f["primary"];out={}
    for g in ("regular","shift"):
        sub=indices(bank,g);weak=np.array([s["weak"] for s in sub])
        draws=old.bootstrap_indices(np.array([s["group"] for s in sub]),8000,988102)
        modes={}
        for j,name in enumerate(("fixed","active","raw")):
            r={k:np.array([s["scores"][k][j] for s in sub]) for k in sub[0]["scores"]}
            metrics={k:{**summarize(v,weak),"actual_worst_tail":float(tail(v.min(-1)))} for k,v in r.items()}
            pairs={k:compare(r[main],v,weak,draws) for k,v in r.items() if k!=main}
            modes[name]=dict(metrics=metrics,comparisons=pairs)
        checks={k:(p["relative"]["value"]>=.10 and p["tail"]["value"]>=.15 and
                   p["tail"]["ci95"][0]>0 and p["mean"]["ci95"][0]>=-.02)
                for k,p in modes["fixed"]["comparisons"].items()}
        out[g]=dict(n=len(sub),scores=modes,material_gain=checks)
        print(g,metrics[main],"fixed main",modes["fixed"]["metrics"][main],"checks",checks)
    write_json(HERE/"results.json",dict(policy_sha256=file_hash(FROZEN),bank_sha256=file_hash(HERE/"confirmation"/"manifest.json"),results=out))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("development","confirmation","fit","evaluate"))
    cli.add_argument("--upstream",type=Path);cli.add_argument("--workers",type=int,default=5)
    args=cli.parse_args()
    if args.action in ("development","confirmation"):
        collect(args.action,args.upstream,args.workers)
    elif args.action=="fit":
        fit()
    else:
        evaluate()

"""Measure what a causal predictor recovers from the Phase 7 information gap."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_seven"))
import run_attribution as design
from coordination import design_samples, phy, role_mask
from hybrid_precoding import alternatives, DESIRED_MASK, energy, rates_and_gradient
from spectral_prediction import forecast
from study import decode_forecast, file_hash, read_json, write_json

PROTOCOL = ROOT/"protocol.json"
DATA = ROOT/"development"


def identity():
    return dict(base=design.identity(),protocol=file_hash(PROTOCOL),main=file_hash(Path(__file__)),
                forecast=file_hash(ROOT/"spectral_prediction.py"))


def roster():
    return [(seed,g,DATA/f"{seed}.json") for seed,g,_ in design.roster()]


def forecast_library(ctx, inp, base, ref, rank, equal_rank, spec, scale):
    """Return causal wave candidates and fully determined choices without data-time CSI."""
    phase7 = read_json(design.PROTOCOL)
    prior, dl = design_samples(base["selective"],ctx,base["rotate"])
    standard, _, plain_index, _ = design.observed_library(prior,dl,ref,ctx,phase7)
    strong, strong_ranks, _ = equal_rank
    keep = len(standard)
    waves = [*standard,strong]
    ranks = [rank]*keep+[strong_ranks]
    scopes = {"same_solver":plain_index.tolist()}
    models = {"previous":(prior,prior)}
    output = forecast(inp.history,ctx.online.visible,ctx.online.roles,scale)
    forecasts = {name:design_samples(x[0],ctx,x[1])[0] for name,x in output.items()}
    for name,(estimate,field) in spec["presets"].items():
        available = forecasts[estimate]
        own,cross = design.field_models(prior,available,ctx.weak)[design.FULL if field=="full" else field]
        models[name] = own,cross
        replacement = alternatives(own,cross,dl,ref,ctx.online.roles,role_mask(ctx),ctx.weak)
        ix = list(range(keep+1)) + list(range(len(waves),len(waves)+len(replacement)))
        waves.extend(replacement)
        ranks.extend([rank]*len(replacement))
        curves = np.stack([rates_and_gradient(own,cross,dl,waves[i],ctx.weak,2.)[1] for i in ix])
        powers = np.stack([energy(waves[i]) for i in ix])
        selection, _ = design.choose(curves,powers,range(len(ix)),ctx,phase7)
        scopes[name] = np.asarray(ix)[selection].tolist()
    return np.stack(waves),np.stack(ranks),scopes,models


def effective_error(model, actual, reference):
    """Per-group error numerator and denominator on one common probe-free beam."""
    d,c = model
    flat = reference.reshape(len(reference),-1,phy.STREAMS)[:,None]
    expected = (actual@flat).reshape(*actual.shape[:2],phy.USERS,2,phy.STREAMS)
    projected = np.where(DESIRED_MASK,(d@flat).reshape(expected.shape),(c@flat).reshape(expected.shape))
    residual = abs(projected-expected)**2
    true = abs(expected)**2
    return [[float(np.where(mask,x,0).sum()) for x in (residual,true)]
            for mask in (DESIRED_MASK,~DESIRED_MASK)]


def trial(item):
    seed,g,path = item
    f,(ctx,inp) = design.exp.eval_context(seed,g)
    spec = read_json(PROTOCOL)
    phase7 = read_json(design.PROTOCOL)
    scale = f["observations"]["csi_scale"]
    base = decode_forecast(ctx,inp.history,scale)[0]
    ref,rank,risk,controls = design.controls(base["selective"],base["rotate"],ctx,phase7)
    bank, ranks, choices, models = forecast_library(ctx,inp,base,ref,rank,controls["rank12_equal_energy"],
                                                     spec,scale)
    design.previous.check_waves(bank,ranks,ctx)
    p = energy(bank)
    assert (p.sum(axis=1) <= p[0].sum(axis=0)+8e-7).all()

    data = np.moveaxis(inp.rays.data,-1,1)
    noise = phy.receiver_noise(seed,f)
    actual = design.previous.realized_library(data,noise,ctx,bank,ranks)
    bands = np.arange(len(ctx.blocks))
    scores = dict(incumbent=actual[0].mean(axis=0))
    for name,(w,r,_) in controls.items():
        scores[name] = design.previous.realized_library(data,noise,ctx,w[None],r[None])[0].mean(axis=0)
    for name,ix in choices.items():
        scores[name] = actual[ix,bands].mean(axis=0)
    excluded = min(6,len(bank))
    for name,space in (("oracle_existing",range(excluded)),("oracle_all",range(len(bank)))):
        selection,_ = design.choose(actual,p,space,ctx,phase7)
        scores[name] = actual[selection,bands].mean(axis=0)
        choices[name] = selection.tolist()
    actual_h = design.matched_truth(data,ctx.blocks)
    errors = {name:effective_error(model,actual_h,ref) for name,model in models.items()}
    row = dict(seed=seed,group=g,weak=ctx.weak,risk=risk,
               scores={k:v.tolist() for k,v in scores.items()},chosen=choices,errors=errors,
               wave_scores=actual.tolist(),wave_energy=p.tolist())
    if path is not None:
        write_json(path,row)
    return row


def collect(upstream,workers):
    design.exp.check_lock()
    DATA.mkdir(exist_ok=True)
    receipt = DATA/"receipt.json"
    sign = identity()
    if receipt.exists() and read_json(receipt)!=sign:
        raise ValueError("Incompatible forecast experiment data.")
    write_json(receipt,sign)
    cases = roster()
    pending = [case for case in cases if not case[-1].exists()]
    started = perf_counter()
    if pending:
        with ProcessPoolExecutor(workers,initializer=design.exp.init,initargs=(upstream,)) as pool:
            for i,answer in enumerate(pool.map(trial,pending),1):
                if i==1 or i%16==0 or i==len(pending):
                    print(i,len(pending),answer["seed"],round(perf_counter()-started,1),flush=True)
    write_json(DATA/"manifest.json",{p.name:file_hash(p) for _,_,p in cases})


def read_rows():
    assert read_json(DATA/"receipt.json")==identity()
    paths = read_json(DATA/"manifest.json")
    assert set(paths)=={p.name for _,_,p in roster()}
    rows = []
    for seed,g,p in roster():
        assert paths[p.name]==file_hash(p)
        row=read_json(p)
        assert (row["seed"],row["group"])==(seed,g)
        rows.append(row)
    return rows


def summarize(rows,spec):
    phase7 = read_json(design.PROTOCOL)
    label = np.asarray([r["weak"] for r in rows])
    rates = {k:np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    boots = design.exp.old.bootstrap_indices(np.asarray([r["group"] for r in rows]),8000,154301)
    refs = ["incumbent",*spec["strong_reference"],"oracle_existing"]
    comparisons = {s:{k:design.compare(v,rates[s],label,boots) for k,v in rates.items() if k!=s} for s in refs}
    weak_tail = {k:{**design.summarize(v,label),"worst_tail":float(design.tail(v.min(axis=-1)))}
                 for k,v in rates.items()}
    floors = (np.arange(phy.USERS)[None]!=label[:,None])
    violations = {k:int((((v < phase7["minimum_other_rate_fraction"]*rates["incumbent"]-1e-8)&floors)
                         .any(axis=1)).sum()) for k,v in rates.items()}
    accuracy = {}
    for key in rows[0]["errors"]:
        error=np.asarray([r["errors"][key] for r in rows]).sum(axis=0)
        accuracy[key]=dict(desired=float(error[0,0]/error[0,1]),cross=float(error[1,0]/error[1,1]))
    target = phase7["target"]
    def hit(p):
        return bool(p["relative"]["value"] >= target["relative_tail"] and p["tail"]["value"] >= target["absolute_tail"]
                    and p["tail"]["ci95"][0]>0 and p["mean"]["ci95"][0]>=target["mean_ci_lower"])
    gates = {k:{name:hit(val) for name,val in s.items()} for k,s in comparisons.items()}
    return dict(n=len(rows),comparisons=comparisons,metrics=weak_tail,service_misses=violations,
                field_nmse=accuracy,gates=gates)


def evaluate():
    spec=read_json(PROTOCOL)
    rows=read_rows()
    risk=design.exp.check_lock()["threshold"]
    result={}
    for geo in ("regular","shift"):
        all_rows=[r for r in rows if r["group"].startswith(geo)]
        result[geo]={}
        for scope,sub in (("all",all_rows),("high",[r for r in all_rows if r["risk"]>=risk[geo]])):
            stats=summarize(sub,spec)
            result[geo][scope]=stats
            print(geo,scope,len(sub),{k:round(100*p["relative"]["value"],2)
                  for k,p in stats["comparisons"]["rank12_equal_energy"].items()},flush=True)
    advance=[name for name in spec["presets"] if all(result[geo]["high"]["gates"][ref][name]
              for geo in ("regular","shift") for ref in ("rank12_equal_energy","same_solver"))]
    write_json(ROOT/"development_results.json",dict(identity=identity(),results=result,broad_candidates=advance,
               manifest=file_hash(DATA/"manifest.json")))


def smoke(upstream):
    design.exp.init(upstream)
    r=trial((1339981,"regular_uniform",None))
    assert len(r["wave_scores"])==30
    assert all(np.isfinite(r["wave_scores"]).ravel())
    print("Causal forecast, exact noisy scoring, and energy-matched selection checked.",flush=True)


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

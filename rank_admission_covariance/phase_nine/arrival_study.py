"""Pilot reuse with byte-matched feedback, delayed dispatch and strong rank controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_eight"))
import forecast_study as spectral
import run_attribution as design
from coordination import design_samples, fit_beams, phy, role_mask
from hybrid_precoding import alternatives, energy, rates_and_gradient
from short_report import collect_reports
from study import decode_forecast, file_hash, read_json, write_json

DATA = ROOT/"development"
PROTOCOL = ROOT/"protocol.json"


def identity():
    return dict(parent=spectral.identity(),protocol=file_hash(PROTOCOL),source=file_hash(Path(__file__)),
                packet=file_hash(ROOT/"short_report.py"))


def roster():
    scenes = read_json(PROTOCOL)["development"]
    return [(s,g,DATA/f"{s}.json") for g,span in scenes.items() for s in range(*span)]


def equal_energy_ranks(channels,sample,pre,ref,ctx):
    """Use the previous same-information positive-rank optimizer at the measured H."""
    prev = design.previous
    in_service = (prev.PATTERNS>0).all(axis=1)
    symbols = prev.PATTERNS[in_service]
    active = prev.ACTIVE[in_service]
    start = prev.initial_waves(channels.mean(axis=0),ctx)[in_service]
    n,b = start.shape[:2]
    permitted = np.repeat(role_mask(ctx)&active[:,None,None,:],b,axis=0)
    initial = start.reshape(n*b,*start.shape[2:])
    fit = fit_beams(np.tile(sample,(n,1,1,1)),np.tile(pre,(n,1)),initial,ctx,permitted,4.,10,.86)
    fitted = fit.reshape(start.shape)
    cap = energy(ref).sum(axis=0)
    scaled = []
    for waves in (start,fitted):
        ratio = np.minimum(1,np.sqrt(cap[None]/np.maximum(energy(waves).sum(axis=1),1e-30)))
        scaled.extend(waves*ratio[:,None,:,None,None])
    labels = np.broadcast_to(symbols[:,None,:],(n,b,phy.USERS))
    return scaled,list(labels)+list(labels)


def shifted_waveforms(ref,rank,old,oldranks,ctx,prior,pre,channels):
    pairs = {name:design_samples(h[0],ctx,h[1])[0] for name,h in channels.items()}
    spec = read_json(design.PROTOCOL)
    choices = {}
    waves = [ref,old]
    labels = [rank,oldranks]
    settings = (("spatial_rank12","spatial_rotate","rank12"),
                ("raw_rank12","raw_pencil","rank12"),
                ("filtered_rotate","filtered_rotate","full"),
                ("filtered_full","filtered_pencil","full"),
                ("filtered_cross","filtered_pencil","cross"),
                ("filtered_weak_cross","filtered_pencil","weak_cross"))
    for name,source,mode in settings:
        latest = pairs[source]
        desired,cross = design.field_models(prior,latest,ctx.weak)[
            design.FULL if mode in ("full","rank12") else mode]
        extra = alternatives(desired,cross,pre,ref,ctx.online.roles,role_mask(ctx),ctx.weak)
        active = [rank]*len(extra)
        if mode=="rank12":
            ranked,ranks = equal_energy_ranks(channels[source],latest,pre,ref,ctx)
            extra.extend(ranked)
            active.extend(ranks)
        ix = [0,1]+list(range(len(waves),len(waves)+len(extra)))
        waves.extend(extra)
        labels.extend(active)
        pred = np.stack([rates_and_gradient(desired,cross,pre,waves[x],ctx.weak,2.)[1] for x in ix])
        power = np.stack([energy(waves[x]) for x in ix])
        pick,_=design.choose(pred,power,range(len(ix)),ctx,spec)
        choices[name] = np.asarray(ix)[pick].tolist()
    return np.stack(waves),np.stack(labels),choices,pairs


def trial(task):
    seed,group,path = task
    frame,(ctx,inp) = design.exp.eval_context(seed,group)
    spec = read_json(PROTOCOL)
    scale = frame["observations"]["csi_scale"]
    prior = decode_forecast(ctx,inp.history,scale)[0]
    ref,ranks,risk,baseline = design.controls(prior["selective"],prior["rotate"],ctx,read_json(design.PROTOCOL))
    prior_samples,pre = design_samples(prior["selective"],ctx,prior["rotate"])
    incumbent,inc_rank,_ = baseline["rank12_equal_energy"]
    first = spec["feedback_wait_slots"]
    slots = frame["grid"]["slots_per_csi_interval"]
    times = np.asarray(((first+1)/slots,1.))
    estimates,packets = collect_reports(inp.history,inp.pilots,inp.plan.stage1.pilot_masks,ctx.blocks,scale,times)
    totals = {name:len(payload)*8 for name,payload in packets.items()}
    assert set(totals.values())=={spec["payload"]["network_source_bits"]}
    wave,labels,actions,models = shifted_waveforms(ref,ranks,incumbent,inc_rank,ctx,prior_samples,pre,estimates)
    design.previous.check_waves(wave,labels,ctx)
    power=energy(wave)
    assert (power.sum(axis=1)<=power[0].sum(axis=0)+8e-7).all()

    data = np.moveaxis(inp.rays.data,-1,1)
    noise = phy.receiver_noise(seed,frame)
    score = design.previous.realized_library
    early = score(data[:first],noise[:first],ctx,incumbent[None],inc_rank[None])[0]
    late = score(data[first:],noise[first:],ctx,wave,labels)
    bands=np.arange(len(ctx.blocks))
    def actual(x):
        values = (first*early+(slots-first)*late[x,bands])/slots
        return values.mean(axis=0)
    results = {name:actual(a) for name,a in actions.items()}
    results["rank12_equal_energy"] = actual(np.ones(len(bands),dtype=int))
    plain,plain_rank,_ = baseline["rank12"]
    results["rank12"] = score(data,noise,ctx,plain[None],plain_rank[None])[0].mean(axis=0)
    no_update_bank,no_update_ranks,no_update, _ = spectral.forecast_library(
        ctx,inp,prior,ref,ranks,baseline["rank12_equal_energy"],read_json(spectral.PROTOCOL),scale)
    for name in ("same_solver","pencil_full"):
        pick = no_update[name]
        results["history_"+name] = score(data,noise,ctx,no_update_bank[pick,bands][None],
                                          no_update_ranks[pick,bands][None])[0].mean(axis=0)

    composed = (first*early[None]+(slots-first)*late)/slots
    base_rates = (first*early+(slots-first)*late[0])/slots
    oracle,_ = design.choose(composed,power,range(len(wave)),ctx,read_json(design.PROTOCOL))
    results["oracle_report_bank"] = composed[oracle,bands].mean(axis=0)
    actions["oracle_report_bank"]=oracle.tolist()
    resource = dict(report_bits=totals, reused_pilot_re=int(sum(ctx.resource_ledger["csi_rs_re_per_rb"])),
                    extra_pilot_re=0, wait_slots=first,
                    nonservice_samples=int(inp.plan.stage1.pilot_masks[~ctx.online.roles].sum()))
    time_matched = data[[first,-1]][:,ctx.blocks[:,design.RB_SAMPLES]]
    raw = time_matched.swapaxes(0,1).reshape(len(bands),-1,*data.shape[-4:])
    actual_ch = phy.flat_channel(raw)
    errors = {name:spectral.effective_error((est,est),actual_ch,ref) for name,est in models.items()}
    entry=dict(seed=seed,group=group,weak=ctx.weak,risk=risk,
               scores={k:v.tolist() for k,v in results.items()},actions=actions,resource=resource,
               errors=errors, reference=base_rates.mean(axis=0).tolist(),
               candidate_energy=power.tolist(),candidate_rates=composed.tolist())
    if path is not None:
        write_json(path,entry)
    return entry


def gather(upstream,workers):
    design.exp.check_lock()
    DATA.mkdir(exist_ok=True)
    receipt=DATA/"receipt.json"
    evidence=identity()
    if receipt.exists() and read_json(receipt)!=evidence:
        raise ValueError("Receipt was created by another report design.")
    write_json(receipt,evidence)
    sources=roster()
    todo=[r for r in sources if not r[-1].exists()]
    start=perf_counter()
    if todo:
        with ProcessPoolExecutor(workers,initializer=design.exp.init,initargs=(upstream,)) as pool:
            for n,row in enumerate(pool.map(trial,todo),1):
                if n==1 or n%16==0 or n==len(todo):
                    print(n,len(todo),row["seed"],round(perf_counter()-start,1),flush=True)
    write_json(DATA/"manifest.json",{file.name:file_hash(file) for _,_,file in sources})


def read_bank():
    assert read_json(DATA/"receipt.json")==identity()
    manifest=read_json(DATA/"manifest.json")
    assert set(manifest)=={file.name for _,_,file in roster()}
    results=[]
    for seed,group,file in roster():
        assert manifest[file.name]==file_hash(file)
        row=read_json(file)
        assert (row["seed"],row["group"])==(seed,group)
        results.append(row)
    return results


def score_group(cases,protocol):
    weak=np.array([r["weak"] for r in cases])
    layout=np.array([r["group"] for r in cases])
    boots=design.exp.old.bootstrap_indices(layout,8000,137620)
    table={k:np.asarray([r["scores"][k] for r in cases]) for k in cases[0]["scores"]}
    metrics={k:design.summarize(y,weak) for k,y in table.items()}
    refs=protocol["strong_controls"]+["history_pencil_full"]
    pairs={ref:{k:design.compare(y,table[ref],weak,boots) for k,y in table.items() if k!=ref} for ref in refs}
    resource={key:int(np.min([r["resource"][key] for r in cases]))
              for key in ("extra_pilot_re","wait_slots","nonservice_samples")}
    rate_floor=np.asarray([r["reference"] for r in cases]) * .90
    important=weak[:,None]!=np.arange(phy.USERS)
    violations={k:int((((y<rate_floor-1e-8)&important).any(axis=1)).sum()) for k,y in table.items()}
    errors={}
    for name in cases[0]["errors"]:
        group=np.asarray([r["errors"][name] for r in cases]).sum(axis=0)
        errors[name]=(group[:,0]/group[:,1]).tolist()
    target=read_json(design.PROTOCOL)["target"]
    def hit(stat):
        return bool(stat["relative"]["value"]>=target["relative_tail"]
                    and stat["tail"]["value"]>=target["absolute_tail"]
                    and stat["tail"]["ci95"][0]>0 and stat["mean"]["ci95"][0]>=target["mean_ci_lower"])
    return dict(n=len(cases),metrics=metrics,comparisons=pairs,service_misses=violations,field_nmse=errors,
                resource=resource,passes={r:{k:hit(s) for k,s in x.items()} for r,x in pairs.items()})


def evaluate():
    available=read_bank()
    protocol=read_json(PROTOCOL)
    cut=design.exp.check_lock()["threshold"]
    result={}
    for genre in ("regular","shift"):
        subset=[r for r in available if r["group"].startswith(genre)]
        result[genre]={}
        for target,rows in (("all",subset),("high",[r for r in subset if r["risk"]>=cut[genre]])):
            values=score_group(rows,protocol)
            result[genre][target]=values
            print(genre,target,len(rows),{k:round(v["relative"]["value"]*100,2)
                  for k,v in values["comparisons"]["rank12_equal_energy"].items()},flush=True)
    write_json(ROOT/"development_results.json",dict(sources=identity(),results=result,manifest_sha256=file_hash(DATA/"manifest.json")))


def smoke(upstream):
    design.exp.init(upstream)
    frame,(ctx,with_data)=design.exp.eval_context(1369971,"shift_uniform")
    _,up,recovery,_=design.exp.STATE
    blind_ctx,blind=design.exp.prepare(1369971,"uniform",frame,up,recovery,include_data=False)
    assert blind.rays.data is None
    scale=frame["observations"]["csi_scale"]
    original=with_data.plan.stage1.pilot_masks.astype(bool)
    first,pack=collect_reports(with_data.history,with_data.pilots,original,ctx.blocks,scale,(.375,1.))
    changed=np.where(original,blind.pilots,complex(500,25))
    second,other=collect_reports(blind.history,changed,original,blind_ctx.blocks,scale,(.375,1.))
    assert pack==other
    for k in first:
        np.testing.assert_array_equal(first[k],second[k])
    r=trial((1369971,"shift_uniform",None))
    assert set(r["resource"]["report_bits"].values())=={4864}
    assert r["resource"]["nonservice_samples"]>0
    assert np.isfinite(r["candidate_rates"]).all()
    print("Packet bits, no future/unmeasured inputs, two-slot delay and equal-energy waves checked.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("smoke","collect","evaluate"))
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if args.action=="smoke":
        smoke(args.upstream)
    elif args.action=="collect":
        gather(args.upstream,args.workers)
    else:
        evaluate()

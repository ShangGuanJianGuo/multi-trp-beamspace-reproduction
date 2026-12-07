"""End-to-end Phase 12 trial with dense pilot reuse as an explicit counterfactual."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_eleven"))
import constraint_study as existing
from basis_codec import basis_packet, decode_basis
from beamspace_probe import observe, serialize, unpack
from coordination import design_samples, phy
from hybrid_precoding import alternatives, energy
from phase_one_geometry import circular_noise, ray_scene
from projected_csi import coordinates, forecast_response, outbound, permitted, projected_truth, transmit
from sounding import decode_complex,encode_complex
from spectral_prediction import forecast
from study import file_hash,read_json,write_json
from upstream_inputs import closed_archive

design=existing.design
previous=design.previous
exp=design.exp
DATA=ROOT/"physical_development"
PROTO=ROOT/"protocol.json"
CONTRACT=ROOT/"physical_experiment.json"
BOOK=np.exp(-2j*np.pi*np.outer(np.arange(32),np.arange(32))/32)/np.sqrt(32)
SCOPES=("projected","dense_separate","dense_reused")


def identity():
    return dict(parent=existing.identity(),files={
        p.name:file_hash(p) for p in (PROTO,CONTRACT,Path(__file__),ROOT/"basis_codec.py",
                                      ROOT/"projected_csi.py",ROOT/"beamspace_probe.py")})


def roster():
    return [(seed,group,DATA/f"{seed}.json")
            for group,span in read_json(PROTO)["prospective_development"].items() for seed in range(*span)]


def frame_for(group):
    frame,up,_,change=exp.STATE
    if group.startswith("shift"):
        frame={**frame,"geometry":{**frame["geometry"],**change}}
    return frame,up


def reserve_context(frame,up,history,spec,fixed_roles=None,grid_current=128):
    """This function has no instantaneous service/CPI or channel object argument."""
    t=frame["grid"]["slots_per_csi_interval"]*frame["grid"]["slot_ms"]
    ages=np.arange(len(history),0,-1)*t
    if fixed_roles is None:
        known=up.pipeline.plan_interval(history,np.ones((phy.USERS,phy.TRPS),bool),up.noise_power,ages)
        roles=known.stage2.sparse_role
    else:
        roles=fixed_roles
    strength=(roles*(abs(history)**2).sum(axis=(0,3,4,5))).sum(axis=1)
    dims=spec["physical_scope"]
    counts=grid_current+dims["archive_re_per_rb_per_interval"]
    reserve=phy.dl_availability(frame,np.full(dims["rb"],counts))
    bands=np.stack(phy.grids(frame)[0])
    return SimpleNamespace(online=SimpleNamespace(roles=roles),weak=int(strength.argmin()),
                           blocks=bands,availability=reserve)


def planned_wave(history,ctx,frame,times):
    """Plan the startup waveform and pilot subspaces solely from closed history."""
    scale=frame["observations"]["csi_scale"]
    reserved=np.zeros(np.moveaxis(history[0],-1,0).shape,complex)
    roles=ctx.online.roles
    archive=forecast(history,reserved,np.zeros_like(roles),scale,times)
    found,_,risk=exp.schedule(ctx,archive["pencil"][0],archive["phase"][0])
    native=found["select_all"]
    quota=(abs(native)**2).sum(axis=-2)
    reference=phy.model.power_project(native.astype(np.complex64).astype(complex),quota)
    allowed=[found[k] for k in ("rate_all","cross_search","joint_robust")]
    counts=basis_packet(reference,roles,BOOK,archive["pencil"][0][ctx.blocks],allowed,30)
    bases={k:decode_basis(reference,roles,BOOK,packet) for k,packet in counts.items()}
    return reference,archive,bases,counts,risk


def receiver_context(ctx):
    return SimpleNamespace(availability=np.ones_like(ctx.availability),blocks=ctx.blocks)


def late_models(history,predicted,ctx,span,measurement,frame,times,size):
    report,used=serialize(measurement,encode_complex,size)
    z=unpack(report,span,phy.USERS,phy.RX,decode_complex)
    values,alternative=forecast_response(history,predicted,span,z,ctx.blocks,
                                         frame["observations"]["csi_scale"],times)
    h,known=design_samples(values[0],ctx,values[1])
    alt,_=design_samples(alternative[0],ctx,alternative[1])
    return h,alt,known,values,report,used


def combine(early,late,csi,archive,model):
    """Count exactly the same RE with both uniform and early-slot reservations."""
    total=model["slots_per_interval"]
    slot=model["symbols_per_slot"]*model["re_per_symbol"]
    overhead=model["dmrs_per_rb_per_slot"]
    raw=(early.sum(axis=0)+(total-len(early))*late)/total
    available=1-(overhead+(csi+archive)/total)/slot
    local=np.full(total,1-overhead/slot)
    local[0]-=csi/slot
    local[1]-=archive/slot
    assert local.min()>=0 and abs(local.mean()-available)<1e-12
    weighted=(local[0]*early[0]+local[1]*early[1]+local[len(early):].sum()*late)/total
    return dict(raw=raw.tolist(),uniform=(available*raw).tolist(),slot_placed=weighted.tolist())


def sensitivities(data,noise,ctx,span,ref,rank,opts,actual_options):
    """A physically realizable offline reference within the exact same pilot span."""
    times=np.array([opts["physical_scope"]["wait_slots"],data.shape[0]-1])
    targets=projected_truth(data[times],ctx.blocks,span)
    future,reserve=design_samples(targets[0],ctx,targets[1])
    projected=coordinates(ref,span)
    candidates=alternatives(future,future,reserve,projected,ctx.online.roles,permitted(ctx,span),ctx.weak)
    wave=[ref,*[w for w,_ in actual_options.values()],*[transmit(z,span) for z in candidates]]
    labels=[rank,*[r for _,r in actual_options.values()],*([rank]*len(candidates))]
    waves,ranks=np.stack(wave),np.stack(labels)
    previous.check_waves(waves,ranks,ctx)
    budget=energy(waves)
    assert (budget.sum(axis=1)<=budget[0].sum(axis=0)+8e-7).all()
    start=opts["physical_scope"]["wait_slots"]
    scores=previous.realized_library(data[start:],noise[start:],receiver_context(ctx),waves,ranks)
    choice,_=previous.select(scores,ctx.weak,np.arange(len(waves)),.90,.02,budget)
    return scores[choice,np.arange(len(ctx.blocks))].mean(axis=0),choice.tolist()


def trial(item):
    seed,group,path=item
    spec=read_json(PROTO)
    contract=spec["physical_scope"]
    frame,up=frame_for(group)
    rays=ray_scene(seed,group.split("_")[1],frame,include_data=True)
    history=closed_archive(rays,seed,frame,up)
    ctx=reserve_context(frame,up,history,spec)
    wait=contract["wait_slots"]
    count=contract["slots_per_interval"]
    times=np.asarray(((wait+1)/count,1.))
    ref,archive,bases,identifiers,risk=planned_wave(history,ctx,frame,np.r_[0.,times])
    ranks=np.full((len(ctx.blocks),phy.USERS),2,dtype=np.uint8)

    acquisition=np.moveaxis(rays.acquisition,-1,0)
    rng=np.random.default_rng(np.random.SeedSequence([seed,141951]))
    pilot_noise=circular_noise(rng,acquisition.shape,1.)
    full_noisy=acquisition.astype(complex)+pilot_noise
    bank={}
    resources={}
    for kind,basis in bases.items():
        sizes=[span.shape[-1] for span in basis]
        zeros=[np.zeros((len(span),ctx.blocks.shape[1],phy.USERS,phy.RX,span.shape[-1])) for span in basis]
        # H0 Q + N Q, with common coordinate white noise and the same unit RE.
        report=observe(full_noisy,ctx.blocks,basis,zeros)
        h,rotation,pre,estimated,wire,used=late_models(history,archive["pencil"][1:],ctx,basis,report,
                                                        frame,times,spec["communication"]["max_report_bits"]//8)
        predicted,meta=outbound(previous,ctx,basis,h,rotation,pre,ref,estimated,.90,.02)
        bank[kind]=(predicted,meta)
        resources[kind]=dict(current_re=sum(sizes),response_bits=len(wire)*8,active_bits=used,
                             basis_bits=len(identifiers[kind])*8,station_modes=sizes)
    assert resources["energy"]["current_re"]==resources["sensitivity"]["current_re"]<=24
    data=np.moveaxis(rays.data,-1,1)
    noise=phy.receiver_noise(seed,frame)
    raw_ctx=receiver_context(ctx)
    early=np.stack([previous.realized_library(data[s:s+1],noise[s:s+1],raw_ctx,ref[None],ranks[None])[0].mean(0)
                    for s in range(wait)])
    dense=contract["trps"]*spec["sounding"]["dense_shared_per_trp"]
    archive_re=contract["archive_re_per_rb_per_interval"]
    scores={}
    detailed={}
    cap=energy(ref).sum(axis=0)
    for kind,(decisions,meta) in bank.items():
        table={}
        for method,(wave,rank) in decisions.items():
            previous.check_waves(wave[None],rank[None],ctx)
            assert (energy(wave).sum(axis=0)<=cap+8e-7).all()
            late=previous.realized_library(data[wait:],noise[wait:],raw_ctx,wave[None],rank[None])[0].mean(0)
            for label,csi,archive_charge in (("projected",resources[kind]["current_re"],archive_re),
                                            ("dense_separate",dense,archive_re),("dense_reused",dense,0)):
                scores[f"{label}_{kind}_{method}"]=combine(early,late,csi,archive_charge,contract)
            table[method]=dict(selected_ranks=rank.tolist(),station_energy=energy(wave).sum(axis=0).tolist())
        detailed[kind]=dict(solve=meta,limits=table)
    oracle,choice=sensitivities(data,noise,ctx,bases["sensitivity"],ref,ranks,spec,
                                bank["sensitivity"][0])
    scores["sensitivity_span_oracle"]=combine(early,oracle,resources["sensitivity"]["current_re"],archive_re,contract)
    raw_ref=previous.realized_library(data[wait:],noise[wait:],raw_ctx,ref[None],ranks[None])[0].mean(0)
    scores["common_reference"]=combine(early,raw_ref,resources["sensitivity"]["current_re"],archive_re,contract)
    result=dict(seed=seed,group=group,weak=ctx.weak,risk=risk,cap=cap.tolist(),arms=resources,
                frozen_start=early.tolist(),scores=scores,details=detailed,oracle=choice)
    if path is not None:
        write_json(path,result)
    return result


def collect(upstream,workers):
    exp.check_lock()
    DATA.mkdir(exist_ok=True)
    receipt=DATA/"receipt.json"
    exact=identity()
    if receipt.exists() and read_json(receipt)!=exact:
        raise ValueError("Physical receipt and files differ.")
    write_json(receipt,exact)
    timing=perf_counter()
    cases=roster()
    incomplete=[row for row in cases if not row[-1].exists()]
    if incomplete:
        with ProcessPoolExecutor(workers,initializer=exp.init,initargs=(upstream,)) as pool:
            for i,row in enumerate(pool.map(trial,incomplete),1):
                if i==1 or i%16==0 or i==len(incomplete):
                    print(i,len(incomplete),row["seed"],round(perf_counter()-timing,1),flush=True)
    write_json(DATA/"manifest.json",{file.name:file_hash(file) for _,_,file in cases})


def read_rows():
    assert read_json(DATA/"receipt.json")==identity()
    proof=read_json(DATA/"manifest.json")
    cases=roster()
    assert set(proof)=={file.name for _,_,file in cases}
    rows=[]
    for seed,group,path in cases:
        assert file_hash(path)==proof[path.name]
        row=read_json(path)
        assert (row["seed"],row["group"])==(seed,group)
        rows.append(row)
    return rows


def summarize_group(rows):
    weak=np.array([r["weak"] for r in rows])
    boot=exp.old.bootstrap_indices(np.array([r["group"] for r in rows]),8000,1409002)
    strong=("dense_reused_sensitivity_qos","dense_reused_sensitivity_rank12",
            "dense_separate_sensitivity_rank12","dense_separate_energy_rank12",
            "projected_energy_qos","projected_energy_rank12")
    output={}
    for score in ("uniform","slot_placed","raw"):
        bank={key:np.array([r["scores"][key][score] for r in rows]) for key in rows[0]["scores"]}
        delta={ref:{name:design.compare(y,bank[ref],weak,boot) for name,y in bank.items() if name!=ref}
               for ref in strong}
        other=np.arange(phy.USERS)[None]!=weak[:,None]
        guards={name:int((((y<.9*bank["common_reference"]-1e-8)&other).any(axis=1)).sum()) for name,y in bank.items()}
        net_req=read_json(design.PROTOCOL)["target"]
        check={b:{k:(v["relative"]["value"]>=net_req["relative_tail"]
                     and v["tail"]["value"]>=net_req["absolute_tail"]
                     and v["tail"]["ci95"][0]>0 and v["mean"]["ci95"][0]>=net_req["mean_ci_lower"])
                 for k,v in other_pairs.items()} for b,other_pairs in delta.items()}
        output[score]=dict(metrics={k:design.summarize(v,weak) for k,v in bank.items()},
                           pair=delta,non_target_misses=guards,thresholds_met=check)
    return dict(n=len(rows),results=output)


def evaluate():
    cls=exp.check_lock()["threshold"]
    data=read_rows()
    output={}
    for geo in ("regular","shift"):
        whole=[r for r in data if r["group"].startswith(geo)]
        output[geo]={}
        for tag,rows in (("all",whole),("high",[r for r in whole if r["risk"]>=cls[geo]])):
            if not rows:
                output[geo][tag]=dict(n=0)
                continue
            out=summarize_group(rows)
            output[geo][tag]=out
            comp=out["results"]["uniform"]["pair"]
            name="projected_sensitivity_qos"
            print(geo,tag,len(rows),{k:round(v[name]["relative"]["value"]*100,2)
                   for k,v in comp.items()},flush=True)
    checked=dict(sources=identity(),results=output,manifest_sha256=file_hash(DATA/"manifest.json"))
    write_json(ROOT/"physical_results.json",checked)


def smoke(upstream):
    exp.init(upstream)
    frame,up=frame_for("regular_uniform")
    seed=1399981
    no_future=ray_scene(seed,"uniform",frame,include_data=False)
    with_future=ray_scene(seed,"uniform",frame,include_data=True)
    assert no_future.data is None
    h=closed_archive(no_future,seed,frame,up)
    later=closed_archive(with_future,seed,frame,up)
    np.testing.assert_array_equal(h,later)
    spec=read_json(PROTO)
    ctx=reserve_context(frame,up,h,spec)
    t=(0.,.375,1.)
    ref,_,basis,packet,_=planned_wave(h,ctx,frame,t)
    another,_,_,again,_=planned_wave(later,ctx,frame,t)
    assert packet==again
    np.testing.assert_array_equal(ref,another)
    for kind,vectors in basis.items():
        for q in vectors:
            identity_mode=q.conj().swapaxes(-2,-1)@q
            np.testing.assert_allclose(identity_mode,np.broadcast_to(np.eye(q.shape[-1]),identity_mode.shape),
                                       rtol=0,atol=1e-11)
        np.testing.assert_allclose(transmit(coordinates(ref,vectors),vectors),ref,rtol=0,atol=1e-10)
    rec=trial((seed,"regular_uniform",None))
    for solver in ("rank12","qos"):
        np.testing.assert_array_equal(rec["scores"][f"projected_sensitivity_{solver}"]["raw"],
                                      rec["scores"][f"dense_reused_sensitivity_{solver}"]["raw"])
    print("No future-access path, coded equivalent waves, equal noise input and both physical ledgers verified.",flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("action",choices=("smoke","collect","evaluate"))
    a.add_argument("--upstream",type=Path)
    a.add_argument("--workers",type=int,default=6)
    opt=a.parse_args()
    if opt.action=="smoke":
        smoke(opt.upstream)
    elif opt.action=="collect":
        collect(opt.upstream,opt.workers)
    else:
        evaluate()

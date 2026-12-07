"""Compare causal joint rank selection with the exact same candidate policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_thirty"))
import temporal_headroom as headroom
from coefficient_packet import compact_coefficients, physical_wave, transport
from coordination import RB_SAMPLES
from forecast_selection import select_forecast
from hybrid_precoding import alternatives, energy, rates_and_gradient
from projected_csi import coordinates, permitted, transmit
from rate_constrained import constrained_start
from segment_policy import select_segments
from study import file_hash, read_json, write_json

timing = headroom.timing
physical = headroom.physical
experiment = headroom.experiment
stagger = headroom.stagger
local = headroom.local
phy = headroom.phy
previous = headroom.previous
PROTOCOL = ROOT / "protocol.json"
DATA = ROOT / "development"
WINDOWS = {"fixed": [(2,8)], "split": [(2,5),(5,8)], "split_rank2": [(2,5),(5,8)]}


def identity():
    files = (Path(__file__), PROTOCOL, ROOT/"coefficient_packet.py", ROOT/"forecast_selection.py")
    return dict(parent=headroom.identity(), manifest=file_hash(headroom.DATA/"manifest.json"),
                files={p.name:file_hash(p) for p in files})


def roster():
    return [(seed, group, matched, oracle, DATA/oracle.name) for seed,group,matched,oracle in headroom.roster()]


def flatten(models, a, b, ctx):
    rb = ctx.blocks[:, RB_SAMPLES]
    return [phy.flat_channel(h[a:b, rb].swapaxes(0,1).reshape(len(rb),-1,*h.shape[-4:])) for h in models]


def evaluate_rates(beams, model, ctx):
    return np.asarray([[rates_and_gradient(h,h,np.ones(h.shape[:2]),w,ctx.weak,2.)[1]
                        for w in beams] for h in model])


def make_bank(model, ctx, span, reference, incumbent, rank_two):
    ref = coordinates(reference, span)
    mask = permitted(ctx, span)
    avail = np.ones(model[0].shape[:2])
    shapes = alternatives(model[0],model[1],avail,ref,ctx.online.roles,mask,ctx.weak)
    reform, _ = constrained_start(model,avail,ref,[*shapes,*[coordinates(w,span) for w in incumbent]],
                                    mask,ctx.weak,iterations=40)
    bank = [reference,*incumbent,*[transmit(x,span) for x in shapes],transmit(reform,span)]
    if rank_two:
        return np.stack(bank), np.full((len(bank),len(ctx.blocks),phy.USERS),2,np.uint8)
    return local.rank_variants(bank)


def trial(item):
    seed, group, frozen, statistics, output = item
    known, bound = read_json(frozen),read_json(statistics)
    controls = known["scores"]
    stamp = controls["eager_sensitivity"]
    settings = read_json(physical.PROTO)
    scope = settings["physical_scope"]
    frame, up = physical.frame_for(group)
    n, wait = scope["slots_per_interval"],scope["wait_slots"]
    assert (n,wait)==(8,2)
    scene = physical.ray_scene(seed,group.split("_")[1],frame,include_data=True)
    history = physical.closed_archive(scene,seed,frame,up)
    ctx = physical.reserve_context(frame,up,history,settings)
    reference, _, bases, indexes, risk = physical.planned_wave(history,ctx,frame,(0.,.375,1.))
    cap = energy(reference).sum(axis=0)
    assert (risk,ctx.weak)==(bound["risk"],bound["weak"])
    np.testing.assert_array_equal(cap,bound["cap"])
    span = bases["sensitivity"]
    roots = (2*ctx.online.roles.sum(axis=0)).astype(int)
    first = [q[...,:r] for q,r in zip(span,roots)]
    last = [q[...,r:] for q,r in zip(span,roots)]
    present = np.moveaxis(scene.acquisition,-1,0)
    rng = np.random.default_rng(np.random.SeedSequence([seed,141951]))
    sampled = present.astype(complex)+physical.circular_noise(rng,present.shape,1.)
    dims = read_json(stagger.PROTOCOL)["packets"]
    reports = [stagger.packet(sampled,first,ctx,0,wait,dims["reference_bytes"],0),
               stagger.packet(sampled,last,ctx,0,wait,dims["residual_bytes"],len(indexes["sensitivity"])*8)]
    assert all(p.delivered==wait for p in reports)
    assert sum(p.pilot_re for p in reports)==stamp["pilot"]<=24
    assert sum(len(p.payload)*8 for p in reports)==stamp["response_bits"]==14656
    assert sum(p.basis_bits for p in reports)==stamp["basis_bits"]==240
    scale = frame["observations"]["csi_scale"]

    def archive(times):
        waves = physical.forecast(history,np.zeros_like(sampled),np.zeros_like(ctx.online.roles),
                                  scale,np.asarray(times)/n)["pencil"]
        return dict(zip(times,waves))

    def prediction(closed, release, when):
        parts = [stagger.forecast_part(ctx,scale,history,closed,q,p,release,when,n,present.shape)
                 for q,p in zip((first,last),reports)]
        return stagger.join(parts,roots)

    base_archive = archive((0,1,3,4,8))
    incumbent = [timing.solve(ctx,span,reference,prediction(base_archive,t,d))
                 for t,d in ((2,(3,3)),(3,(4,8)))]
    times = tuple(range(n+1))
    estimated = prediction(archive(times),wait,times[1:])
    on_air = [x for x,_ in incumbent]
    nre = scope["symbols_per_slot"]*scope["re_per_symbol"]
    post = 1-scope["dmrs_per_rb_per_slot"]/nre
    first_weight = np.asarray([post-stamp["pilot"]/nre,post])/n
    known_start = sum(w*evaluate_rates(coordinates(reference,span)[None],flatten(estimated,t,t+1,ctx),ctx)[:,0].mean(1)
                      for t,w in enumerate(first_weight))
    estimated_control = known_start.copy()
    for w,(a,b) in zip(on_air,((2,3),(3,8))):
        expected = evaluate_rates(coordinates(w,span)[None],flatten(estimated,a,b,ctx),ctx)[:,0].mean(1)
        estimated_control += (b-a)*post/n*expected
    wire_basis = [np.ascontiguousarray(q,dtype="<c8") for q in span]
    public_bits = stamp["emitted_wave_bits"]
    schedules = {}
    for name, interval in WINDOWS.items():
        codes, banks, ranks, rates = [],[],[],[]
        for a,b in interval:
            h = flatten(estimated,a,b,ctx)
            w,r = make_bank(h,ctx,span,reference,on_air,name=="split_rank2")
            words = compact_coefficients(w,span).astype("<c8")
            basis_wave = physical_wave(words,wire_basis,cap)
            previous.check_waves(basis_wave,r,ctx)
            assert (energy(basis_wave).sum(axis=1)<=cap+8e-8).all()
            arrived_coordinates = np.stack([coordinates(w,span) for w in basis_wave])
            rates.append(evaluate_rates(arrived_coordinates,h,ctx))
            codes.append(words)
            ranks.append(r)
            banks.append(basis_wave)
        weight = np.asarray([(b-a)*post/n for a,b in interval])
        chosen = select_forecast(rates,banks,known_start,weight,estimated_control,ctx.weak,cap)
        schedules[name] = (codes,banks,ranks,weight,chosen)

    # Everything from this point is scoring or the separately labeled same-bank diagnostic.
    data = np.moveaxis(scene.data,-1,1)
    noise = phy.receiver_noise(seed,frame)
    rank2 = np.full((len(ctx.blocks),phy.USERS),2,np.uint8)
    initial = timing.slot_rates(data[:wait],noise[:wait],ctx,reference,rank2)
    np.testing.assert_array_equal(initial,stamp["slots"][:wait])
    proven = [timing.slot_rates(data[a:b],noise[a:b],ctx,w,r)
              for (w,r),(a,b) in zip(incumbent,((2,3),(3,8)))]
    np.testing.assert_allclose(np.concatenate(proven),stamp["slots"][wait:],rtol=0,atol=3e-11)
    prefix = (initial*first_weight[:,None]).sum(axis=0)
    base = np.asarray(stamp["net"])
    score = dict(matched=stamp["net"],wide=controls["dense_replan"]["net"],
                 true_designed=bound["scores"]["historical_two_segments_matched_floor"])
    ledger = {}
    bands = np.arange(len(ctx.blocks))
    peer = np.arange(phy.USERS)!=ctx.weak
    for name,(words,bank,rank,weight,causal) in schedules.items():
        interval = WINDOWS[name]
        measured = [previous.realized_library(data[a:b],noise[a:b],physical.receiver_context(ctx),w,r)
                    for (a,b),w,r in zip(interval,bank,rank)]
        exact, _ = select_segments(measured,bank,prefix,weight,base,ctx.weak,cap)
        for version,index in (("causal",causal),("same_bank_truth",exact)):
            key = f"{name}_{version}"
            result = base.copy()
            payload = None
            energy_used = None
            if index is not None:
                stay = [b-a for a,b in interval]
                packed = np.repeat([x[p,bands] for x,p in zip(words,index)],stay,axis=0)
                tags = np.repeat([r[p,bands] for r,p in zip(rank,index)],stay,axis=0)
                applied,tags,bits = transport(wire_basis,packed,tags,public_bits,cap)
                previous.check_waves(applied,tags,ctx)
                power = energy(applied).sum(axis=1)
                assert (power<=cap+8e-8).all()
                delivered = [timing.slot_rates(data[t:t+1],noise[t:t+1],ctx,w,r)[0]
                             for t,w,r in zip(range(wait,n),applied,tags)]
                result = prefix+post/n*np.asarray(delivered).sum(axis=0)
                payload = bits
                energy_used = power.tolist()
                if version=="same_bank_truth":
                    assert (result[peer]>=.9*base[peer]-4e-7).all()
                    assert result.mean()>=base.mean()-.02-4e-7
                    if result[ctx.weak]<base[ctx.weak]:
                        result,payload,energy_used = base.copy(),None,None
            score[key] = result.tolist()
            ledger[key] = dict(bits=payload,power=energy_used,control_fallback=payload is None)
    row = dict(seed=seed,group=group,risk=risk,weak=ctx.weak,scores=score,resources=ledger,cap=cap.tolist(),
               purchase=dict(pilot=stamp["pilot"],feedback=stamp["response_bits"],basis=stamp["basis_bits"],
                             fronthaul=public_bits))
    if output is not None:
        write_json(output,row)
    return row


def collect(upstream,workers):
    headroom.read_rows()
    DATA.mkdir(exist_ok=True)
    proof = identity()
    receipt = DATA/"receipt.json"
    if receipt.exists() and read_json(receipt)!=proof:
        raise ValueError("The supplied cases do not match the saved causal trial.")
    write_json(receipt,proof)
    cases = roster()
    pending = [x for x in cases if not x[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers,initializer=experiment.init,initargs=(upstream,)) as pool:
            for i,result in enumerate(pool.map(trial,pending),1):
                if i==1 or i%16==0 or i==len(pending):
                    print(i,len(pending),result["seed"],round(perf_counter()-start,1),flush=True)
    write_json(DATA/"manifest.json",{p.name:file_hash(p) for *_,p in cases})


def read_rows():
    assert read_json(DATA/"receipt.json")==identity()
    checks = read_json(DATA/"manifest.json")
    data = []
    for seed,group,_,_,p in roster():
        assert checks[p.name]==file_hash(p)
        row = read_json(p)
        assert (row["seed"],row["group"])==(seed,group)
        data.append(row)
    return data


def evaluate():
    rows = read_rows()
    gates = experiment.check_lock()["threshold"]
    result = {}
    for geo in ("regular","shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for mode,panel in (("all",group),("high",[r for r in group if r["risk"]>=gates[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]),8000,3161802)
            options = {k:np.asarray([r["scores"][k] for r in panel]) for k in panel[0]["scores"]}
            peers = np.arange(phy.USERS)[None]!=weak[:,None]
            outcome = {}
            for name,values in options.items():
                if name in ("matched","wide","true_designed"):
                    continue
                refs = ("matched","wide","fixed_causal","split_rank2_causal","true_designed")
                scores = {k:physical.design.compare(values,options[k],weak,draws) for k in refs if k!=name}
                misses = {k:int((((values<.9*options[k]-1e-8)&peers).any(1)).sum()) for k in refs if k!=name}
                moved = sum(not r["resources"][name]["control_fallback"] for r in panel)
                outcome[name] = dict(pairs=scores,peer_misses=misses,selected=moved)
                if name in ("fixed_causal","split_causal","split_rank2_causal","split_same_bank_truth"):
                    print(geo,mode,name,
                          {k:round(scores[k]["relative"]["value"]*100,2) for k in ("matched","wide","true_designed")},
                          moved,flush=True)
            result[geo][mode] = dict(n=len(panel),output=outcome)
    write_json(ROOT/"results.json",dict(source=identity(),manifest=file_hash(DATA/"manifest.json"),results=result))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("smoke","collect","evaluate"))
    p.add_argument("--upstream",type=Path)
    p.add_argument("--workers",type=int,default=6)
    a = p.parse_args()
    if a.action=="smoke":
        experiment.init(a.upstream)
        for seed,group,base,old,_ in roster()[::64]:
            trial((seed,group,base,old,None))
        print("Both geometries pass real input timing, exact original control and coefficient byte accounting.",flush=True)
    elif a.action=="collect":
        collect(a.upstream,a.workers)
    else:
        evaluate()

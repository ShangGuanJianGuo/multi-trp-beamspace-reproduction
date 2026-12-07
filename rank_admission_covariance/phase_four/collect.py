"""Paired simulation for the archived-channel and bounded-sounding study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_three"))
import run_study as old
from collect_study_data import load_upstream
from collect_candidates import file_hash, read_json, write_json
from limited_precoding import full_forecasts, phy, prepare, projected_nominal
from spatial_policy import MODES, PROBES, WEIGHTS, beam_bank, decisions, decode_forecast, pilot_report, request_modes, update_forecast

CONTRACT = ROOT / "protocol.json"
LOCK = ROOT / "lock.json"
STATE = None


def identity():
    _, _, frame = old.contracts()
    frozen = read_json(old.FIT)
    old.verify_fit(frame, frozen)
    return {p.name:file_hash(p) for p in (CONTRACT, Path(__file__), ROOT/"spatial_policy.py", old.FIT)}


def initialize(reference, split):
    global STATE
    _, _, frame = old.contracts()
    upstream, recovery = load_upstream(reference, frame)
    shifts = read_json(CONTRACT)["conditions"].get(split, {})
    STATE = ({**frame, "geometry":{**frame["geometry"], **shifts}}, upstream, recovery, read_json(old.FIT))


def realized(data, noise, context, beams, ranks):
    # On-wire float32 then renormalization to the allocated powers, matching the frozen baseline.
    quota = (abs(beams)**2).sum(axis=-2)
    beam = phy.model.power_project(beams.astype(np.complex64).astype(complex), quota)
    rb = np.arange(48)//8
    fields = phy.beam_fields(phy.flat_channel(data), beam[rb])
    noise = noise * phy.ACTIVE[ranks[rb]][None, :, None, None, :]
    noise = noise.reshape(8,48,4,2,4,2).swapaxes(-3,-2)
    own, interference = phy.desired_and_interference(fields)
    filters = phy.estimate_combiners(fields+noise, phy.model.PATTERNS[ranks[rb]], 2)
    raw = phy.fixed_receiver_rate(own, interference, filters)
    active = raw * context.availability[np.arange(48), ranks[rb]][None,:,None]
    fixed = raw * context.availability[:, -1][None,:,None]
    return np.stack((fixed,active,raw))


def one(job):
    seed, layout, path = job
    frame, upstream, recovery, lock = STATE
    ctx, inputs = prepare(seed, layout, frame, upstream, recovery, include_data=True)
    nominal, features, b = full_forecasts(ctx)
    panel = dict(nominal=nominal[None],features=features[None],weak=np.array([ctx.weak]),
                 projected=projected_nominal(ctx,b[:,-1])[None])
    acts,_ = old.saved_actions(panel, lock, "budget")
    band = np.arange(6)
    noise = phy.receiver_noise(seed,frame)
    data = np.moveaxis(inputs.rays.data,-1,1)
    scores, ranks, requests, timings = {}, {}, {}, {}
    for name in ("full_mean","full_physical","calibrated_calibrated"):
        a = acts[name][0]
        scores[name] = realized(data,noise,ctx,b[band,a],a).mean(axis=(1,2)).tolist()
        ranks[name] = a.tolist()
    start = perf_counter()
    base,basis,gain,residual,phase = decode_forecast(ctx, inputs.history, frame["observations"]["csi_scale"])
    timings["all_forecasts_ms"] = (perf_counter()-start)*1000
    orders = request_modes(ctx,gain,residual)
    rng = np.random.default_rng(np.random.SeedSequence([seed,977]))
    pilot_noise = phy.circular_noise(rng,(6,4,4,4,2,2),.25)
    for mode in PROBES:
        items = orders[mode]
        reports = [None if item is None else pilot_report(
            inputs.rays.acquisition,basis,ctx.blocks[g],item,pilot_noise[(g,*item)])
            for g,item in enumerate(items)]
        base[mode] = update_forecast(base["forecast"],basis,gain,phase,ctx.blocks,items,reports)
        requests[mode] = items
    fallback = {}
    for mode in MODES:
        start = perf_counter()
        beams, power = beam_bank(base[mode],ctx)
        choices, equal_power = decisions(base[mode],ctx,beams)
        timings[mode+"_batch_decisions_ms"] = (perf_counter()-start)*1000
        np.testing.assert_allclose((abs(beams)**2).sum(-2),np.broadcast_to(power, (6,*power.shape)), atol=1e-9)
        plans = list(enumerate(choices))
        if mode not in PROBES:
            plans.extend((k+len(WEIGHTS),a) for k,a in enumerate(equal_power))
        for k, a in plans:
            key = f"{mode}_{k}"
            actual = realized(data,noise,ctx,beams[band,a],a%16)
            if mode == "forecast":
                fallback[k] = actual[:,0].copy()
            if mode in PROBES:
                # Send the already computed no-probe action during feedback delay.
                actual[:,0] = fallback[k]
                for block,item in zip(ctx.blocks,orders[mode],strict=True):
                    if item is not None:
                        for rb in block[[1,6]]:
                            actual[:2,0,rb] -= 4/168 * actual[2,0,rb]
            scores[key] = actual.mean(axis=(1,2)).tolist()
            ranks[key] = a.tolist()
    risk = float(nominal[band,acts["full_mean"][0],ctx.weak].mean())
    write_json(path,dict(seed=seed,layout=layout,weak=ctx.weak,scores=scores,actions=ranks,
                         risk=risk,requests=requests,timings=timings,ledger=ctx.resource_ledger))
    return seed


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=("development","regular","shift"),required=True)
    parser.add_argument("--upstream",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    ids=identity()
    if args.split != "development":
        lock=read_json(LOCK)
        assert lock["identity"]==ids and lock["analysis_sha256"]==file_hash(ROOT/"evaluate.py")
        ids["lock_sha256"]=file_hash(LOCK)
    folder=ROOT/args.split
    folder.mkdir(exist_ok=True)
    receipt=folder/"receipt.json"
    if receipt.exists() and read_json(receipt)!=ids:
        raise RuntimeError("This bank belongs to a different implementation.")
    write_json(receipt,ids)
    specs=[(seed,layout,folder/f"{seed}.json") for layout,(start,end) in read_json(CONTRACT)[args.split].items()
           for seed in range(start,end)]
    jobs=[row for row in specs if not row[-1].exists()]
    start=perf_counter()
    with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(args.upstream,args.split)) as pool:
        for n,seed in enumerate(pool.map(one,jobs),1):
            if n==1 or n%24==0 or n==len(jobs):
                print(args.split,n,len(jobs),seed,round(perf_counter()-start,1),flush=True)
    write_json(folder/"manifest.json",{p.name:file_hash(p) for _,_,p in specs})


if __name__=="__main__":
    main()

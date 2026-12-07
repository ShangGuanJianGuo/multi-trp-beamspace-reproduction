"""Physical desired/cross information ablation under matched TRP energy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"phase_six"))
import subband_study as previous
import experiment as exp
from coordination import RB_SAMPLES, design_samples, gradient_and_rates, phy, role_mask
from evaluate import compare, summarize, tail
from hybrid_precoding import alternatives, energy, rates_and_gradient, project
from study import decode_forecast, file_hash, read_json, realized, write_json

PROTOCOL = ROOT/"protocol.json"
DIRECT = "desired"
LEAKAGE = "cross"
LOCAL = "weak_cross"
FULL = "both"
CURRENT = "observed"
MECHANISMS = (CURRENT, DIRECT, LEAKAGE, LOCAL, FULL)


def identity():
    return dict(parent=previous.identity(), five_lock=file_hash(exp.LOCK), protocol=file_hash(PROTOCOL),
                main=file_hash(Path(__file__)), solver=file_hash(ROOT/"hybrid_precoding.py"))


def roster():
    spec = read_json(PROTOCOL)["development"]
    return [(seed,group,ROOT/"development"/f"{seed}.json")
            for group,span in spec.items() for seed in range(*span)]


def controls(channel, alternate, context, protocol):
    waves, ranks, estimates, risk = previous.causal_waves(channel, alternate, context)
    candidates = previous.mode_sets(ranks[:,0])["rank12"]
    power = energy(waves)
    band = np.arange(len(context.blocks))
    rule = protocol["minimum_other_rate_fraction"], -protocol["target"]["mean_ci_lower"]
    selections = {}
    for name, match in (("rank12",None),("rank12_equal_energy",power)):
        choice,_ = previous.select(estimates,context.weak,candidates,*rule,match)
        selections[name] = (waves[choice,band],ranks[choice,band],choice.tolist())
    return waves[0], ranks[0], risk, selections


def field_models(predicted, truth, weak):
    weak_only = predicted.copy()
    weak_only[...,2*weak:2*weak+2,:] = truth[...,2*weak:2*weak+2,:]
    return {CURRENT:(predicted,predicted), DIRECT:(truth,predicted), LEAKAGE:(predicted,truth),
            LOCAL:(predicted,weak_only), FULL:(truth,truth)}


def matched_truth(data, bands):
    sampled = data[[0,-1]][:,bands[:,RB_SAMPLES]]
    arranged = sampled.swapaxes(0,1).reshape(len(bands),-1,*data.shape[-4:])
    return phy.flat_channel(arranged)


def choose(values, power, indices, ctx, spec):
    fraction = spec["minimum_other_rate_fraction"]
    loss = -spec["target"]["mean_ci_lower"]
    answer, solved = previous.select(values,ctx.weak,np.asarray(indices),fraction,loss,power)
    return answer, solved


def observed_library(prior, reserve, ref, ctx, spec):
    waves = [ref, *alternatives(prior,prior,reserve,ref,ctx.online.roles,role_mask(ctx),ctx.weak)]
    model = np.stack([rates_and_gradient(prior,prior,reserve,w,ctx.weak,2.)[1] for w in waves])
    selected,status = choose(model,energy(np.stack(waves)),range(len(waves)),ctx,spec)
    return waves, model, selected, status


def job(item):
    seed, group, output = item
    cfg,(ctx,inp) = exp.eval_context(seed,group)
    spec = read_json(PROTOCOL)
    recovered = decode_forecast(ctx,inp.history,cfg["observations"]["csi_scale"])[0]
    chan, alt = recovered["selective"], recovered["rotate"]
    ref, rank, risk, compare_rank = controls(chan,alt,ctx,spec)
    prior, reserved = design_samples(chan,ctx,alt)
    waves, present_model, present_choice, present_status = observed_library(prior,reserved,ref,ctx,spec)
    observed = list(range(len(waves)))
    scopes = {CURRENT:observed[1:]}

    data = np.moveaxis(inp.rays.data,-1,1)
    noise = phy.receiver_noise(seed,cfg)
    actual = matched_truth(data,ctx.blocks)
    treatments = field_models(prior,actual,ctx.weak)
    allowed = role_mask(ctx)
    for name in MECHANISMS[1:]:
        own, other = treatments[name]
        start = len(waves)
        waves.extend(alternatives(own,other,reserved,ref,ctx.online.roles,allowed,ctx.weak))
        scopes[name] = list(range(start,len(waves)))
    bank = np.stack(waves)
    bands = np.arange(len(ctx.blocks))
    ranks = np.broadcast_to(rank,(len(bank),*rank.shape))
    previous.check_waves(bank,ranks,ctx)
    budget = energy(bank)
    assert (budget.sum(axis=1) <= budget[0].sum(axis=0)+2e-8).all()
    scores = previous.realized_library(data,noise,ctx,bank,ranks)
    result = {"incumbent":scores[0].mean(axis=0), "causal":scores[present_choice,bands].mean(axis=0)}
    selections = {"causal":present_choice.tolist()}
    solved = {"causal":present_status}

    for name,(wave,shape,decision) in compare_rank.items():
        result[name] = previous.realized_library(data,noise,ctx,wave[None],shape[None])[0].mean(axis=0)
        if name.endswith("energy"):
            assert (energy(wave).sum(0) <= budget[0].sum(0) + 8e-7).all()
        selections[name] = decision

    modeled = {CURRENT:present_model}
    for name in MECHANISMS[1:]:
        own, other = treatments[name]
        model = np.stack([rates_and_gradient(own,other,reserved,bank[i],ctx.weak,2.)[1]
                          for i in observed])
        modeled[name] = model
        pick, status = choose(model,budget[observed],range(len(observed)),ctx,spec)
        selected = np.asarray(observed)[pick]
        name_in = f"select_{name}"
        result[name_in] = scores[selected,bands].mean(axis=0)
        selections[name_in] = selected.tolist()
        solved[name_in] = status
    for name in MECHANISMS:
        union = sorted(set(observed + scopes[name]))
        if name==FULL:
            union = list(range(len(bank)))
        selected,status = choose(scores,budget,union,ctx,spec)
        tag = f"design_{name}"
        result[tag] = scores[selected,bands].mean(axis=0)
        selections[tag] = selected.tolist()
        solved[tag] = status
    record = dict(seed=seed,group=group,weak=ctx.weak,risk=risk,
                  scores={k:v.tolist() for k,v in result.items()},actions=selections,complete=solved,
                  wave_energy=budget.tolist(),wave_scores=scores.tolist(),
                  modeled={k:v.tolist() for k,v in modeled.items()},scopes=scopes)
    if output is not None:
        write_json(output,record)
    return record


def evaluate_group(rows, spec):
    weak = np.asarray([r["weak"] for r in rows])
    draws = exp.old.bootstrap_indices(np.asarray([r["group"] for r in rows]),8000,1344002)
    rate = {k:np.asarray([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    metrics = {k:{**summarize(y,weak), "worst_user_tail":float(tail(y.min(axis=1)))} for k,y in rate.items()}
    names = ("incumbent","rank12","rank12_equal_energy","causal","design_observed")
    pairs = {ref:{k:compare(y,rate[ref],weak,draws) for k,y in rate.items() if k!=ref} for ref in names}
    non_target = weak[:,None] != np.arange(phy.USERS)
    bad = {}
    for name in ("rank12","rank12_equal_energy","causal"):
        fail = (rate[name] < spec["minimum_other_rate_fraction"]*rate["incumbent"]-1e-8) & non_target
        bad[name] = int(fail.any(axis=1).sum())
    req = spec["target"]
    def advance(pair):
        return (pair["relative"]["value"] >= req["relative_tail"]
                and pair["tail"]["value"] >= req["absolute_tail"]
                and pair["tail"]["ci95"][0] > 0
                and pair["mean"]["ci95"][0] >= req["mean_ci_lower"])
    gates={ref:{k:bool(advance(t)) for k,t in table.items()} for ref,table in pairs.items()}
    return dict(n=len(rows),metrics=metrics,pairs=pairs,rate_floor_violations=bad,gates=gates)


def collect(upstream, workers):
    exp.check_lock()
    directory = ROOT/"development"
    directory.mkdir(exist_ok=True)
    receipt = directory/"receipt.json"
    sign = identity()
    if receipt.exists() and read_json(receipt)!=sign:
        raise ValueError("Development receipt refers to a different configuration.")
    write_json(receipt,sign)
    planned = roster()
    pending = [s for s in planned if not s[-1].exists()]
    start = perf_counter()
    if pending:
        with ProcessPoolExecutor(workers,initializer=exp.init,initargs=(upstream,)) as pool:
            for i,value in enumerate(pool.map(job,pending),1):
                if i==1 or i%16==0 or i==len(pending):
                    print(i,len(pending),value["seed"],round(perf_counter()-start,1),flush=True)
    write_json(directory/"manifest.json",{p.name:file_hash(p) for _,_,p in planned})


def read_bank():
    directory = ROOT/"development"
    assert read_json(directory/"receipt.json")==identity()
    signs = read_json(directory/"manifest.json")
    assert set(signs)=={p.name for _,_,p in roster()}
    rows = []
    for seed,group,path in roster():
        assert signs[path.name]==file_hash(path)
        row = read_json(path)
        assert (row["seed"],row["group"])==(seed,group)
        rows.append(row)
    assert len({row["seed"] for row in rows})==len(rows)
    return rows


def evaluate():
    rows = read_bank()
    spec = read_json(PROTOCOL)
    risk = exp.check_lock()["threshold"]
    out = {}
    for name in ("regular","shift"):
        all_cases = [r for r in rows if r["group"].startswith(name)]
        out[name] = {}
        for subset, cases in (("all",all_cases),("high",[r for r in all_cases if r["risk"]>=risk[name]])):
            result = evaluate_group(cases,spec)
            out[name][subset] = result
            contrasts = result["pairs"]["design_observed"]
            print(name,subset,len(cases),
                  {k:round(100*v["relative"]["value"],2) for k,v in contrasts.items()},flush=True)
    write_json(ROOT/"development_results.json",dict(identity=identity(),results=out,
               manifest=file_hash(ROOT/"development/manifest.json")))


def checks(upstream):
    exp.init(upstream)
    frame,(context,inp) = exp.eval_context(1339981,"regular_uniform")
    forecast = decode_forecast(context,inp.history,frame["observations"]["csi_scale"])[0]
    ref = exp.schedule(context,forecast["selective"],forecast["rotate"])[0]["select_all"]
    current,available = design_samples(forecast["selective"],context,forecast["rotate"])
    ref_score, ref_gradient = gradient_and_rates(current,ref,available,context.weak,2.,True)
    value, gradient = rates_and_gradient(current,current,available,ref,context.weak,2.,True)
    np.testing.assert_allclose(value,ref_score,atol=1e-10,rtol=0)
    np.testing.assert_allclose(gradient,ref_gradient,atol=1e-9,rtol=0)
    _,up,recovery,_ = exp.STATE
    available_ctx, blind = exp.prepare(1339981,"uniform",frame,up,recovery,include_data=False)
    assert blind.rays.data is None
    only_arrived = decode_forecast(available_ctx,blind.history,frame["observations"]["csi_scale"])[0]
    before, prelog = design_samples(only_arrived["selective"],available_ctx,only_arrived["rotate"])
    spec = read_json(PROTOCOL)
    a = observed_library(current,available,ref,context,spec)
    b = observed_library(before,prelog,ref,available_ctx,spec)
    for x,y in zip(a,b):
        np.testing.assert_array_equal(x,y)
    data = np.moveaxis(inp.rays.data,-1,1)
    truth = matched_truth(data,context.blocks)
    rng = np.random.default_rng(21)
    direction = rng.normal(size=ref.shape)+1j*rng.normal(size=ref.shape)
    direction *= role_mask(context)
    direction /= np.linalg.norm(direction)
    def objective(w):
        return rates_and_gradient(current,truth,available,w,context.weak,2.)[0]
    _, mixed_gradient = rates_and_gradient(current,truth,available,ref,context.weak,2.,True)
    analytic = 2*(mixed_gradient.conj()*direction).real.sum(axis=(1,2,3))
    errors = []
    for step in (1e-4, 2e-5):
        fd = (objective(ref+direction*step)-objective(ref-direction*step))/(2*step)
        np.testing.assert_allclose(fd,analytic,atol=1e-7,rtol=1e-6)
        errors.append(float(abs(fd-analytic).max()))
    cross = role_mask(context) & (np.arange(phy.STREAMS)//2!=context.weak)
    checked = project(ref+5*direction,ref,cross)
    np.testing.assert_array_equal(checked[...,2*context.weak:2*context.weak+2],
                                  ref[...,2*context.weak:2*context.weak+2])
    assert energy(checked).max() <= 1+1e-10
    assert (energy(checked).sum(axis=0) <= energy(ref).sum(axis=0)+1e-10).all()
    score = job((1339981,"regular_uniform",None))
    assert score["scopes"]["observed"]==[1,2,3,4]
    assert len(score["wave_scores"])==21
    print("Matched old gradient, hybrid finite differences, no-future replay, frozen streams and energy guards.",
          "Mixed gradient errors",errors,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("smoke","collect","evaluate"))
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    if args.action=="smoke":
        checks(args.upstream)
    elif args.action=="collect":
        collect(args.upstream,args.workers)
    else:
        evaluate()

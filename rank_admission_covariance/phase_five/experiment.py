"""Freeze, run and verify the same-resource joint interference experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from coordination import (
    ALL_TWO, MODEL_NOISE, NUM_STREAMS, RB_SAMPLES, availability, common_projection, cross_null,
    design_samples, fit_beams, fixed_reference, gradient_and_rates, phy,
    predicted_ranking, role_mask, select_streams,
)
from study import decode_forecast, file_hash, load_upstream, old, prepare, read_json, realized, write_json
from evaluate import compare, summarize, tail

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"
LOCK = ROOT / "lock.json"
CONTROL = ("baseline", "prioritize", "power_two", "power_all", "uniform_joint")
TARGET = ("rate_two", "rate_four", "rate_all", "rate_all_wide", "cross_search", "joint_search",
          "joint_robust", "joint_tail", "select_cross", "select_all")
STATE = None


def init(reference):
    global STATE
    _, _, frame = old.contracts()
    STATE = frame, *load_upstream(reference, frame), read_json(PROTOCOL)["shift_geometry"]


def identity():
    phases = ROOT.parent
    return {str(p.relative_to(phases)).replace("\\", "/"): file_hash(p) for p in [
        PROTOCOL, Path(__file__).resolve(), ROOT / "coordination.py",
        phases / "phase_four" / "coherent" / "physics.py",
        phases / "phase_four" / "coherent" / "online.py",
        phases / "phase_four" / "spatial_policy.py",
        phases / "phase_four" / "collect.py",
        phases / "phase_one" / "protocol.json",
    ]}


def schedule(context, channel, alternate):
    """Causal policy search. No argument or global field contains data-time CSI."""
    ref = fixed_reference(channel, context)
    sam, dl = design_samples(channel, context)
    robust_sam, robust_dl = design_samples(channel, context, alternate)
    mask = role_mask(context)
    other = np.arange(NUM_STREAMS)//2 != context.weak
    cross = mask & other
    def solve(allowed, weight, robust=False, trust=.67, iterations=10):
        h, a = (robust_sam, robust_dl) if robust else (sam, dl)
        return fit_beams(h, a, ref, context, allowed, weight, iterations, trust)
    bank = {
        "baseline": ref,
        "prioritize": fixed_reference(channel, context, weight=4.0),
        "uniform_joint": solve(mask, 0., True),
        "joint_search": solve(mask, 2.0, iterations=12),
        "joint_robust": solve(mask, 2.0, True, iterations=12),
        "joint_tail": solve(mask, 4.0, True, trust=.8, iterations=16),
        "cross_search": solve(cross, 4.0, True, iterations=14),
    }
    for nm, scoring, n, strength, directional in (
        ("power_two", "power", 2, 10., True),
        ("power_all", "power", 6, 10., True),
        ("rate_two", "rate", 2, 10., True),
        ("rate_four", "rate", 4, 10., True),
        ("rate_all", "rate", 6, 10., True),
        ("rate_all_wide", "rate", 6, 10., False),
    ):
        bank[nm] = cross_null(channel, ref, context, scoring, n, strength, directional)
    banks = (("select_cross", ("baseline", "rate_two", "rate_four", "rate_all", "rate_all_wide", "cross_search")),
             ("select_all", ("baseline", "rate_all", "cross_search", "joint_search", "joint_robust", "joint_tail")))
    predicted = {}
    for nm, w in bank.items():
        _, predicted[nm] = gradient_and_rates(robust_sam, w, robust_dl, context.weak, 2., False)
    chosen = {}
    baseline = predicted["baseline"]
    for key, names in banks:
        value = np.stack([predicted[name] for name in names], axis=1)
        # Protect the operating point while changing actions only where useful.
        eligible = value.mean(-1) >= baseline.mean(-1)[:, None] - .04
        score = value.mean(-1) + 2*np.minimum(value[..., context.weak], 5) + .5*value.min(-1)
        index = np.where(eligible, score, -np.inf).argmax(axis=1)
        selected = np.stack([bank[names[k]][b] for b, k in enumerate(index)])
        bank[key] = selected
        chosen[key] = [names[i] for i in index]
    _, _, _, risk = predicted_ranking(channel, ref, context)
    return bank, chosen, risk


def eval_context(seed, group):
    frame, upstream, recoverer, shifted = STATE
    if group.startswith("shift"):
        frame = {**frame, "geometry": {**frame["geometry"], **shifted}}
    layout = group.split("_")[1]
    return frame, prepare(seed, layout, frame, upstream, recoverer, include_data=True)


def truth_candidate(data, ref, context):
    ref_shape = ref.shape
    # Two previously unavailable data instants and four frequency samples per band.
    f = data[[0, 7]][:, context.blocks[:, RB_SAMPLES]]
    use = f.transpose(1, 0, 2, 3, 4, 5, 6).reshape(ref_shape[0], -1, *f.shape[-4:])
    channel = phy.flat_channel(use)
    available = np.tile(availability(context)[:, RB_SAMPLES], (1, 2))
    allowed = role_mask(context) & (np.arange(NUM_STREAMS)//2 != context.weak)
    return fit_beams(channel, available, ref, context, allowed, 4., 20, .85, noise=1.)


def received_stats(data, beam, context):
    rb = np.arange(48)//8
    quota = (abs(beam)**2).sum(axis=-2)
    wire = phy.model.power_project(beam.astype(np.complex64).astype(complex), quota)
    fields = phy.beam_fields(phy.flat_channel(data), wire[rb])
    desired, interference = phy.desired_and_interference(fields)
    weak = context.weak
    wanted = desired[..., weak, :, :]
    cross = interference[..., weak, :, :]
    raw = phy.model.rates(wanted, cross, "linear_mmse")
    no_external = phy.model.rates(wanted, np.zeros_like(cross), "linear_mmse")
    prelog = context.availability[None, :, -1]
    return ((raw*prelog).mean(), (no_external*prelog).mean(),
            (np.abs(wanted)**2).sum(axis=(-2, -1)).mean(),
            np.trace(cross, axis1=-2, axis2=-1).real.mean())


def calculate(spec):
    seed, group, path, truth = spec
    frame, (context, inputs) = eval_context(seed, group)
    history = decode_forecast(context, inputs.history, frame["observations"]["csi_scale"])[0]
    start = perf_counter()
    waves, decisions, risk = schedule(context, history["selective"], history["rotate"])
    elapsed = perf_counter() - start
    data = np.moveaxis(inputs.rays.data, -1, 1)
    noise = phy.receiver_noise(seed, frame)
    if truth:
        waves["true_cross"] = truth_candidate(data, waves["baseline"], context)
    scores = {}
    mechanics = {}
    for name, w in waves.items():
        np.testing.assert_allclose(w, np.where(role_mask(context), w, 0), rtol=0, atol=1e-12)
        power = (abs(w)**2).sum(axis=(-1,-2))
        assert power.max() <= 1 + 2e-8
        if name.startswith(("power_", "rate_", "cross", "true_cross")) or name == "select_cross":
            own = slice(2*context.weak, 2*context.weak+2)
            np.testing.assert_allclose(w[..., own], waves["baseline"][..., own], atol=3e-12, rtol=0)
        scores[name] = realized(data, noise, context, w, np.full(len(w), ALL_TWO)).mean(axis=(1, 2)).tolist()
        mechanics[name] = [*received_stats(data, w, context), float(power.mean()), float(power.max())]
    row = dict(seed=seed, group=group, weak=context.weak, risk=risk, selections=decisions, scores=scores,
               mechanism=mechanics, elapsed_ms=elapsed*1000,
               cpi_bits=40*len(context.blocks)*int(context.online.accepted.sum()), ledger=context.resource_ledger)
    if path is not None:
        write_json(path, row)
    return row


def roster(split):
    return [(seed, name, ROOT / split / f"{seed}.json")
            for name, (lo, hi) in read_json(PROTOCOL)["split"][split].items()
            for seed in range(lo, hi)]


def check_lock():
    lock = read_json(LOCK)
    assert lock["sources"] == identity()
    assert lock["development_sha256"] == file_hash(ROOT / "development" / "manifest.json")
    return lock


def collect(split, reference, workers):
    receipt = {"sources": identity()}
    if split != "development":
        check_lock()
        receipt["lock_sha256"] = file_hash(LOCK)
    folder = ROOT / split
    folder.mkdir(exist_ok=True)
    binding = folder / "receipt.json"
    if binding.exists() and read_json(binding) != receipt:
        raise ValueError("The existing evidence was computed with a different study revision.")
    write_json(binding, receipt)
    specs = roster(split)
    pending = [(*r, split == "development") for r in specs if not r[-1].exists()]
    start = perf_counter()
    if pending:
        with ProcessPoolExecutor(workers, initializer=init, initargs=(reference,)) as pool:
            for i, result in enumerate(pool.map(calculate, pending), 1):
                if i == 1 or i % 32 == 0 or i == len(pending):
                    print(split, i, len(pending), result["seed"], round(perf_counter()-start, 1), flush=True)
    write_json(folder / "manifest.json", {p.name: file_hash(p) for _, _, p in specs})


def read_bank(split):
    specs = roster(split)
    folder = ROOT / split
    manifest = read_json(folder / "manifest.json")
    binding = read_json(folder / "receipt.json")
    assert set(manifest) == {p.name for _, _, p in specs}
    assert binding["sources"] == identity()
    if split != "development":
        assert binding["lock_sha256"] == file_hash(LOCK)
    rows = []
    for seed, group, path in specs:
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    return rows


def tables(rows, threshold, high_only, account=0):
    group = [r for r in rows if not high_only or r["risk"] >= threshold]
    scores = {key: np.asarray([r["scores"][key][account] for r in group]) for key in group[0]["scores"]}
    weak = np.asarray([r["weak"] for r in group])
    return group, scores, weak


def pick():
    rows = read_bank("development")
    groups = {geo: [r for r in rows if r["group"].startswith(geo)] for geo in ("regular","shift")}
    threshold = {g:float(np.median([r["risk"] for r in group])) for g,group in groups.items()}
    dev = {}
    for g, group in groups.items():
        dev[g] = {}
        for subset in ("all", "high"):
            _, s, weak = tables(group, threshold[g], subset=="high")
            dev[g][subset] = {key:summarize(v,weak) for key,v in s.items()}
    gates = read_json(PROTOCOL)["gates"]
    def quality(name, ref):
        if isinstance(ref, str):
            ref=[ref]*len(groups)
        gains=[]; budgets=[]
        for (geo, metrics), control in zip(dev.items(), ref, strict=True):
            gains.append(metrics["high"][name]["weak_tail"]/metrics["high"][control]["weak_tail"]-1)
            for subset in ("all","high"):
                m=metrics[subset]
                budgets.append(m[name]["mean"]-m[control]["mean"])
        passes=min(budgets)>=gates["mean_delta_ci_lower_min"]
        return passes, min(gains) if passes else min(budgets),min(budgets),min(gains)
    strong=max(CONTROL,key=lambda n:quality(n,"baseline"))
    main=max(TARGET,key=lambda n:quality(n,strong))
    pack=dict(sources=identity(),development_sha256=file_hash(ROOT/"development"/"manifest.json"),
              primary=main,strong=strong,threshold=threshold,development=dev,
              gain_index={m:quality(m,strong) for m in (*CONTROL,*TARGET)})
    if LOCK.exists() and read_json(LOCK)!=pack:
        raise ValueError("Selection already frozen.")
    write_json(LOCK,pack)
    print("Primary:",main,"control:",strong,"threshold:",threshold,flush=True)
    for g, x in dev.items():
        print(g,[(n,round(x["high"][n]["mean"],4),round(x["high"][n]["weak_tail"],4)) for n in x["high"]],flush=True)


def assess(pair, gates):
    return bool(pair["relative"]["value"] >= gates["tail_relative_min"]
                and pair["tail"]["value"] >= gates["tail_absolute_min"]
                and pair["tail"]["ci95"][0] > gates["tail_ci_lower_min"]
                and pair["mean"]["ci95"][0] >= gates["mean_delta_ci_lower_min"])


def evaluate(split):
    fitted=check_lock()
    rows=read_bank(split)
    gate=read_json(PROTOCOL)["gates"]
    main=fitted["primary"]; strong=fitted["strong"]; bundle={}
    for geo in ("regular","shift"):
        group=[r for r in rows if r["group"].startswith(geo)]
        bundle[geo]={}
        for subset in ("all","high"):
            rows_, scores, weak=tables(group,fitted["threshold"][geo],subset=="high")
            idx=old.bootstrap_indices(np.array([r["group"] for r in rows_]),8000,9927888)
            shown = list(dict.fromkeys(["baseline", strong, *scores]))
            pairs = {r:compare(scores[main],scores[r],weak,idx) for r in shown if r!=main}
            ablate={key:compare(scores[key],scores["baseline"],weak,idx) for key in scores if key!="baseline"}
            mechanism={key:np.mean([r["mechanism"][key] for r in rows_],axis=0).tolist() for key in scores}
            metrics={key:{**summarize(v,weak),"actual_worst_tail":float(tail(v.min(1)))} for key,v in scores.items()}
            result=dict(n=len(rows_),coverage=len(rows_)/len(group),metrics=metrics,pairs=pairs,ablate=ablate,
                        mechanisms=mechanism,pass_main={k:assess(pairs[k],gate) for k in set(("baseline",strong))})
            bundle[geo][subset]=result
            print(geo,subset,len(rows_),[(k,round(pairs[k]["mean"]["value"],4),
                                            round(pairs[k]["tail"]["value"],4),round(pairs[k]["relative"]["value"],4),
                                            result["pass_main"][k]) for k in result["pass_main"]],flush=True)
    write_json(ROOT/f"{split}_results.json",dict(split=split,lock_sha256=file_hash(LOCK),
                                             manifest_sha256=file_hash(ROOT/split/"manifest.json"),results=bundle))


def checks(reference):
    from coordination import fit_beams, MODEL_NOISE
    init(reference)
    frame,(ctx,inputs)=eval_context(1100000,"regular_uniform")
    forecasts=decode_forecast(ctx,inputs.history,frame["observations"]["csi_scale"])[0]
    h=forecasts["selective"]
    reference_wave=fixed_reference(h,ctx)
    sam, dl=design_samples(h,ctx)
    score, grad=gradient_and_rates(sam,reference_wave,dl,ctx.weak,2.)
    rng=np.random.default_rng(116737)
    pert=rng.normal(size=reference_wave.shape)+1j*rng.normal(size=reference_wave.shape)
    pert*=role_mask(ctx)
    plus=gradient_and_rates(sam,reference_wave+1e-6*pert,dl,ctx.weak,2.,False)[0]
    minus=gradient_and_rates(sam,reference_wave-1e-6*pert,dl,ctx.weak,2.,False)[0]
    num=(plus-minus)/2e-6
    expected=2*(np.conj(grad)*pert).real.sum(axis=(1,2,3))
    np.testing.assert_allclose(num,expected,atol=2e-7,rtol=1e-6)
    wave=fit_beams(sam,dl,reference_wave,ctx,role_mask(ctx),2.,10,.67)
    learned=gradient_and_rates(sam,wave,dl,ctx.weak,2.,False)[0]
    assert (learned>=score-1e-10).all()
    row=calculate((1100000,"regular_uniform",None, True))
    assert np.array([v for v in row["scores"].values()]).min()>=0
    print("gradient error", float(abs(num-expected).max()), "feasible methods", len(row["scores"]), "risk",row["risk"])


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("smoke","development","pick","confirmation","replication","evaluate"))
    cli.add_argument("--split",choices=("confirmation","replication"),default="confirmation")
    cli.add_argument("--upstream",type=Path)
    cli.add_argument("--workers",type=int,default=5)
    arg=cli.parse_args()
    if arg.action=="smoke":
        checks(arg.upstream)
    elif arg.action=="pick":
        pick()
    elif arg.action=="evaluate":
        evaluate(arg.split)
    else:
        collect(arg.action,arg.upstream,arg.workers)

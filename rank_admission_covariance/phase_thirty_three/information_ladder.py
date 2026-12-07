"""Controlled information replacements for the historical 24-mode generator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_thirty_one"))
import causal_segments as earlier
from coefficient_packet import compact_coefficients, physical_wave, transport
from hybrid_precoding import energy
from projected_csi import coordinates, projected_truth
from refresh_packet import past_phase
from segment_policy import select_segments
from study import file_hash, read_json, write_json

physical = earlier.physical
timing = earlier.timing
stagger = earlier.stagger
experiment = earlier.experiment
previous = earlier.previous
phy = earlier.phy
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
METHODS = ("arrived", "exact_at_0", "exact_at_2", "exact_future_centers", "exact_future_rb")


def identity():
    return dict(parent=earlier.identity(), manifest=file_hash(earlier.DATA / "manifest.json"),
                protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)))


def roster():
    return [(seed, group, matched, prior, DATA / prior.name)
            for seed, group, matched, _, prior in earlier.roster()]


def setup(item):
    """Regenerate one common scene and its original projected acquisition."""
    seed, group, source, prior, _ = item
    parent = read_json(prior)
    before = read_json(source)["scores"]
    target = before["eager_sensitivity"]
    settings = read_json(physical.PROTO)
    scope = settings["physical_scope"]
    frame, up = physical.frame_for(group)
    count, wait = scope["slots_per_interval"], scope["wait_slots"]
    assert (count, wait) == (8, 2)
    scene = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    archive = physical.closed_archive(scene, seed, frame, up)
    ctx = physical.reserve_context(frame, up, archive, settings)
    ref, _, bases, indices, risk = physical.planned_wave(archive, ctx, frame, (0., .375, 1.))
    cap = energy(ref).sum(0)
    assert (ctx.weak, risk) == (parent["weak"], parent["risk"])
    np.testing.assert_array_equal(cap, parent["cap"])
    modes = bases["sensitivity"]
    widths = (2 * ctx.online.roles.sum(axis=0)).astype(int)
    left = [x[..., :m] for x, m in zip(modes, widths)]
    right = [x[..., m:] for x, m in zip(modes, widths)]
    sample_0 = np.moveaxis(scene.acquisition, -1, 0)
    data = np.moveaxis(scene.data, -1, 1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 141951]))
    noisy = sample_0.astype(complex) + physical.circular_noise(rng, sample_0.shape, 1.)
    format = read_json(stagger.PROTOCOL)["packets"]
    messages = [stagger.packet(noisy, left, ctx, 0, wait, format["reference_bytes"], 0),
                stagger.packet(noisy, right, ctx, 0, wait, format["residual_bytes"],
                               len(indices["sensitivity"]) * 8)]
    assert sum(p.pilot_re for p in messages) == target["pilot"] <= 24
    assert sum(len(p.payload) * 8 for p in messages) == target["response_bits"] == 14656
    assert sum(p.basis_bits for p in messages) == target["basis_bits"] == 240
    assert all(p.delivered == wait for p in messages)
    scale = frame["observations"]["csi_scale"]
    zeros = np.zeros_like(noisy)
    mask = np.zeros_like(ctx.online.roles)
    t = tuple(range(count + 1))
    shapes = physical.forecast(archive, zeros, mask, scale, np.asarray(t) / count)["pencil"]
    first_times = (0, 1, 3, 4, 8)
    early_ref = physical.forecast(archive, zeros, mask, scale, np.asarray(first_times) / count)["pencil"]
    earliest = dict(zip(first_times, early_ref))
    estimated = project_reports(ctx, scale, archive, (left, right), messages, widths, wait, t[1:],
                                dict(zip(t, shapes)), sample_0.shape)
    incumbents = []
    for tick, plan in ((2, (3, 3)), (3, (4, 8))):
        prediction = project_reports(ctx, scale, archive, (left, right), messages, widths, tick,
                                     plan, earliest, sample_0.shape)
        incumbents.append(timing.solve(ctx, modes, ref, prediction))
    nre = scope["symbols_per_slot"] * scope["re_per_symbol"]
    post = 1 - scope["dmrs_per_rb_per_slot"] / nre
    prefix_weights = np.array([post - target["pilot"] / nre, post]) / count
    noise = phy.receiver_noise(seed, frame)
    r0 = np.full((len(ctx.blocks), phy.USERS), 2, np.uint8)
    startup = timing.slot_rates(data[:wait], noise[:wait], ctx, ref, r0)
    np.testing.assert_array_equal(startup, target["slots"][:wait])
    rerun = [timing.slot_rates(data[a:b], noise[a:b], ctx, w, rank)
             for (a, b), (w, rank) in zip(((2, 3), (3, 8)), incumbents)]
    np.testing.assert_allclose(np.concatenate(rerun), target["slots"][wait:], rtol=0, atol=3e-11)
    return SimpleNamespace(seed=seed, group=group, parent=parent, ctx=ctx, ref=ref, cap=cap, history=archive,
                           prior=shapes, scale=scale, modes=modes, halves=(left, right), widths=widths,
                           messages=messages, sampled=noisy, sample_0=sample_0, data=data, noise=noise,
                           estimated=estimated, incumbents=[w for w,_ in incumbents], post=post,
                           prefix_weights=prefix_weights, prefix=(startup*prefix_weights[:,None]).sum(0),
                           target=target, wide=before["dense_replan"]["net"], risk=risk)


def project_reports(ctx, scale, archive, halves, messages, widths, tick, future, known, shape):
    by_half = [stagger.forecast_part(ctx, scale, archive, known, q, p, tick, future, 8, shape)
               for q, p in zip(halves, messages)]
    return stagger.join(by_half, widths)


def band_centers(sample, modes, blocks):
    return [(sample[blocks, :, l] @ span[:,None,None]).mean(axis=1)
            for l, span in enumerate(modes)]


def forecast_anchor(c, point, exact_sample):
    times = np.r_[point, np.arange(1, 9)]
    prior = c.prior[times]
    lag = (times[1:] - times[0]) / 8
    modeled = []
    for modes in c.halves:
        projected = projected_truth(prior, c.ctx.blocks, modes)
        measured = band_centers(exact_sample, modes, c.ctx.blocks)
        phase = past_phase(c.history, modes, c.ctx.blocks, c.scale)
        modeled.append(timing.prior.innovation_model(projected, c.ctx, modes, measured, phase, lag))
    return stagger.join(modeled, c.widths)


def attribution(c):
    realized = projected_truth(c.data, c.ctx.blocks, c.modes)
    window_prediction = projected_truth(c.prior[1:], c.ctx.blocks, c.modes)
    for rb in c.ctx.blocks:
        delta = realized[:,rb].mean(1, keepdims=True) - window_prediction[:,rb].mean(1, keepdims=True)
        window_prediction[:,rb] += delta
    return {"arrived": c.estimated, "exact_at_0": forecast_anchor(c, 0, c.sample_0),
            "exact_at_2": forecast_anchor(c, 2, c.data[1]), "exact_future_centers": [window_prediction]*2,
            "exact_future_rb": [realized]*2}, realized


def cross_error(forecasts, realized, c):
    """Error in the weak user interference fields before noisy receive combining."""
    ref = coordinates(c.ref, c.modes)
    count = np.repeat(np.arange(len(c.ctx.blocks)), c.ctx.blocks.shape[1])
    ref = ref[count].reshape(len(count), -1, phy.STREAMS)
    cross = np.arange(phy.STREAMS) // 2 != c.ctx.weak
    y = (realized[:, :, c.ctx.weak].transpose(0, 1, 3, 2, 4)
         .reshape(len(realized),len(count),phy.RX,-1) @ ref)[2:, ..., cross]
    total = max(float(np.sum(abs(y)**2)),1e-30)
    errors = []
    for h in forecasts:
        g = (h[:, :, c.ctx.weak].transpose(0, 1, 3, 2, 4)
             .reshape(len(h), len(count), phy.RX,-1) @ ref)[2:, ..., cross]
        errors.append(float(np.sum(abs(g-y)**2)/total))
    return errors


def solve(c, estimate):
    ctx, modes, ref = c.ctx, c.modes, c.ref
    predicted_prefix = sum(weight * earlier.evaluate_rates(coordinates(ref,modes)[None],
                          earlier.flatten(estimate, i, i+1,ctx),ctx)[:,0].mean(1)
                           for i, weight in enumerate(c.prefix_weights))
    predicted_benchmark = predicted_prefix.copy()
    for (a,b), w in zip(((2,3),(3,8)),c.incumbents):
        local = earlier.evaluate_rates(coordinates(w,modes)[None],earlier.flatten(estimate,a,b,ctx),ctx)[:,0]
        predicted_benchmark += (b-a)*c.post/8 * local.mean(1)
    forecast = earlier.flatten(estimate,2,8,ctx)
    waves, ranks = earlier.make_bank(forecast,ctx,modes,ref,c.incumbents,False)
    compact = compact_coefficients(waves,modes).astype("<c8")
    wire = [np.ascontiguousarray(q,dtype="<c8") for q in modes]
    actual_waves = physical_wave(compact,wire,c.cap)
    previous.check_waves(actual_waves,ranks,ctx)
    shape = np.stack([coordinates(w,modes) for w in actual_waves])
    predicted = earlier.evaluate_rates(shape,forecast,ctx)
    fraction = [6*c.post/8]
    indices = earlier.select_forecast([predicted],[actual_waves],predicted_prefix,fraction,predicted_benchmark,
                                      ctx.weak,c.cap)
    raw = previous.realized_library(c.data[2:],c.noise[2:],physical.receiver_context(ctx),actual_waves,ranks)
    target = np.asarray(c.target["net"])
    exact, _ = select_segments([raw],[actual_waves],c.prefix,fraction,target,ctx.weak,c.cap)
    result = {}
    station = np.arange(len(ctx.blocks))
    peer = np.arange(phy.USERS)!=ctx.weak
    for key, pick in (("predicted", indices), ("same_bank_truth", exact)):
        y,payload = target.copy(),None
        if pick is not None:
            ix = pick[0]
            coeff = np.repeat(compact[ix,station][None],6,axis=0)
            r = np.repeat(ranks[ix,station][None],6,axis=0)
            emitted, rank, payload = transport(wire,coeff,r,c.target["emitted_wave_bits"],c.cap)
            previous.check_waves(emitted,rank,ctx)
            assert (energy(emitted).sum(axis=1)<=c.cap + 8e-8).all()
            measured = [timing.slot_rates(c.data[t:t+1],c.noise[t:t+1],ctx,w,r)[0]
                        for t,w,r in zip(range(2,8),emitted,rank)]
            y = c.prefix + c.post/8*np.asarray(measured).sum(0)
            if key == "same_bank_truth":
                assert (y[peer]>=.9*target[peer]-4e-7).all()
                assert y.mean()>=target.mean()-.02-4e-7
                if y[ctx.weak] < target[ctx.weak]:
                    y,payload = target.copy(),None
        result[key] = dict(rate=y.tolist(),fronthaul=payload,fallback=payload is None)
    return result


def trial(item):
    c = setup(item)
    data, actual = attribution(c)
    curves = {k:solve(c,m) for k,m in data.items()}
    errors = {k:cross_error(m,actual,c) for k,m in data.items()}
    replay = max(float(np.max(np.abs(np.asarray(curves["arrived"][kind]["rate"])-c.parent["scores"][label])))
                 for kind,label in (("predicted","fixed_causal"),("same_bank_truth","fixed_same_bank_truth")))
    # Index and cast reproduce the previous method. Any time-limit variation is kept visible.
    row = dict(seed=c.seed,group=c.group,weak=c.ctx.weak,risk=c.risk,curves=curves,errors=errors,
        target=c.target["net"],wide=c.wide,baseline_replay_max_delta=replay,cap=c.cap.tolist(),
        budget=dict(pilot=c.target["pilot"],feedback=c.target["response_bits"],basis=c.target["basis_bits"],
                    fronthaul=c.target["emitted_wave_bits"]))
    if item[-1] is not None:
        write_json(item[-1],row)
    return row


def collect(upstream, workers):
    earlier.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA/"receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt)!=proof:
        raise ValueError("The information ladder is not the one reserved for these outputs.")
    write_json(receipt,proof)
    items = roster()
    pending = [x for x in items if not x[-1].exists()]
    if pending:
        now = perf_counter()
        with ProcessPoolExecutor(workers,initializer=experiment.init,initargs=(upstream,)) as task:
            for i,r in enumerate(task.map(trial,pending),1):
                if i==1 or i%16==0 or i==len(pending):
                    print(i,len(pending),r["seed"],round(perf_counter()-now,1),flush=True)
    write_json(DATA/"manifest.json",{p.name:file_hash(p) for *_,p in items})


def read_rows():
    assert read_json(DATA/"receipt.json")==identity()
    hashes = read_json(DATA/"manifest.json")
    rows = []
    for seed,group,_,_,p in roster():
        assert file_hash(p)==hashes[p.name]
        r = read_json(p)
        assert (r["seed"],r["group"])==(seed,group)
        rows.append(r)
    return rows


def evaluate():
    rows = read_rows()
    cut = experiment.check_lock()["threshold"]
    result = {}
    for geo in ("regular","shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for name,panel in (("all",group),("high",[r for r in group if r["risk"]>=cut[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]),8000,3328093)
            peer = np.arange(phy.USERS)[None]!=weak[:,None]
            series = {x:np.asarray([r[x] for r in panel]) for x in ("target","wide")}
            for m in METHODS:
                for arm in ("predicted","same_bank_truth"):
                    series[f"{m}_{arm}"] = np.asarray([r["curves"][m][arm]["rate"] for r in panel])
            output = {}
            details = {}
            for i,m in enumerate(METHODS):
                before = METHODS[max(i-1,0)]
                for version in ("predicted","same_bank_truth"):
                    label = f"{m}_{version}"
                    refs = ("target","wide",f"{before}_{version}","arrived_same_bank_truth")
                    pairs = {x:physical.design.compare(series[label],series[x],weak,draws) for x in refs if x!=label}
                    miss = {x:int((((series[label]<.9*series[x]-1e-8)&peer).any(1)).sum()) for x in pairs}
                    output[label] = dict(pairs=pairs,peer_misses=miss)
                    if version=="same_bank_truth":
                        print(geo,name,m,{k:round(v["relative"]["value"]*100,2) for k,v in pairs.items()},flush=True)
                err = np.asarray([r["errors"][m] for r in panel])
                details[m] = err.mean(0).tolist()
            result[geo][name] = dict(n=len(panel),output=output,mean_cross_nmse=details)
    replay = np.asarray([r["baseline_replay_max_delta"] for r in rows])
    write_json(ROOT/"results.json",dict(source=identity(),manifest=file_hash(DATA/"manifest.json"),
        baseline_replay=dict(max=float(replay.max()),same=int((replay<1e-8).sum())),results=result))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("smoke","collect","evaluate"))
    p.add_argument("--upstream",type=Path)
    p.add_argument("--workers",type=int,default=6)
    a = p.parse_args()
    if a.action=="smoke":
        experiment.init(a.upstream)
        for item in roster()[::64]:
            r = trial((*item[:-1],None))
            print(r["seed"],r["baseline_replay_max_delta"],r["errors"]["exact_future_rb"],flush=True)
        print("Both geometries pass the complete received and counterfactual information ladder.",flush=True)
    elif a.action=="collect":
        collect(a.upstream,a.workers)
    else:
        evaluate()

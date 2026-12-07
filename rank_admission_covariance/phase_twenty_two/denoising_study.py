"""Denoise already delivered wideband mode coefficients using history only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_twenty_one"))
import staggered_study as staggered
from hybrid_precoding import energy
from projected_csi import forecast_response
from study import file_hash, read_json, write_json

timing = staggered.timing
physical = timing.physical
phy = timing.phy
previous = timing.previous
experiment = timing.experiment
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
ESTIMATORS = ("direct", "isotropic", "directional")


def identity():
    return dict(staggered=staggered.identity(), manifest=file_hash(staggered.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL))


def roster():
    clock = {seed: path for seed, _, _, path in timing.roster()}
    return [(seed, group, clock[seed], last, DATA / last.name) for seed, group, _, last in staggered.roster()]


def step_sizes(packet, basis, bands):
    """Read the little-endian per-link quantizer steps already on the wire."""
    potential = np.zeros((phy.USERS, phy.TRPS))
    offset = 0
    for ue, l in np.ndindex(potential.shape):
        modes = basis[l].shape[-1]
        components = phy.RX * modes * bands
        if packet.dense:
            size = len(packet.payload) // potential.size
            potential[ue, l] = float(np.frombuffer(packet.payload[offset:offset + 2], dtype="<f2")[0])
        else:
            size = 2 + (12 * components) // 8
            if modes:
                potential[ue, l] = float(np.frombuffer(packet.payload[offset:offset + 2], dtype="<f2")[0])
        offset += size
    assert offset <= len(packet.payload)
    return potential


def shrink(matrix, noise_variance, dimension):
    """Use the energy above the known white noise level in this subspace."""
    measured_energy = (abs(matrix) ** 2).sum(axis=-1, keepdims=True)
    weight = np.maximum(1 - dimension * noise_variance / np.maximum(measured_energy, 1e-30), 0)
    return matrix * weight


def filter_reports(history, expected, span, decoded, ctx, scale, observation):
    past = np.moveaxis(history, -1, 1) / scale
    groups, width = ctx.blocks.shape
    qstep = step_sizes(observation, span, groups)
    iso = [value.copy() for value in decoded]
    directional = [value.copy() for value in decoded]
    dimensions = []
    for l, q in enumerate(span):
        modes = q.shape[-1]
        if not modes:
            continue
        historical_link = past[:, :, :, l]
        reference_link = expected[:, :, l]
        archive = (historical_link[:, ctx.blocks] @ q[None, :, None, None]).mean(axis=2)
        reference = (reference_link[ctx.blocks] @ q[:, None, None]).mean(axis=1)
        size = groups * modes
        for u in range(phy.USERS):
            cloud = archive[:, :, u].transpose(0, 2, 1, 3).reshape(-1, size)
            _, sigma, vectors = np.linalg.svd(cloud, full_matrices=False)
            noise = 1 / width
            observed_variance = noise + qstep[u, l] ** 2 / (6 * width if observation.dense else 6)
            edge = np.sqrt(noise) * (np.sqrt(size) + np.sqrt(len(cloud)))
            tracked = vectors[sigma > edge]
            dimensions.append(int(len(tracked)))
            center = reference[:, u].transpose(1, 0, 2).reshape(phy.RX, size)
            current = decoded[l][:, u].transpose(1, 0, 2).reshape(phy.RX, size)
            delta = current - center
            along = (delta @ tracked.conj().T) @ tracked
            remainder = delta - along
            generic = center + shrink(delta, observed_variance, size)
            model = center + along + shrink(remainder, observed_variance, size - len(tracked))
            iso[l][:, u] = generic.reshape(phy.RX, groups, modes).transpose(1, 0, 2)
            directional[l][:, u] = model.reshape(phy.RX, groups, modes).transpose(1, 0, 2)
    return dict(direct=decoded, isotropic=iso, directional=directional), dimensions


def errors(estimates, truth):
    issue = np.zeros(phy.USERS)
    target = np.zeros(phy.USERS)
    for estimate, value in zip(estimates, truth):
        issue += (abs(estimate - value) ** 2).sum(axis=(0, 2, 3))
        target += (abs(value) ** 2).sum(axis=(0, 2, 3))
    return (issue / np.maximum(target, 1e-20)).tolist()


def trial(item):
    seed, group, timed_file, staged_file, output = item
    timed = read_json(timed_file)
    staged = read_json(staged_file)
    source = read_json(physical.PROTO)
    scope = source["physical_scope"]
    frame, up = physical.frame_for(group)
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, source)
    wait = scope["wait_slots"]
    times = np.asarray(((wait + 1) / scope["slots_per_interval"], 1.))
    scale = frame["observations"]["csi_scale"]
    ref, archive, bases, identifiers, risk = physical.planned_wave(history, ctx, frame, np.r_[0., times])
    cap = energy(ref).sum(axis=0)
    np.testing.assert_array_equal(cap, timed["cap"])
    assert (risk, ctx.weak) == (timed["risk"], timed["weak"])

    current = np.moveaxis(rays.acquisition, -1, 0)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 141951]))
    observed = current.astype(complex) + physical.circular_noise(rng, current.shape, 1.)
    grid = np.moveaxis(rays.data, -1, 1)
    dmrs = phy.receiver_noise(seed, frame)
    all_two = np.full((len(ctx.blocks), phy.USERS), 2, dtype=np.uint8)
    early = timing.slot_rates(grid[:wait], dmrs[:wait], ctx, ref, all_two)
    np.testing.assert_array_equal(early, timed["default_slots"][:wait])
    bases["dense"] = timing.full_bases(len(ctx.blocks))
    identifiers["dense"] = None
    reports, models, scores, diagnostics = {}, {}, {}, {}
    for family, span in bases.items():
        packet = timing.encode(observed, span, ctx, 0, wait, identifiers[family])
        decoded = packet.decode(wait, span, ctx.blocks, current.shape)
        candidates, ranks = filter_reports(history, archive["pencil"][0], span, decoded, ctx, scale, packet)
        reports[family] = dict(pilot=packet.pilot_re, source_bits=len(packet.payload) * 8,
                               basis_bits=packet.basis_bits, prior_ranks=ranks)
        clock = timed["ledger"][f"{family}_0"]
        assert all(reports[family][k] == clock[k] for k in ("pilot", "source_bits", "basis_bits"))
        models[family] = candidates
        for key, estimate in candidates.items():
            forecast = forecast_response(history, archive["pencil"][1:], span, estimate, ctx.blocks, scale, times)
            wave, rank = timing.solve(ctx, span, ref, forecast)
            previous.check_waves(wave[None], rank[None], ctx)
            assert (energy(wave).sum(axis=0) <= cap + 8e-7).all()
            late = timing.slot_rates(grid[wait:], dmrs[wait:], ctx, wave, rank)
            scores[f"{family}_{key}"] = timing.score(np.concatenate((early, late)), packet, scope)["net"]

    for family, span in bases.items():
        exact = [p.mean(axis=1) for p in timing.measure(current, span, ctx.blocks)]
        diagnostics[family] = {k: errors(v, exact) for k, v in models[family].items()}
    for ours, theirs in (("sensitivity_direct", "sparse_incumbent"), ("dense_direct", "dense_incumbent")):
        np.testing.assert_array_equal(scores[ours], timed["scores"][theirs]["net"])
    scores.update({k: staged["scores"][k]["net"] for k in ("eager_sensitivity", "staged_sensitivity", "dense_replan")})
    row = dict(seed=seed, group=group, risk=risk, weak=ctx.weak, scores=scores, reports=reports, csi_nmse=diagnostics)
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    staggered.read_rows()
    DATA.mkdir(exist_ok=True)
    binding = DATA / "receipt.json"
    proof = identity()
    if binding.exists() and read_json(binding) != proof:
        raise ValueError("An incompatible denoising test already has results.")
    write_json(binding, proof)
    cases = roster()
    pending = [case for case in cases if not case[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in cases})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, _, _, path in roster():
        assert manifest[path.name] == file_hash(path)
        r = read_json(path)
        assert (r["seed"], r["group"]) == (seed, group)
        rows.append(r)
    return rows


def evaluate():
    rows = read_rows()
    threshold = experiment.check_lock()["threshold"]
    results = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        results[geo] = {}
        for subset, panel in (("all", group), ("high", [r for r in group if r["risk"] >= threshold[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 2240831)
            scores = {k: np.asarray([r["scores"][k] for r in panel]) for k in panel[0]["scores"]}
            target = scores["sensitivity_directional"]
            paired = {k: physical.design.compare(target, y, weak, draws) for k, y in scores.items()
                      if k != "sensitivity_directional"}
            mask = np.arange(phy.USERS)[None, :] != weak[:, None]
            misses = {k: int((((target < .9 * v - 1e-8) & mask).any(axis=1)).sum()) for k, v in scores.items()}
            error = {}
            for family in ("sensitivity", "energy", "dense"):
                signals = {k: np.asarray([r["csi_nmse"][family][k] for r in panel]) for k in ESTIMATORS}
                error[family] = {k: dict(all=float(v.mean()), weak=float(v[np.arange(len(v)), weak].mean()))
                                 for k, v in signals.items()}
            results[geo][subset] = dict(n=len(panel), comparison=paired, peer_misses=misses, csi_nmse=error)
            print(geo, subset, len(panel), {k: round(paired[k]["relative"]["value"] * 100, 2)
                  for k in ("sensitivity_direct", "sensitivity_isotropic", "energy_directional", "dense_directional",
                            "dense_replan")}, flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke", "collect", "evaluate"))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        for seed, group, timed, staged, _ in roster()[::64]:
            trial((seed, group, timed, staged, None))
        print("Both geometries reproduce the direct report and match bytes, pilot placement and power.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()

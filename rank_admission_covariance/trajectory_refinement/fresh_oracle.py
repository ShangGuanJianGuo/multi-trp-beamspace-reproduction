"""Replay the existing truth-assisted Phase 49 witness on new development windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import reference_receiver as receiver
import receiver_guard
from projected_csi import transmit
from retained_history import extended_archive
from window_setup import emitted_references, setup


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "fresh_oracle_development"
PROTOCOL = ROOT / "fresh_oracle_protocol.json"
source, ladder = receiver.source, receiver.ladder
read_json, write_json, file_hash = receiver.read_json, receiver.write_json, receiver.file_hash
quadratic = receiver.field.trajectory.parent.previous


def jobs():
    return [(seed, group, DATA / path.name) for seed, group, path in receiver.jobs()]


def identity():
    return dict(parent=receiver.identity(), solver=receiver_guard.identity(), source=file_hash(Path(__file__)),
                protocol=file_hash(PROTOCOL))


def work(item):
    seed, group, output = item
    case = setup(seed, group)
    archive = extended_archive(case)
    original, _, _, _ = source.candidate_frame(case, archive)
    _, wire, coefficients, _, ranks, _ = original
    packed, decoded = receiver_guard.safe_packet(coefficients, wire, case.cap)
    controls = emitted_references(case, archive)
    labels = source.ranked.realized(case, (None, wire, packed, decoded, ranks, None))
    weak = case.ctx.weak
    window_share = 6 * case.post / 8
    frame = dict(energy=ladder.energy(decoded), share=window_share, cap=case.cap, weak=weak)
    selection, status, _ = source.select(frame, (labels[None], case.prefix[None], controls[None]))
    guard = lambda value: source.ranked.ceiling.protected(value, controls, weak)
    ready = [r for r in controls[[0, 2]] if guard(r)]
    initial = max(ready, key=lambda r: r[weak]) if ready else controls[2]
    final, steps = initial, 0
    if selection is not None:
        bands = np.arange(len(selection))
        rank = ranks[selection, bands]
        model = ladder.coordinates(decoded[selection, bands], case.modes)
        anchor, bits, _ = source.prior.groups.score(case, wire, packed, ranks, selection)
        np.testing.assert_allclose(anchor, case.prefix + window_share * labels[selection, bands].mean(0),
                                   atol=4e-7, rtol=0)
        assert guard(anchor) and bits <= case.target["emitted_wave_bits"]
        if not guard(initial) or anchor[weak] > initial[weak]:
            initial = anchor

        def measure(coords):
            values = ladder.compact_coefficients(transmit(coords, case.modes), case.modes)
            packet, _ = receiver_guard.safe_packet(values[None], wire, case.cap)
            outcome, billed, _ = source.prior.groups.score(case, wire, packet, rank[None],
                                                          np.zeros(len(rank), dtype=int))
            assert billed <= case.target["emitted_wave_bits"]
            return outcome

        exact = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
        _, candidate, steps = quadratic.optimize(case, quadratic.all_rbs([exact], case.ctx), model, rank,
                                                 anchor[None], controls[None], measure=measure, actual=anchor)
        assert guard(candidate)
        final = candidate if candidate[weak] > initial[weak] else initial
    else:
        final = initial
    row = dict(seed=seed, group=group, weak=weak, risk=case.risk, controls=controls.tolist(),
               same_bank=initial.tolist(), truth_refinement=final.tolist(),
               no_feasible_library_choice=selection is None, status=status, steps=steps)
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The fresh diagnostic differs from its receipt.")
    write_json(stamp, proof)
    tasks = jobs()
    missing = [j for j in tasks if not j[-1].exists()]
    if missing:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(work, missing), 1):
                if i == 1 or i % 4 == 0 or i == len(missing):
                    print(i, len(missing), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for _, _, p in tasks})


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, path in jobs():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (seed, group) == (row["seed"], row["group"])
        rows.append(row)
    compare = ladder.physical.design.compare
    names = receiver.field.trajectory.evaluation.NAMES
    sections = {}
    for geo in ("regular", "shift"):
        panel = [r for r in rows if r["group"].startswith(geo)]
        cut = ladder.experiment.check_lock()["threshold"][geo]
        sections[geo] = {}
        for scope, subset in (("all", panel), ("high", [r for r in panel if r["risk"] >= cut])):
            weak = np.asarray([r["weak"] for r in subset])
            ref = np.asarray([r["controls"] for r in subset])
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in subset]), 8000, 3529451)
            measures = {}
            for arm in ("same_bank", "truth_refinement"):
                rates = np.asarray([r[arm] for r in subset])
                pairs = {name: compare(rates, ref[:, i], weak, draws) for i, name in enumerate(names)}
                valid = np.asarray([source.ranked.ceiling.protected(w, c, u) for w, c, u in zip(rates, ref, weak)])
                measures[arm] = dict(pairs=pairs, service_misses=int((~valid).sum()))
                key = min(pairs, key=lambda k: pairs[k]["relative"]["value"])
                print(geo, scope, arm, key, round(100 * pairs[key]["relative"]["value"], 3),
                      measures[arm]["service_misses"], flush=True)
            sections[geo][scope] = dict(n=len(subset), methods=measures)
    write_json(ROOT / "fresh_oracle.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                                               results=sections))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        record = work((*jobs()[0][:-1], None))
        print(record["seed"], record["steps"], record["same_bank"], record["truth_refinement"], flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()

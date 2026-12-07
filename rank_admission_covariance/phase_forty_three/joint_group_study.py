"""Combine causal mobility prediction and user separation under common protection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_forty_one"))
sys.path.insert(0, str(ROOT.parent / "phase_forty_two"))
import history_study as history
import separation_study as groups
from projected_csi import permitted, transmit
from rate_constrained import constrained_start
from retained_history import extended_archive
from study import file_hash, read_json, write_json
from virtual_guard import expected_controls, select

ranked = history.ranked
ladder = history.ladder
earlier = history.earlier
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return dict(history=history.identity(), grouping=groups.identity(),
                history_manifest=file_hash(history.DATA / "manifest.json"),
                grouping_manifest=file_hash(groups.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), guard=file_hash(ROOT / "virtual_guard.py"),
                protocol=file_hash(PROTOCOL))


def roster():
    return [(*row, groups.DATA / row[-1].name, DATA / row[-1].name) for row in history.roster()]


def waveform_library(case, forecasts):
    model = earlier.flatten(forecasts, 2, 8, case.ctx)
    positive, labels, _ = ranked.rank_bank(model, case)
    reference = ladder.coordinates(case.ref, case.modes)
    support = permitted(case.ctx, case.modes)
    ceiling = ladder.energy(reference)
    available = np.ones(model[0].shape[:2])
    shapes, ranks = [positive], [labels]
    patterns = ladder.previous.PATTERNS
    for rank in patterns[(patterns == 0).any(1)]:
        active = (np.arange(2)[None] < rank[:, None]).ravel()
        allowed = support & active[None, None, None, :]
        masked = np.where(allowed, reference, 0)
        power = ladder.energy(masked)
        cap = np.divide(ceiling, power, out=np.zeros_like(ceiling), where=power > 1e-20)
        anchor = masked * np.sqrt(cap)[..., None, None]
        updated, _ = constrained_start(model, available, anchor, [], allowed, case.ctx.weak, iterations=16)
        shapes.append(np.stack([transmit(w, case.modes) for w in (anchor, updated)]))
        ranks.append(np.broadcast_to(rank, (2, len(case.ctx.blocks), len(rank))))
    rank_labels = np.concatenate(ranks)
    coefficients = ladder.compact_coefficients(np.concatenate(shapes), case.modes).astype("<c8")
    wire = [np.ascontiguousarray(q, dtype="<c8") for q in case.modes]
    decoded = ladder.physical_wave(coefficients, wire, case.cap)
    assert (len(positive), len(decoded)) == (158, 286)
    ladder.previous.check_waves(decoded, rank_labels, case.ctx)
    return model, wire, coefficients, decoded, rank_labels, len(positive)


def causal(case, original, extended):
    permitted_fields = {k: getattr(case, k) for k in ("ctx", "scale", "modes", "halves", "messages", "ref",
                                                       "incumbents", "widths", "cap", "post", "prefix_weights")}
    permitted_fields["history"] = extended
    permitted_fields["sample_0"] = SimpleNamespace(shape=case.sample_0.shape)
    permitted_fields["prior"] = np.empty_like(case.prior)
    arrived = SimpleNamespace(**permitted_fields)
    estimate, _ = history.four.predict(arrived, ladder)
    current, prefix, refs = expected_controls(arrived, original, extended, estimate)
    bank = waveform_library(current, estimate)
    coords = np.stack([ladder.coordinates(w, case.modes) for w in bank[3]])
    table = earlier.evaluate_rates(coords, bank[0], case.ctx)
    picks = {}
    fraction = 6 * case.post / 8
    for label, n in (("positive", bank[-1]), ("group", len(bank[3]))):
        indices = earlier.select_forecast([table[:, :n]], [bank[3][:n]], prefix,
                                         [fraction], refs[:, 2], case.ctx.weak, case.cap)
        picks[label] = None if indices is None else indices[0]
    picks["group_guard"] = select(table, bank[3], prefix, refs, case.ctx.weak, case.cap, fraction)
    return bank, picks


def received(case, bank, selected, fallback):
    if selected is None:
        return fallback, None, 0
    rate, bits, ranks = groups.score(case, bank[1], bank[2], bank[4], selected)
    return rate, bits, int((ranks == 0).any(1).sum())


def exact_pick(case, bank, actual, controls, fallback):
    bins = len(case.ctx.blocks)
    weak = case.ctx.weak
    effect = actual * (6 * case.post / 8 / bins)
    best, status, _ = history.four.certified_selection.choose(effect, ladder.energy(bank[3]), case.prefix,
                                                              weak, case.cap, controls)
    rate, bits, muted = received(case, bank, best, fallback[-1])
    check = ranked.ceiling.protected
    ready = [(v, None, 0) for v in fallback if check(v, controls, weak)]
    if best is not None:
        proof = case.prefix + effect[best, np.arange(bins)].sum(0)
        np.testing.assert_allclose(rate, proof, rtol=0, atol=ranked.ceiling.EPSILON)
        assert check(rate, controls, weak)
        ready.append((rate, bits, muted))
    if ready:
        rate, bits, muted = max(ready, key=lambda entry: entry[0][weak])
    return dict(rate=rate.tolist(), transmitted_bits=bits, muted_bands=muted,
                status=status, protected=check(rate, controls, weak))


def trial(item):
    past, prior_groups, out = item[-3:]
    case = ladder.setup((*item[:4], None))
    archive = extended_archive(case)
    bank, picks = causal(case, case.history, archive)
    prior = read_json(past)
    separation = read_json(prior_groups)
    names = history.CONTROLS
    controls = np.stack([prior["controls"][key] for key in names])
    primary_fallback = (controls[0], controls[2])
    outcomes = {}
    for name, choice in picks.items():
        rate, bits, muted = received(case, bank, choice, controls[2])
        outcomes[name] = dict(rate=rate.tolist(), transmitted_bits=bits, muted_bands=muted)
    original = prior["scores"]["history8_causal"]["rate"]
    np.testing.assert_allclose(outcomes["positive"]["rate"], original, rtol=0, atol=4e-7)
    actual = ranked.realized(case, bank)
    outcomes["group_truth"] = exact_pick(case, bank, actual, controls, primary_fallback)
    previous = prior["scores"]["history8_all_controls_truth"]
    other = separation["scores"]["group_reoptimized"]
    weak = case.ctx.weak
    check = ranked.ceiling.protected
    known = [row for row in (previous, other) if check(np.asarray(row["rate"]), controls, weak)]
    outcomes["whole_window_truth_design"] = max(known, key=lambda row: row["rate"][weak])
    row = dict(seed=case.seed, group=case.group, weak=weak, risk=case.risk, controls=prior["controls"],
               scores=outcomes, budget=prior["budget"])
    if out is not None:
        write_json(out, row)
    return row


def collect(upstream, workers):
    history.read_rows()
    groups.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The combined history and separation study changed after reservation.")
    write_json(stamp, proof)
    jobs = roster()
    pending = [job for job in jobs if not job[-1].exists()]
    if pending:
        began = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - began, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in jobs})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, *_, path in roster():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    return rows


def evaluate():
    rows = read_rows()
    cutoff = ladder.experiment.check_lock()["threshold"]
    report = {}
    for geo in ("regular", "shift"):
        chunk = [r for r in rows if r["group"].startswith(geo)]
        report[geo] = {}
        for label, panel in (("all", chunk), ("high", [r for r in chunk if r["risk"] >= cutoff[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            peers = np.arange(ladder.phy.USERS)[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            controls = {k: np.asarray([r["controls"][k] for r in panel]) for k in history.CONTROLS}
            table = {}
            for name in panel[0]["scores"]:
                rate = np.asarray([r["scores"][name]["rate"] for r in panel])
                pairs = {k: ladder.physical.design.compare(rate, v, weak, draws) for k, v in controls.items()}
                lost = {k: int(((rate + ranked.ceiling.EPSILON < .9 * v) & peers).any(1).sum())
                        for k, v in controls.items()}
                advance = all(value["relative"]["value"] >= .20 and value["tail"]["value"] >= .30
                              and value["tail"]["ci95"][0] > 0 and value["mean"]["ci95"][0] >= -.02 and lost[k] == 0
                              for k, value in pairs.items())
                table[name] = dict(pairs=pairs, peer_misses=lost, passes_all_controls=advance,
                                  muted_bands=sum(r["scores"][name].get("muted_bands", 0) for r in panel))
                print(geo, label, name, {k: round(100 * v["relative"]["value"], 2) for k, v in pairs.items()},
                      lost, advance, flush=True)
            report[geo][label] = dict(n=len(panel), methods=table)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for job in roster()[::64]:
            row = trial((*job[:-1], None))
            print(row["seed"], row["scores"], flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()

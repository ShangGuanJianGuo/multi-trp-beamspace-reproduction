"""Instantiate the pinned measurement and physical scoring model without a seed ledger."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import trajectory_study as trajectory
from anchor_replay import sparse_incumbents
from retained_history import extended_archive, received_control, references


ROOT = Path(__file__).resolve().parent
source = trajectory.source
ladder = trajectory.ladder
physical = ladder.physical


def setup(seed, group):
    spec = trajectory.read_json(physical.PROTO)
    scope = spec["physical_scope"]
    count, wait = scope["slots_per_interval"], scope["wait_slots"]
    assert (count, wait) == (8, 2)
    frame, upstream = physical.frame_for(group)
    scene = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    archive = physical.closed_archive(scene, seed, frame, upstream)
    ctx = physical.reserve_context(frame, upstream, archive, spec)
    ref, _, bases, indices, risk = physical.planned_wave(archive, ctx, frame, (0., .375, 1.))
    cap = ladder.energy(ref).sum(0)
    modes = bases["sensitivity"]
    widths = (2 * ctx.online.roles.sum(axis=0)).astype(int)
    left = [q[..., :r] for q, r in zip(modes, widths)]
    right = [q[..., r:] for q, r in zip(modes, widths)]
    sample = np.moveaxis(scene.acquisition, -1, 0)
    noise = np.random.default_rng(np.random.SeedSequence([seed, 141951]))
    measured = sample.astype(complex) + physical.circular_noise(noise, sample.shape, 1.)
    formats = trajectory.read_json(ladder.stagger.PROTOCOL)["packets"]
    reports = [
        ladder.stagger.packet(measured, left, ctx, 0, wait, formats["reference_bytes"], 0),
        ladder.stagger.packet(measured, right, ctx, 0, wait, formats["residual_bytes"],
                              len(indices["sensitivity"]) * 8),
    ]
    pilot = sum(r.pilot_re for r in reports)
    feedback = sum(len(r.payload) * 8 for r in reports)
    basis = sum(r.basis_bits for r in reports)
    assert pilot <= 24
    assert feedback == formats["sparse_total_source_bits"] and basis == formats["basis_source_bits"]
    assert all((r.acquired, r.delivered) == (0, wait) for r in reports)
    scale = frame["observations"]["csi_scale"]
    ticks = np.arange(count + 1)
    prior = physical.forecast(archive, np.zeros_like(measured), np.zeros_like(ctx.online.roles),
                              scale, ticks / count)["pencil"]
    arrival = ladder.project_reports(ctx, scale, archive, (left, right), reports, widths, wait,
                                    ticks[1:], dict(zip(ticks, prior)), sample.shape)
    nre = scope["symbols_per_slot"] * scope["re_per_symbol"]
    post = 1 - scope["dmrs_per_rb_per_slot"] / nre
    prefix_weights = np.array([post - pilot / nre, post]) / count
    data = np.moveaxis(scene.data, -1, 1)
    dmrs = ladder.phy.receiver_noise(seed, frame)
    rank = np.full((len(ctx.blocks), ladder.phy.USERS), 2, dtype=np.uint8)
    startup = ladder.timing.slot_rates(data[:wait], dmrs[:wait], ctx, ref, rank)
    budget = dict(pilot=pilot, response_bits=feedback, basis_bits=basis, emitted_wave_bits=2 * ref.size * 64)
    case = SimpleNamespace(seed=seed, group=group, ctx=ctx, risk=risk, ref=ref, cap=cap,
                           history=archive, prior=prior, scale=scale, modes=modes, widths=widths,
                           halves=(left, right), messages=reports, sampled=measured, sample_0=sample,
                           data=data, noise=dmrs, estimated=arrival, post=post, prefix_weights=prefix_weights,
                           prefix=(startup * prefix_weights[:, None]).sum(0), target=budget)
    case.incumbents = sparse_incumbents(case, archive)
    return case


def emitted_references(case, long_archive):
    result = []
    for archive in (case.history, long_archive):
        sparse, wide, dense_report = references(case, archive)
        for plan, reports in ((sparse, case.messages), (wide, (dense_report,))):
            rate, _ = received_control(case, plan, reports)
            result.append(rate)
    return np.asarray(result)


def verify(upstream):
    ladder.experiment.init(upstream)
    cases = []
    for item, original, _, _ in list(trajectory.jobs())[::64]:
        seed, group = item[:2]
        case = setup(seed, group)
        archive = extended_archive(case)
        measured_references = emitted_references(case, archive)
        np.testing.assert_allclose(measured_references, original["controls"], rtol=0, atol=3e-11)
        assert (case.ctx.weak, case.risk) == (original["weak"], original["risk"])
        bank, forecast, prefix, virtual = source.candidate_frame(case, archive)
        with np.load(item[-1], allow_pickle=False) as ledger:
            for value, key in ((forecast, "forecast"), (prefix, "prefix"), (virtual, "controls"),
                               (case.prefix, "received_prefix"), (case.cap, "cap"), (bank[4], "rank"),
                               (ladder.energy(bank[3]), "energy")):
                np.testing.assert_allclose(value, ledger[key], rtol=0, atol=4e-7)
            expected = dict(pilot=ledger["pilot"].item(), response_bits=ledger["feedback"].item(),
                            basis_bits=ledger["basis"].item(), emitted_wave_bits=ledger["fronthaul"].item())
            assert case.target == expected
        cases.append(dict(seed=seed, group=group, controls=measured_references.tolist(), budget=case.target))
        print(seed, group, "current report, all four references and causal candidate frame verified", flush=True)
    trajectory.write_json(ROOT / "window_setup_verification.json", dict(
        source=trajectory.file_hash(Path(__file__)), parent=trajectory.identity(), cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    verify(parser.parse_args().upstream)

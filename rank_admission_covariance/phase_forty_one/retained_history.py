"""Create earlier closed snapshots and regenerate both matched-history controls."""

from types import SimpleNamespace

import numpy as np

import joint_path_study as history_four

ladder = history_four.ladder
timing = ladder.timing
stagger = ladder.stagger
physical = ladder.physical


def extended_archive(case):
    frame, upstream = physical.frame_for(case.group)
    extension = {**frame, "grid": {**frame["grid"], "history_snapshots": 8}}
    layout = case.group.split("_")[1]
    extended = physical.ray_scene(case.seed, layout, extension, include_data=False)
    np.testing.assert_array_equal(np.moveaxis(extended.acquisition, -1, 0), case.sample_0)

    recent = SimpleNamespace(archive=extended.archive[-len(case.history):])
    replayed = physical.closed_archive(recent, case.seed, frame, upstream)
    np.testing.assert_array_equal(replayed, case.history)
    older = SimpleNamespace(archive=extended.archive[:-len(case.history)])
    backlog = physical.closed_archive(older, case.seed + 10000000, frame, upstream)
    archive = np.concatenate((backlog, case.history))
    assert len(archive) == 8 and np.isfinite(archive).all()
    return archive


def references(case, archive):
    """Return causal sparse and wide two-dispatch waves for the longer archive."""
    clock = (0, 1, 3, 4, 8)
    silent = np.zeros_like(case.sampled)
    visibility = np.zeros_like(case.ctx.online.roles)
    baseline = physical.forecast(archive, silent, visibility, case.scale, np.asarray(clock) / 8)["pencil"]
    snapshots = dict(zip(clock, baseline))
    dense = timing.full_bases(len(case.ctx.blocks))
    wide_message = timing.encode(case.sampled, dense, case.ctx, 0, 2, None)
    assert wide_message.pilot_re == 128 and len(wide_message.payload) * 8 == 590336
    sparse, wide = [], []
    for release, targets in ((2, (3, 3)), (3, (4, 8))):
        compact = ladder.project_reports(case.ctx, case.scale, archive, case.halves, case.messages,
                                         case.widths, release, targets, snapshots, case.sample_0.shape)
        full = stagger.forecast_part(case.ctx, case.scale, archive, snapshots, dense, wide_message,
                                     release, targets, 8, case.sample_0.shape)
        sparse.append(timing.solve(case.ctx, case.modes, case.ref, compact))
        wide.append(timing.solve(case.ctx, dense, case.ref, full))
    return sparse, wide, wide_message


def received_control(case, plan, reports):
    """Evaluate a two-dispatch control after retaining the original startup."""
    cap = case.cap
    ranks = np.full((len(case.ctx.blocks), ladder.phy.USERS), 2, dtype=np.uint8)
    startup = timing.slot_rates(case.data[:2], case.noise[:2], case.ctx, case.ref, ranks)
    suffix = []
    energies = []
    for (a, b), (wave, rank) in zip(((2, 3), (3, 8)), plan):
        ladder.previous.check_waves(wave[None], rank[None], case.ctx)
        used = ladder.energy(wave).sum(0)
        assert (used <= cap + 8e-7).all()
        energies.append(used.tolist())
        suffix.append(timing.slot_rates(case.data[a:b], case.noise[a:b], case.ctx, wave, rank))
    raw = np.concatenate((startup, *suffix))
    protocol = history_four.read_json(physical.PROTO)["physical_scope"]
    stats = stagger.ledger_score(raw, reports, protocol, energies, case.target["emitted_wave_bits"])
    return np.asarray(stats["net"]), stats

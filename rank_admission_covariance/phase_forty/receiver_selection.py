"""Model the realized receiver using only causal predicted channels."""

from types import SimpleNamespace

import numpy as np

import rank_joint_policy as ranked

ladder = ranked.ladder
earlier = ranked.earlier
phy = ladder.phy


def samples(case, forecasts, bank, coordinates):
    """Use common independent synthetic receiver noise for reference and options."""
    ctx = case.ctx
    blocks = ctx.blocks[:, earlier.RB_SAMPLES]
    receiver = SimpleNamespace(blocks=blocks, availability=np.ones_like(ctx.availability))
    rng = np.random.default_rng(381924)
    raw = rng.standard_normal((4, len(forecasts[0]), case.ctx.blocks.size, phy.USERS, phy.RX, phy.STREAMS, 2),
                              dtype=np.float32)
    noise_bank = (raw[..., 0] + 1j * raw[..., 1]) / 2
    ranks = bank[4]
    full_rank = np.full((1, len(blocks), phy.USERS), 2, dtype=np.uint8)
    known_waves = [case.ref, *case.incumbents]
    reference = [ladder.coordinates(w, case.modes)[None] for w in known_waves]
    actual = ladder.previous.realized_library
    post_share = case.post / 8
    tables, previous, incumbent = [], [], []
    for hypothesis in forecasts:
        for noise in noise_bank:
            table = actual(hypothesis[2:], noise[2:], receiver, coordinates, ranks)
            prefix = sum(weight * actual(hypothesis[t:t + 1], noise[t:t + 1], receiver,
                                         reference[0], full_rank)[0].mean(0)
                         for t, weight in enumerate(case.prefix_weights))
            matched = prefix.copy()
            for (a, b), wave in zip(((2, 3), (3, 8)), reference[1:]):
                local = actual(hypothesis[a:b], noise[a:b], receiver, wave, full_rank)[0].mean(0)
                matched += (b - a) * post_share * local
            tables.append(table)
            previous.append(prefix)
            incumbent.append(matched)
    shape = (len(forecasts), len(noise_bank))
    return tuple(np.stack(values).reshape(*shape, *values[0].shape)
                 for values in (tables, previous, incumbent))

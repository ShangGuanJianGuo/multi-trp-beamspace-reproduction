"""Serialize two predetermined waveform blocks instead of six repeated slots."""

import argparse
from pathlib import Path

import numpy as np

import trajectory_study as trajectory
from group_transport import emit as repeated_emit


ROOT = Path(__file__).resolve().parent
ladder = trajectory.ladder
BLOCKS = (3, 3)


def bits_for(mode_count, stations, bands, antennas, users):
    # Include one serialized width byte per station and two bits per rank label.
    rank_bits = len(BLOCKS) * bands * users * 2
    rank_bytes = (rank_bits + 7) // 8
    fields = mode_count * bands * (antennas + len(BLOCKS) * 2 * users)
    return 8 * (stations + rank_bytes) + 64 * fields


def emit(basis, block_coefficients, ranks, budget, cap):
    blocks = [np.ascontiguousarray(q, dtype="<c8") for q in basis]
    mode_counts = np.asarray([q.shape[-1] for q in blocks], dtype=np.uint8)
    bands, antennas = blocks[0].shape[:2]
    users = ranks.shape[-1]
    assert all(q.shape[:2] == (bands, antennas) for q in blocks)
    assert np.all(mode_counts <= antennas) and antennas < 256
    assert ranks.shape == (len(BLOCKS), bands, users) and np.isin(ranks, (0, 1, 2)).all()
    coefficients = np.ascontiguousarray(block_coefficients, dtype="<c8")
    assert coefficients.shape == (len(BLOCKS), bands, mode_counts.sum(), users * 2)
    codes = np.packbits(np.stack((ranks // 2, ranks % 2), axis=-1).ravel())
    payload = (mode_counts.tobytes() + b"".join(q.tobytes() for q in blocks)
               + coefficients.tobytes() + codes.tobytes())
    billed = len(payload) * 8
    assert billed == bits_for(int(mode_counts.sum()), len(blocks), bands, antennas, users)
    assert billed <= budget

    offset = len(blocks)
    widths = np.frombuffer(payload, dtype=np.uint8, count=offset)
    rebuilt = []
    for width in widths:
        shape = (bands, antennas, int(width))
        size = int(np.prod(shape))
        decoded = np.frombuffer(payload, dtype="<c8", count=size, offset=offset).reshape(shape)
        rebuilt.append(decoded)
        offset += decoded.nbytes
    decoded = np.frombuffer(payload, dtype="<c8", count=coefficients.size, offset=offset).reshape(coefficients.shape)
    offset += coefficients.nbytes
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8, offset=offset), count=ranks.size * 2)
    bits = bits.reshape(*ranks.shape, 2)
    labels = bits[..., 0] * 2 + bits[..., 1]
    np.testing.assert_array_equal(labels, ranks)
    waves = ladder.physical_wave(np.repeat(decoded, BLOCKS, axis=0), rebuilt, cap)
    return waves, np.repeat(labels, BLOCKS, axis=0), billed


def verify(upstream):
    ladder.experiment.init(upstream)
    results = []
    for item, _, _, _ in list(trajectory.jobs())[::64]:
        case = ladder.setup((*item[:4], None))
        native = np.stack((case.ref, case.incumbents[-1]))
        points = ladder.compact_coefficients(native, case.modes)
        arms = np.full((2, len(case.ctx.blocks), ladder.phy.USERS), 2, dtype=np.uint8)
        budget = case.target["emitted_wave_bits"]
        old, old_rank, previous = repeated_emit(case.modes, np.repeat(points, BLOCKS, axis=0),
                                                np.repeat(arms, BLOCKS, axis=0), budget, case.cap)
        new, new_rank, current = emit(case.modes, points, arms, previous, case.cap)
        np.testing.assert_array_equal(old, new)
        np.testing.assert_array_equal(old_rank, new_rank)
        assert (ladder.energy(new).sum(1) <= case.cap + 8e-8).all()
        ranks = [int(q.shape[-1]) for q in case.modes]
        active = sum(ranks)
        maximum = max(m for m in range(sum(w > 0 for w in ranks) * ladder.phy.TX + 1)
                      if bits_for(m, len(ranks), len(case.ctx.blocks), ladder.phy.TX, ladder.phy.USERS) <= previous)
        results.append(dict(seed=case.seed, group=case.group, same_wave=True, old_bit_count=previous,
                            compact_bit_count=current, measured_modes=active, mode_ceiling_under_actual_old_bits=maximum))
        print(results[-1], flush=True)
    trajectory.write_json(ROOT / "compact_transport_verification.json",
                          dict(source=trajectory.file_hash(Path(__file__)), model=trajectory.identity(), rows=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    verify(parser.parse_args().upstream)

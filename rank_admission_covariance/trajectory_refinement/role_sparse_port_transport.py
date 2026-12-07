"""Transport full-port precoders by omitting role-masked coefficients."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import directed_power as power
import expanded_basis
from anchor_replay import sparse_incumbents
from retained_history import extended_archive
from segment_policy import wire_values
from window_setup import setup


ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "role_sparse_port_transport_results.json"
SLOTS = 6
ATOMS = 2


def byte_count(bits):
    return (bits + 7) // 8


def supported(roles, ranks, ports):
    users, sites = roles.shape
    active = (np.arange(2) < ranks[..., None]).reshape(*ranks.shape[:2], 2 * users)
    legal = roles.T.repeat(2, axis=-1)[None, None, :, None, :]
    mask = legal & active[:, :, None, None, :]
    return np.broadcast_to(mask, (*ranks.shape[:2], sites, ports, 2 * users))


def emit(waves, ranks, roles, schedule, budget, cap):
    """FP32 complex values on serving ports, with mask and indices charged."""
    users, sites = roles.shape
    bands, count, total_sites, ports, streams = waves.shape
    if count != ATOMS or total_sites != sites or streams != 2 * users:
        raise ValueError("Invalid full-port dictionary dimensions")
    if ranks.shape != (bands, ATOMS, users) or not np.isin(ranks, (0, 1, 2)).all():
        raise ValueError("Invalid atom rank labels")
    if schedule.shape != (SLOTS, bands) or not np.isin(schedule, (0, 1)).all():
        raise ValueError("Invalid binary schedule")
    if not np.isin(roles, (0, 1)).all() or np.asarray(cap).shape != (sites,):
        raise ValueError("Invalid station role or cap")
    roles = np.asarray(roles, dtype=bool)

    role_bits = np.packbits(roles.ravel())
    rank_bits = np.packbits(np.stack((ranks // 2, ranks % 2), axis=-1).ravel())
    index_bits = np.packbits(schedule.ravel())
    words = np.asarray(waves, dtype="<c8")
    support = supported(roles, ranks, ports)
    if np.any(words[~support] != 0) or not np.isfinite(words).all():
        raise ValueError("Port weights must be finite and zero outside the advertised stream support")
    payload = role_bits.tobytes() + rank_bits.tobytes() + index_bits.tobytes() + words[support].tobytes()
    billed = 8 * len(payload)
    expected = (byte_count(users * sites) + byte_count(2 * ATOMS * bands * users)
                + byte_count(SLOTS * bands)) * 8 + int(support.sum()) * 64
    if billed != expected or billed > budget:
        raise ValueError("Role-sparse port packet exceeds the actual prior stream budget")

    offset = 0
    def unpack(size):
        nonlocal offset
        raw = np.frombuffer(payload, dtype=np.uint8, offset=offset, count=byte_count(size))
        offset += raw.size
        return np.unpackbits(raw, count=size)

    actual_roles = unpack(users * sites).reshape(roles.shape).astype(bool)
    layer = unpack(2 * ranks.size).reshape(*ranks.shape, 2)
    labels = 2 * layer[..., 0] + layer[..., 1]
    sequence = unpack(SLOTS * bands).reshape(SLOTS, bands)
    mask = supported(actual_roles, labels, ports)
    restored = np.zeros(words.shape, dtype="<c8")
    restored[mask] = np.frombuffer(payload, dtype="<c8", offset=offset)
    np.testing.assert_array_equal(labels, ranks)
    np.testing.assert_array_equal(sequence, schedule)
    np.testing.assert_array_equal(actual_roles, roles)
    bins = np.arange(bands)[None]
    return wire_values(restored[bins, sequence], cap), labels[bins, sequence], billed


def check(item):
    ladder = power.ladder
    case = setup(item["seed"], item["group"])
    archive = extended_archive(case)
    visible = power.source.observed(case, archive)
    anchors = np.stack(sparse_incumbents(visible, archive), axis=1)
    bands = len(case.ctx.blocks)
    users = ladder.phy.USERS
    ranks = np.full((bands, ATOMS, users), 2, dtype=np.uint8)
    sequence = np.broadcast_to((np.arange(SLOTS) >= 1)[:, None], (SLOTS, bands)).astype(np.uint8)
    budget = expanded_basis.old_bits(case)
    role = case.ctx.online.roles
    waves, labels, bits = emit(anchors, ranks, role, sequence, budget, case.cap)
    original = wire_values(anchors[np.arange(bands)[None], sequence], case.cap)
    np.testing.assert_array_equal(waves, original)
    ladder.previous.check_waves(waves, labels, case.ctx)
    if np.any(ladder.energy(waves).sum(1) > case.cap + 8e-8):
        raise AssertionError("Full-port packet violates station power")
    received = [ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1], case.ctx, v, r)[0]
                for t, v, r in zip(range(2, 8), waves, labels)]
    rate = case.prefix + case.post * np.sum(received, axis=0) / 8
    np.testing.assert_allclose(rate, item["controls"][2], atol=4e-6, rtol=0)
    return dict(seed=case.seed, group=case.group, original_bits=budget, port_packet_bits=bits,
                saving=1 - bits / budget, role_links=int(role.sum()), physical_ports=anchors.shape[-2],
                baseline_error=float(np.max(abs(rate - item["controls"][2]))),
                observed_modes=sum(q.shape[-1] for q in case.modes))


def run(upstream, workers):
    power.verify_reference(upstream)
    rows = power.verified_rows("validation")
    with ProcessPoolExecutor(workers, initializer=power.ladder.experiment.init, initargs=(upstream,)) as pool:
        checks = list(pool.map(check, rows))
    values = np.asarray([x["saving"] for x in checks])
    print("Exact codec replay", len(checks), "savings range %", np.round(100 * np.quantile(values, [0, .5, 1]), 3),
          "max baseline SE error", max(r["baseline_error"] for r in checks), flush=True)
    power.write_json(RESULT, dict(source=power.file_hash(Path(__file__)),
                                   upstream=power.file_hash(power.DATA / "manifest.json"),
                                   scope="Full-port transport of existing sparse policies. No new transmit design performance.",
                                   rows=checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.upstream, args.workers)

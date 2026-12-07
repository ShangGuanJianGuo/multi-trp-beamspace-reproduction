"""Serialize two complex precoder atoms per subband and a six-slot schedule."""

import numpy as np

import compact_transport
from coefficient_packet import physical_wave


SLOTS = 6
ATOMS = 2


def index_bits(bands):
    return 8 * ((SLOTS * bands + 7) // 8)


def bits_for(modes, sites, bands, antennas, users):
    # Same payload as the fixed two-block packet plus one index per slot/band.
    return compact_transport.bits_for(modes, sites, bands, antennas, users) + index_bits(bands)


def pack_selection(packet, ranks, choices):
    bins = np.arange(choices.shape[1])[:, None]
    indices = []
    for column in choices.T:
        ids = np.unique(column)
        if len(ids) > ATOMS:
            raise ValueError("A subband uses more than two numerical waveforms")
        indices.append(np.resize(ids, ATOMS))
    indices = np.asarray(indices)
    schedule = (choices == indices[:, 1]).astype(np.uint8)
    return packet[indices, bins], ranks[indices, bins], schedule


def emit(basis, coefficients, ranks, schedule, budget, cap):
    blocks = [np.ascontiguousarray(q, dtype="<c8") for q in basis]
    sites = len(blocks)
    bands, antennas = blocks[0].shape[:2]
    users = ranks.shape[-1]
    counts = [q.shape[-1] for q in blocks]
    if any(q.shape[:2] != (bands, antennas) for q in blocks) or any(n >= 256 for n in counts):
        raise ValueError("Unsupported basis layout or width")
    if ranks.shape != (bands, ATOMS, users) or not np.isin(ranks, (0, 1, 2)).all():
        raise ValueError("Unsupported dictionary layer labels")
    if schedule.shape != (SLOTS, bands) or not np.isin(schedule, (0, 1)).all():
        raise ValueError("Invalid slot schedule")
    if coefficients.shape != (bands, ATOMS, sum(counts), 2 * users):
        raise ValueError("Invalid dictionary coefficient shape")

    widths = np.array(counts, dtype=np.uint8)
    packet = np.ascontiguousarray(coefficients, dtype="<c8")
    labels = np.packbits(np.stack((ranks // 2, ranks % 2), axis=-1).ravel())
    times = np.packbits(schedule.ravel())
    payload = widths.tobytes() + b"".join(q.tobytes() for q in blocks) + packet.tobytes()
    payload += labels.tobytes() + times.tobytes()
    billed = 8 * len(payload)
    if billed != bits_for(sum(counts), sites, bands, antennas, users) or billed > budget:
        raise ValueError("Framed dictionary exceeds the original emitted-wave budget")

    offset = sites
    decoded_basis = []
    for width in np.frombuffer(payload, dtype=np.uint8, count=sites):
        shape = bands, antennas, int(width)
        n = int(np.prod(shape))
        values = np.frombuffer(payload, dtype="<c8", count=n, offset=offset)
        decoded_basis.append(values.reshape(shape))
        offset += values.nbytes
    values = np.frombuffer(payload, dtype="<c8", count=packet.size, offset=offset).reshape(packet.shape)
    offset += packet.nbytes
    raw = np.frombuffer(payload, dtype=np.uint8, count=labels.size, offset=offset)
    code = np.unpackbits(raw, count=ranks.size * 2).reshape(*ranks.shape, 2)
    decoded_rank = 2 * code[..., 0] + code[..., 1]
    raw_schedule = np.frombuffer(payload, dtype=np.uint8, count=times.size, offset=offset + labels.size)
    slots = np.unpackbits(raw_schedule, count=SLOTS * bands).reshape(SLOTS, bands)
    np.testing.assert_array_equal(slots, schedule)
    np.testing.assert_array_equal(decoded_rank, ranks)
    bins = np.arange(bands)[None]
    return physical_wave(values[bins, slots], decoded_basis, cap), decoded_rank[bins, slots], billed

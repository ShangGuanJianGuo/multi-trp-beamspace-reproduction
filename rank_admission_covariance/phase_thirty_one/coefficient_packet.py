"""Use common station bases to transmit a complete local waveform sequence."""
import numpy as np

from segment_policy import wire_values


def compact_coefficients(wave, basis):
    return np.concatenate([q.conj().swapaxes(-2, -1) @ wave[..., l, :, :] for l, q in enumerate(basis)], axis=-2)


def physical_wave(coefficients, basis, cap):
    split = np.cumsum([q.shape[-1] for q in basis])[:-1]
    groups = np.split(np.asarray(coefficients, dtype="<c8"), split, axis=-2)
    waves = [q @ value for q, value in zip(basis, groups)]
    return wire_values(np.stack(waves, axis=-3), cap)


def transport(basis, per_slot, rank_labels, allowed_bits, cap):
    """Serialize basis, coefficients and rank labels; decode only the byte buffer."""
    parts = [np.ascontiguousarray(q, dtype="<c8") for q in basis]
    values = np.ascontiguousarray(per_slot, dtype="<c8")
    assert values.shape[0] == 6 and rank_labels.shape[:2] == values.shape[:2]
    assert np.isin(rank_labels, (1, 2)).all()
    bits = np.packbits((rank_labels.ravel() == 2).astype(np.uint8))
    packet = b"".join(q.tobytes(order="C") for q in parts) + values.tobytes(order="C") + bits.tobytes()
    billed = len(packet) * 8
    assert billed <= allowed_bits
    decoded = []
    offset = 0
    for q in parts:
        data = np.frombuffer(packet, dtype="<c8", count=q.size, offset=offset).reshape(q.shape)
        decoded.append(data)
        offset += q.nbytes
    unpacked = np.frombuffer(packet, dtype="<c8", count=values.size, offset=offset).reshape(values.shape)
    offset += values.nbytes
    ranks = (1 + np.unpackbits(np.frombuffer(packet, dtype=np.uint8, offset=offset),
                               count=rank_labels.size)).reshape(rank_labels.shape)
    np.testing.assert_array_equal(ranks, rank_labels)
    return physical_wave(unpacked, decoded, cap), ranks, billed

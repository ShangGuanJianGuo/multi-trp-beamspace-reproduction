"""Transport known Rank 0, 1 and 2 labels inside the reserved coefficient frame."""

import numpy as np

from coefficient_packet import physical_wave


def emit(basis, per_slot, ranks, available_bits, cap):
    blocks = [np.ascontiguousarray(q, dtype="<c8") for q in basis]
    arrays = np.ascontiguousarray(per_slot, dtype="<c8")
    assert arrays.shape[0] == 6 and ranks.shape[:2] == arrays.shape[:2]
    assert np.isin(ranks, (0, 1, 2)).all()
    label_bits = np.packbits(np.stack((ranks // 2, ranks % 2), axis=-1).ravel())
    packet = b"".join(q.tobytes(order="C") for q in blocks) + arrays.tobytes(order="C") + label_bits.tobytes()
    bits = len(packet) * 8
    assert bits <= available_bits
    offset = 0
    decoded = []
    for q in blocks:
        decoded.append(np.frombuffer(packet, dtype="<c8", count=q.size, offset=offset).reshape(q.shape))
        offset += q.nbytes
    coefficients = np.frombuffer(packet, dtype="<c8", count=arrays.size, offset=offset).reshape(arrays.shape)
    offset += arrays.nbytes
    payload = np.unpackbits(np.frombuffer(packet, dtype=np.uint8, offset=offset),
                            count=2 * ranks.size).reshape(*ranks.shape, 2)
    decoded_rank = 2 * payload[..., 0] + payload[..., 1]
    np.testing.assert_array_equal(decoded_rank, ranks)
    return physical_wave(coefficients, decoded, cap), decoded_rank, bits

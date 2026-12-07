"""Reproduce shared beamspace pilots with a local reference and two DFT indices."""
import numpy as np


def orthogonal_part(vector, used):
    # Two passes leave negligible leakage even when the reference is nearly rank one.
    if used.shape[1]:
        for _ in range(2):
            vector = vector - used @ (used.conj().T @ vector)
    norm = np.linalg.norm(vector)
    if norm < 1e-10:
        return None
    return vector / norm


def anchors(reference, roles, book):
    """Use the exact transmitted beam order. Reserve a deterministic fill for zero modes."""
    band, stations, ports, streams = reference.shape
    owners = np.arange(streams)//(streams//len(roles))
    sets=[]
    for l in range(stations):
        active = list(np.flatnonzero(roles[owners,l]))
        q = np.empty((band,ports,len(active)),complex)
        for b in range(band):
            used = np.empty((ports,0),complex)
            for c in active:
                candidate = orthogonal_part(reference[b,l,:,c],used)
                if candidate is None:
                    continue
                used=np.column_stack((used,candidate))
            for native in book.T:
                if used.shape[1]==len(active):
                    break
                candidate=orthogonal_part(native,used)
                if candidate is not None:
                    used=np.column_stack((used,candidate))
            q[b]=used
        sets.append(q)
    return sets


def candidate_index(native, cov, used):
    pool = native-used@(used.conj().T@native)
    power = (abs(pool)**2).sum(axis=0)
    response = np.sum(pool.conj()*(cov@pool),axis=0).real
    efficiency=np.divide(response,power,out=np.full_like(response,-np.inf),where=power>1e-12)
    # Suppress roundoff-only rankings, including a degenerate covariance with all zero scores.
    score=np.round(efficiency,decimals=12)
    return int(np.argmax(score))


def encode_indices(indices,pad_bytes):
    source=np.asarray(indices,dtype=int)
    assert ((source>=0)&(source<32)).all()
    binary=((source[:,None] >> np.arange(4,-1,-1))&1).astype(np.uint8)
    encoded=np.packbits(binary.ravel()).tobytes()
    if len(encoded)>pad_bytes:
        raise ValueError("The beam source index budget was exceeded.")
    return encoded+bytes(pad_bytes-len(encoded))


def decode_basis(reference,roles,book,packet):
    initial=anchors(reference,roles,book)
    pairs=2*sum(q.shape[0] for q in initial if q.shape[-1])
    bits=np.unpackbits(np.frombuffer(packet,dtype=np.uint8))
    if len(bits)<5*pairs:
        raise ValueError("Incomplete basis-index payload.")
    stream=iter((bits[:5*pairs].reshape(-1,5) @ (2**np.arange(4,-1,-1))).tolist())
    answer=[]
    for q in initial:
        bands,ports,n=q.shape
        if not n:
            answer.append(q)
            continue
        assembled=np.empty((bands,ports,n+2),complex)
        for b in range(bands):
            used=q[b]
            for _ in range(2):
                next_direction=orthogonal_part(book[:,next(stream)],used)
                if next_direction is None:
                    raise ValueError("A decoded mode is redundant with the current span.")
                used=np.column_stack((used,next_direction))
            assembled[b]=used
        answer.append(assembled)
    return answer


def basis_packet(reference,roles,book,observed,directions,pad_bytes):
    """One energy-selected and one rate-sensitive packet of the same size."""
    initial=anchors(reference,roles,book)
    perturbation=np.stack(directions)-reference
    vectors={"energy":[],"sensitivity":[]}
    for l,q in enumerate(initial):
        n=q.shape[-1]
        if not n:
            continue
        ports=q.shape[1]
        incoming=observed[:,:,:,l].reshape(len(q),-1,ports)
        derivative=perturbation[:,:,l].transpose(1,2,0,3).reshape(len(q),ports,-1)
        cov={"energy":incoming.conj().swapaxes(-2,-1)@incoming,
             "sensitivity":derivative@derivative.conj().swapaxes(-2,-1)}
        for method, matrices in cov.items():
            for b in range(len(q)):
                used=q[b]
                for _ in range(2):
                    choice=candidate_index(book,matrices[b],used)
                    step=orthogonal_part(book[:,choice],used)
                    if step is None:
                        raise RuntimeError("No independent pilot mode was selected.")
                    vectors[method].append(choice)
                    used=np.column_stack((used,step))
    return {method:encode_indices(items,pad_bytes) for method,items in vectors.items()}

"""Orthogonal projected pilots and fixed-size, locally encodable reports."""
import numpy as np


def pilot_bases(reference, roles, observed, alternatives):
    """Keep the archive-only reference span and select two additional directions."""
    groups, stations, ports, streams = reference.shape
    per_station = roles.sum(axis=0) * (streams // roles.shape[0])
    changes = np.stack(alternatives)-reference
    power, effect = [], []
    for trp,assigned in enumerate(per_station):
        n = int(assigned)
        if not n:
            empty = np.empty((groups,ports,0),complex)
            power.append(empty)
            effect.append(empty)
            continue
        covariance = observed[:,:,:,trp].reshape(groups,-1,ports)
        delta = changes[:,:,trp].transpose(1,2,0,3).reshape(groups,ports,-1)
        direct = covariance.conj().swapaxes(-2,-1) @ covariance
        sensitive = delta @ delta.conj().swapaxes(-2,-1)
        u,_,_ = np.linalg.svd(reference[:,trp],full_matrices=True)
        anchor, residual = u[...,:n],u[...,n:]
        for output, matrix in ((power,direct),(effect,sensitive)):
            reduced = residual.conj().swapaxes(-2,-1) @ matrix @ residual
            _, eigen = np.linalg.eigh((reduced+reduced.conj().swapaxes(-2,-1))*.5)
            chosen = residual @ eigen[...,-2:]
            output.append(np.concatenate((anchor,chosen),axis=-1))
    return power,effect


def observe(acquisition,bands,basis,noises):
    """Time-zero sounding model, with one unit-norm mode per RE broadcast to all UEs."""
    # Acquisition [RB, UE, TRP, RX, TX], each noise entry is UE-local.
    result=[]
    for trp,(span,noise) in enumerate(zip(basis,noises)):
        values = acquisition[bands,:,trp] @ span[:,None,None]
        result.append(values+noise)
    return result


def serialize(measurements, encode, target_bytes):
    """Pack a mean effective channel for each subband, in a fixed UE/TRP order."""
    users=measurements[0].shape[2]
    pieces=[]
    for ue in range(users):
        for value in measurements:
            r=value[:,:,ue].mean(axis=1)
            pieces.append(encode(r) if r.size else b"\x00\x00")
    payload=b"".join(pieces)
    if len(payload)>target_bytes:
        raise ValueError("The projected CSI report exceeds its source-bit budget.")
    return payload+bytes(target_bytes-len(payload)),len(payload)*8


def unpack(payload, basis, users, receivers, decode):
    """Decode from bytes and shared basis size, with no channel simulator access."""
    decoded=[np.empty((len(q),users,receivers,q.shape[-1]),complex) for q in basis]
    position=0
    for u in range(users):
        for output in decoded:
            b,_,rx,cols=output.shape
            width=2+(b*rx*cols*12)//8
            if cols:
                output[:,u]=decode(payload[position:position+width],(b,rx,cols))
            position+=width
    if position>len(payload):
        raise ValueError("Incomplete effective CSI packet.")
    return decoded

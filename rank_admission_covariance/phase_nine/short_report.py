"""Quantized current CSI from original pilot observations in a closed historical span."""
import numpy as np

from sounding import decode_complex, encode_complex
from spectral_prediction import MAX_PHASE, denoise_projection, link_pencil

MODES = 4
SHAPES = ("spatial","raw","filtered")


def array_basis(history):
    """Two transmit directions for each receive antenna, shared across a subband."""
    time,rx,tx,bands = history.shape
    antenna = history.transpose(0,1,3,2).reshape(-1,tx)
    _, eigenvectors = np.linalg.eigh(antenna.conj().T @ antenna)
    end = eigenvectors[:,-2:]
    output = np.zeros((rx,tx,bands,MODES),complex)
    for receiver in range(rx):
        partial = history[:,receiver].transpose(0,2,1) @ end
        corr = (partial[:,1:]*partial[:,:-1].conj()).sum(axis=(0,1))
        rotation = np.exp(1j * np.arange(bands)[:,None] * np.angle(corr))
        output[receiver,:,:,2*receiver:2*receiver+2] = end.conj()[:,None]*rotation[None]/np.sqrt(bands)
    return output.reshape(-1,MODES)


def block_models(history,bands,mode):
    """Model and coefficients from common archived history only."""
    filtered = history
    if mode=="filtered":
        smooth = denoise_projection(history,None)
        if smooth is not None:
            z,_,basis = smooth
            filtered = (z@basis.conj().T).transpose(0,2,3,1)
    result = []
    for rb in bands:
        actual = history[...,rb].reshape(len(history),-1)
        if mode=="spatial":
            basis = array_basis(history[...,rb])
        else:
            _,_,vh = np.linalg.svd(filtered[...,rb].reshape(len(history),-1),full_matrices=False)
            basis = vh[:MODES].T
        result.append((basis,actual@basis.conj()))
    return result


def serialize(models, received, measured, blocks):
    """Encoder runs at the UE, with no instantaneous channel input outside the mask."""
    coeffs = []
    for (basis,past),rb in zip(models,blocks):
        available = measured[...,rb].ravel()
        observations = received[...,rb].ravel()[available]
        design = basis[available]
        summed_phase = (past[1:]*past[:-1].conj()).sum()
        center = past[-1] * np.exp(1j*np.clip(np.angle(summed_phase),-MAX_PHASE,MAX_PHASE))
        regularization = .055
        decoded = np.linalg.solve(design.conj().T@design+regularization*np.eye(MODES),
                                  design.conj().T@observations+regularization*center)
        coeffs.append(decoded)
    return encode_complex(np.stack(coeffs))


def apply(models, packet, blocks, shape, times, temporal):
    """Coordinator uses the archived span and bytes alone after the configured arrival."""
    report = decode_complex(packet,(len(blocks),MODES))
    output = np.zeros((len(times),*shape),complex)
    for rb,(basis,past),center in zip(blocks,models,report):
        rolled = np.r_[past,center[None]]
        correlation = (rolled[1:]*rolled[:-1].conj()).sum()
        angle = np.clip(np.angle(correlation),-MAX_PHASE,MAX_PHASE)
        later = center[None] * np.exp(1j * times[:,None] * angle)
        if temporal=="pencil":
            guess = link_pencil(past[:,None,None],center[None,None],np.r_[0.,times])[:,0,0]
            # The observed origin is kept exactly. Only the predicted innovation is blended.
            corrected = guess[1:] + (center-guess[0])[None] * np.exp(1j*times[:,None]*angle)
            later = .82*corrected + .18*later
        block = (later@basis.T).reshape(len(times),*shape[:-1],len(rb))
        output[...,rb] = block
    return output


def collect_reports(history, pilots, masks, blocks, scale, times):
    """All representations use exactly the same stage-1 measurements and actual byte budget."""
    samples = pilots.reshape(history.shape[1:])/scale
    flags = masks.reshape(history.shape[1:]).astype(bool)
    horizon = np.asarray(times)
    keys = {"spatial":("rotate",),"raw":("pencil",),"filtered":("pencil","rotate")}
    forecasts = {f"{basis}_{style}":np.empty((len(horizon),*history.shape[1:]),complex)
                 for basis,alternatives in keys.items() for style in alternatives}
    packets = {mode:[] for mode in keys}
    for u,l in np.ndindex(history.shape[1:3]):
        for basis, styles in keys.items():
            model = block_models(history[:,u,l]/scale,blocks,basis)
            on_wire = serialize(model,samples[u,l],flags[u,l],blocks)
            packets[basis].append(on_wire)
            shape = samples[u,l].shape
            for style in styles:
                forecasts[f"{basis}_{style}"][:,u,l] = apply(model,on_wire,blocks,shape,horizon,style)
    on_wire = {name:b"".join(seq) for name,seq in packets.items()}
    return {key:x.transpose(0,5,1,2,3,4) for key,x in forecasts.items()}, on_wire

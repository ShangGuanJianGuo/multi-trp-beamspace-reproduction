"""Actual archive feedback and a causal small Doppler packet."""
import numpy as np

from sounding import decode_complex,encode_complex
from spectral_prediction import MAX_PHASE


def dense_snapshot(observed):
    """Send each UE/TRP dense snapshot with its original budget and decode it."""
    restored=np.empty_like(observed,dtype=complex)
    batch=[]
    for u,l in np.ndindex(observed.shape[1:3]):
        payload=encode_complex(observed[:,u,l])
        batch.append(payload+b"\x00\x00")
        restored[:,u,l]=decode_complex(payload,observed[:,u,l].shape)
    return restored,b"".join(batch)


def past_phase(history,span,bands,scale):
    channel=np.moveaxis(history,-1,1)/scale
    estimated=np.zeros((len(bands),channel.shape[2],channel.shape[3]))
    for l,basis in enumerate(span):
        if not basis.shape[-1]:
            continue
        edges=channel[:,:,:,l]
        for b,rbs in enumerate(bands):
            y=(edges[:,rbs]@basis[b]).mean(axis=1)
            corr=(y[1:]*y[:-1].conj()).sum(axis=(0,2,3))
            estimated[b,:,l]=np.clip(np.angle(corr),-MAX_PHASE,MAX_PHASE)
    return estimated


def phase_encoding(angle):
    """Six bits per subband and UE/TRP link, with fixed scale and order."""
    mapped=np.rint((np.clip(angle,-MAX_PHASE,MAX_PHASE)+MAX_PHASE)*(63/(2*MAX_PHASE))).astype(np.uint8)
    shifts=np.arange(5,-1,-1)
    bits=np.packbits(((mapped.ravel()[:,None]>>shifts)&1).ravel()).tobytes()
    unpacked=np.unpackbits(np.frombuffer(bits,dtype=np.uint8))[:mapped.size*6].reshape(-1,6)
    values=(unpacked @ (2**shifts)).reshape(angle.shape)
    return bits,values*(2*MAX_PHASE/63)-MAX_PHASE


def observed_correction(last,earlier,reference,step):
    """Shrink a two-snapshot phase slope towards the causal archived estimate."""
    out=reference.copy()
    for l,(p,q) in enumerate(zip(earlier,last)):
        if not q.shape[-1]:
            continue
        cross=(q*p.conj()).sum(axis=(1,3,4))
        entries=q.shape[1]*q.shape[3]*q.shape[4]
        signal=0.5*(abs(p)**2+abs(q)**2).sum(axis=(1,3,4))-entries
        pwr=np.maximum(signal,1e-12)
        variance=(2*pwr+entries)/(2*pwr**2*step**2)
        rotation_delta=np.angle(cross*np.exp(-1j*reference[:,:,l]*step))/step
        out[:,:,l]+= .32**2/(.32**2+variance)*rotation_delta
    return np.clip(out,-MAX_PHASE,MAX_PHASE)


def average_repetitions(last,earlier,angle,step):
    output=[]
    for l,(p,q) in enumerate(zip(earlier,last)):
        spin=np.exp(1j*angle[:,:,l]*step)[:,None,:,None,None]
        output.append(.5*(q+spin*p))
    return output


def current_to_archive(predicted,bands,basis,measured):
    """Projection update of h(0) from quantized bytes, with causal off-span values."""
    preserved=predicted.copy()
    for l,q in enumerate(basis):
        station=preserved[:,:,l]
        for b,rbs in enumerate(bands):
            view=station[rbs]
            m=q[b]
            avg=(view@m).mean(axis=0)
            difference=(measured[l][b]-avg)@m.conj().T
            station[rbs]=view+difference[None]
    return preserved


def phase_forecast(baseline,measured,angle,times,bands,basis):
    """Use a decoded common phase slope as a second prediction hypothesis."""
    amended=baseline.copy()
    for l,q in enumerate(basis):
        station=amended[:,:,:,l,:,:q.shape[-1]]
        for b,rbs in enumerate(bands):
            value=station[:,rbs]
            relative=value-value.mean(axis=1,keepdims=True)
            spin=np.exp(1j*times[:,None,None,None]*angle[b,None,:,l,None,None])
            expected=measured[l][b][None]*spin
            station[:,rbs]=expected[:,None]+relative
    return amended

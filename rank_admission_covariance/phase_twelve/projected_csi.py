"""Causal low-dimensional CSI extrapolation and energy-matched physical actions."""
import numpy as np

from coordination import fit_beams, phy, role_mask
from hybrid_precoding import alternatives, energy, rates_and_gradient
from rate_constrained import constrained_start
from spectral_prediction import MAX_PHASE, link_pencil


def coordinates(wave, basis):
    z=np.zeros_like(wave)
    for l,span in enumerate(basis):
        z[:,l,:span.shape[-1]]=span.conj().swapaxes(-2,-1)@wave[:,l]
    return z


def transmit(wave,basis):
    w=np.zeros_like(wave)
    for l,span in enumerate(basis):
        w[:,l]=span@wave[:,l,:span.shape[-1]]
    return w


def permitted(ctx,basis):
    shape=ctx.online.roles.shape
    support=np.arange(phy.TX)[None] < np.array([q.shape[-1] for q in basis])[:,None]
    assert shape[1]==len(support)
    return role_mask(ctx) & support[None,:,:,None]


def projected_truth(channel,bands,basis):
    """Coordinate matrix from physical channels, for the separately flagged oracle only."""
    out=np.zeros_like(channel,dtype=complex)
    for l,span in enumerate(basis):
        target=out[:,:,:,l]
        origin=channel[:,:,:,l]
        for b,rows in enumerate(bands):
            target[:,rows,:,:,:span.shape[-1]]=origin[:,rows]@span[b]
    return out


def forecast_response(history, history_forecast, basis, report, bands, scale, times):
    """Update the predicted per-band center with the actually decoded t=0 report."""
    known=np.moveaxis(history,-1,1)/scale
    held=projected_truth(history_forecast,bands,basis)
    pencil=held.copy()
    rotated=held.copy()
    for l,span in enumerate(basis):
        modes=span.shape[-1]
        if not modes:
            continue
        p_out=pencil[:,:,:,l,:,:modes]
        r_out=rotated[:,:,:,l,:,:modes]
        p_in=held[:,:,:,l,:,:modes]
        archive=known[:,:,:,l]
        for b,rows in enumerate(bands):
            past=(archive[:,rows]@span[b]).mean(axis=1)
            prior=p_in[:,rows]
            anchor=report[l][b]
            aligned=np.concatenate((past,anchor[None]),axis=0)
            increments=(aligned[1:]*aligned[:-1].conj()).sum(axis=(0,2,3))
            phase=np.clip(np.angle(increments),-MAX_PHASE,MAX_PHASE)
            rotation=np.exp(1j*times[:,None,None,None]*phase[None,:,None,None])
            scalar=anchor[None]*rotation
            targeted=[]
            for u in range(phy.USERS):
                y=link_pencil(past[:,u],anchor[u],np.r_[0.,times])
                targeted.append(y[1:]+(anchor[u]-y[0])[None]*rotation[:,u])
            # Keep causal RB variation from the closed history, the packet only
            # reports its subband mean. Both designs use the identical packet.
            offset=prior-prior.mean(axis=1,keepdims=True)
            r_out[:,rows]=scalar[:,None]+offset
            p_out[:,rows]=(.82*np.stack(targeted,axis=1)+.18*scalar)[:,None]+offset
    return pencil,rotated


def positive_rank_bank(previous, ctx, span, sample, reserve, ref, estimated):
    """Use the strong Phase 6 two-seed rank search in the measured coordinates."""
    selectable=(previous.PATTERNS>0).all(axis=1)
    initial=previous.initial_waves(estimated.mean(axis=0),ctx)[selectable]
    active=previous.ACTIVE[selectable]
    bank_size,bands=initial.shape[:2]
    allowed=permitted(ctx,span)&active[:,None,None,:]
    initial=np.where(allowed[:,None],initial,0)
    fitted=fit_beams(np.tile(sample,(bank_size,1,1,1)),np.tile(reserve,(bank_size,1)),
                    initial.reshape(bank_size*bands,*initial.shape[2:]),ctx,
                    np.repeat(allowed,bands,axis=0),4.,10,.86).reshape(initial.shape)
    labels=np.broadcast_to(previous.PATTERNS[selectable,None,:],(bank_size,bands,phy.USERS))
    cap=energy(ref).sum(axis=0)
    waves=[]
    for group in (initial,fitted):
        factor=np.minimum(1,np.sqrt(cap[None]/np.maximum(energy(group).sum(axis=1),1e-30)))
        waves.extend(group*factor[:,None,:,None,None])
    return waves,list(labels)*2


def outbound(previous,ctx,basis,samples,other,reserve,anchor,estimated,service_fraction,mean_loss):
    """Select Rank 1/2 and a rate-constrained enhancement, with no realized rates available."""
    reference=coordinates(anchor,basis)
    num_bands=len(ctx.blocks)
    rank=np.full((num_bands,phy.USERS),2,dtype=np.uint8)
    extra,extra_labels=positive_rank_bank(previous,ctx,basis,samples,reserve,reference,estimated)
    pool=np.stack([reference,*extra])
    labels=np.stack([rank,*extra_labels])
    known=np.stack([rates_and_gradient(samples,samples,reserve,w,ctx.weak,2.)[1] for w in pool])
    which,solved=previous.select(known,ctx.weak,np.arange(len(pool)),service_fraction,mean_loss,energy(pool))
    band=np.arange(num_bands)
    part=pool[which,band]
    initial=alternatives(samples,samples,reserve,reference,ctx.online.roles,permitted(ctx,basis),ctx.weak)
    updated,iterations=constrained_start([samples,other],reserve,reference,initial,permitted(ctx,basis),
                                         ctx.weak,fraction=service_fraction,mean_slack=mean_loss)
    return dict(rank12=(transmit(part,basis),labels[which,band]),
                qos=(transmit(updated,basis),rank)),dict(rank_solved=solved,qos_steps=iterations,
                    rank_choice=which.tolist())

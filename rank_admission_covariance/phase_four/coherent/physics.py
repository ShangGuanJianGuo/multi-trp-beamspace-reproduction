"""Role-constrained beam directions and allocating a common layer amplitude across TRPs."""
import numpy as np
from limited_precoding import PATTERNS, phy
from spatial_policy import BOOST


def directions(channel, ctx, robust):
    # Multiple frequency samples protect against narrow nulls. Include site-local
    # leakage rows to penalize destructive cross-site cancellations that can age.
    ix=[1,4,6] if robust else [4]
    freq=channel[ctx.blocks[:,ix]]
    out=np.zeros((6,4,32,8),complex)
    adj=lambda v:v.conj().swapaxes(-2,-1)
    for u,role in enumerate(ctx.online.roles):
        count=int(role.sum())
        h=freq[:,:,:,role].transpose(0,1,2,4,3,5).reshape(6,len(ix),4,2,-1)
        own=h[:,:,u].reshape(6,2*len(ix),-1)/np.sqrt(len(ix))
        others=h[:,:,np.arange(4)!=u].reshape(6,6*len(ix),-1)/np.sqrt(len(ix))
        leak=others
        if robust and count>1:
            isolated=others.reshape(6,others.shape[1],count,32)
            separate=(isolated[:,:,None]*np.eye(count)[None,None,:,:,None]).reshape(6,-1,32*count)
            leak=np.concatenate([np.sqrt(.7)*others,np.sqrt(.3)*separate],axis=1)
        solve=np.linalg.solve(leak@adj(leak)+4*np.eye(leak.shape[1]),leak@adj(own))
        response=adj(own)-adj(leak)@solve
        metric=own@response
        _,rot=np.linalg.eigh((metric+adj(metric))*.5)
        out[:,role,:,2*u:2*u+2]=(response@rot[...,[-1,-2]]).reshape(6,count,32,2)
    return out


def form_candidates(direction,ctx,style):
    mass=(abs(direction)**2).sum(-2)
    unit=direction/np.sqrt(np.maximum(mass,1e-28))[:,:,None]
    profile=mass/np.maximum(mass.sum(1,keepdims=True),1e-25)
    bank=[]
    for boost in BOOST:
        weights=np.ones(4);weights[ctx.weak]=boost
        desire=(weights/PATTERNS).repeat(2,axis=-1)*phy.ACTIVE
        weights_at_site=ctx.online.roles.T*weights
        equal=(weights_at_site/np.maximum(weights_at_site.sum(-1,keepdims=True),1))[None]
        old=(equal/PATTERNS[:,None]).repeat(2,axis=-1)*phy.ACTIVE[:,None]
        shares=profile[:,None]*desire[None,:,None]
        if style=="per_stream":
            power=np.broadcast_to(old,(6,*old.shape))
        elif style=="site":
            power=shares/np.maximum(shares.sum(-1,keepdims=True),1e-25)
        elif style=="coherent":
            # Weighted progressive filling. Once a site is saturated freeze all
            # streams it serves, leaving other sites free to serve the remaining streams.
            power=np.zeros_like(shares)
            grow=shares.copy()
            for _ in range(4):
                used=power.sum(-1)
                speed=grow.sum(-1)
                step=np.divide(np.maximum(1-used,0),speed,out=np.full_like(speed,np.inf),where=speed>1e-12)
                first=step.min(axis=2,keepdims=True)
                first=np.where(np.isfinite(first),first,0)
                power+=grow*first[...,None]
                saturated=(power.sum(-1)>=1-1e-10)
                stop=(saturated[...,None] & (grow>1e-14)).any(axis=2,keepdims=True)
                grow=np.where(stop,0,grow)
        else:
            raise ValueError(style)
        bank.append(power)
    p=np.concatenate(bank,axis=1)
    if (p.sum(axis=-1)>1+2e-8).any() or (p<0).any():
        raise ArithmeticError("Invalid per-TRP power")
    return unit[:,None]*np.sqrt(p)[...,None,:]


def rank_scores(beams,channel,ctx):
    fields=phy.beam_fields(phy.flat_channel(channel)[:,None],beams[np.arange(48)//8])
    own,other=phy.desired_and_interference(fields)
    rate=phy.model.rates(own,other+2*phy.model.IDENTITY,"linear_mmse")
    return (rate*ctx.availability[:,-1,None,None]).reshape(6,8,-1,4).mean(axis=1)

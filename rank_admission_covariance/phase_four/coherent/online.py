"""Use the common cross-TRP layer scale to evaluate all rank/power choices on eight fields."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from study import (HERE, UTILITIES, directions, file_hash, load_upstream, old, phy, prepare,
                   read_json, write_json)
from spatial_policy import BOOST, history_modes


def close_history(history,scale,weak):
    basis,z,phase=history_modes(history/scale)
    age=1+2.25/4
    # Ordinary UEs use one shared temporal rotation per link.
    cross=(z[:,:,1:]*z[:,:,:-1].conj()).sum(axis=(2,3,4,5))
    old=z[:,:,-1] @ basis.conj().swapaxes(-1,-2)[:,:,None]
    ordinary=old*np.exp(1j*age*np.angle(cross))[:,:,None,None,None]
    # One receive user retains the predicted four transmit modes separately.
    q=basis[weak]
    lags=age+np.arange(3,-1,-1)
    pred=(z[weak]*np.exp(1j*phase[weak,:,None,None,None,:]*lags[None,:,None,None,None])).mean(axis=1)
    return ordinary.transpose(2,0,1,3,4),q,pred,np.exp(1j*phase[weak]*(age-1)),weak


def current_channel(state,ctx):
    old,q,prior,rotation,weak=state
    selected=ctx.online.roles
    h=np.where(selected[None,:,:,None,None],ctx.online.visible,old)
    current=ctx.online.visible[:,weak].transpose(1,0,2,3) @ q[:,None]
    coeff=np.where(selected[weak,:,None,None,None],.7*current*rotation[:,None,None]+.3*prior,prior)
    h[:,weak]=(coeff @ q.conj().swapaxes(-1,-2)[:,None]).transpose(1,0,2,3)
    return h


def layer_powers(d,weak,patterns):
    mass=(abs(d)**2).sum(-2)
    unit=d/np.sqrt(np.maximum(mass.sum(1,keepdims=True),1e-25))[:,:,None]
    profile=(abs(unit)**2).sum(-2)
    priorities=np.ones((len(BOOST),4))
    priorities[:,weak]=BOOST
    active=phy.ACTIVE[patterns]
    q=(priorities[:,None]/phy.model.PATTERNS[patterns]).repeat(2,axis=-1)*active
    q=q.reshape(-1,8)
    # All TRPs sharing a stream get the same amplitude. No beam solve or
    # dense candidate beam materialization is needed after this point.
    grow=np.broadcast_to(q[None],(6,*q.shape)).copy()
    p=np.zeros_like(grow)
    for _ in range(4):
        load=p @ profile.swapaxes(-1,-2)
        speed=grow @ profile.swapaxes(-1,-2)
        steps=np.divide(np.maximum(1-load,0),speed,out=np.full_like(speed,np.inf),where=speed>1e-12)
        first=steps.min(-1,keepdims=True)
        p+=grow*np.where(np.isfinite(first),first,0)
        full=(p@profile.swapaxes(-1,-2)>=1-1e-10)
        stop=(full[...,None] & (profile[:,None]*grow[:,:,None]>1e-14)).any(axis=2)
        grow=np.where(stop,0,grow)
    assert (p@profile.swapaxes(-1,-2)).max()<1+2e-8
    return unit,p


def rank_rates(channel,unit,p,ctx):
    # Compute H f once for each of eight normalized streams. For every power
    # pattern sum the 2x2 field Grams and remove a decoded layer analytically.
    field=(phy.flat_channel(channel) @ unit.reshape(6,128,8)[np.arange(48)//8]).reshape(6,8,4,2,8)
    x,y=field[:,:,:,0],field[:,:,:,1]
    grams=np.stack((abs(x)**2,abs(y)**2,(x*y.conj()).real,(x*y.conj()).imag),axis=-2)
    total=(grams.reshape(6,-1,8) @ p.swapaxes(-1,-2)).reshape(6,8,4,4,p.shape[1])
    total[:,:,:,0:2]+=3
    def determinant(m):
        return np.maximum(m[:,:,:,0]*m[:,:,:,1]-m[:,:,:,2]**2-m[:,:,:,3]**2,1e-20)
    log_total=np.log2(determinant(total))
    r=np.zeros_like(log_total)
    for layer in (0,1):
        s=np.arange(4)*2+layer
        columns=np.take_along_axis(grams,s[None,None,:,None,None],axis=-1)
        contribution=columns*p[:,:,s].transpose(0,2,1)[:,None,:,None]
        r+=log_total-np.log2(determinant(total-contribution))
    return (r*ctx.availability[:,-1].reshape(6,8,1,1)).mean(1).transpose(0,2,1)


def operate(state,ctx,name,fixed=False):
    src,robust,style,k,_=name.split("-")
    assert src=="selective" and style=="coherent"
    channel=current_channel(state,ctx)
    patterns=np.array([15]) if fixed else np.arange(16)
    unit,p=layer_powers(directions(channel,ctx,int(robust)),ctx.weak,patterns)
    rates=rank_rates(channel,unit,p,ctx)
    w,cap,ordinary=UTILITIES[int(k)]
    utility=rates.mean(-1)+w*np.minimum(rates[...,ctx.weak],cap)+ordinary*rates.min(-1)
    a=utility.argmax(-1)
    beam=unit*np.sqrt(p[np.arange(6),a])[:,None,None]
    action=16*(a//len(patterns))+patterns[a%len(patterns)]
    return action,beam


def benchmark(reference):
    from verify_result import policy
    from spatial_policy import decode_forecast
    from throughput_match import DIR,LOCK,planned
    name=read_json(LOCK)["primary"]
    _,_,frame=old.contracts()
    up,recover=load_upstream(reference,frame)
    cases=planned();times={k:[] for k in ("slow_history","dense","factorized","fixed_two")}
    beam_errors=[];channel_errors=[];numbers=[];equivalent_boosts=0
    for i in np.linspace(0,len(cases)-1,24,dtype=int):
        seed,group,path=cases[i];saved=read_json(path)
        cfg=frame if group.startswith("regular") else {**frame,"geometry":{**frame["geometry"],"spacing_m":235,"speed_mps":[1.5,5.]}}
        ctx,inputs=prepare(seed,group.split("_")[1],cfg,up,recover,include_data=False)
        scale=cfg["observations"]["csi_scale"]
        t=perf_counter();state=close_history(inputs.history,scale,ctx.weak);times["slow_history"].append(perf_counter()-t)
        ref=decode_forecast(ctx,inputs.history,scale)[0]["selective"]
        channel_errors.append(float(np.max(abs(ref-current_channel(state,ctx)))))
        t=perf_counter();a,b=policy(ctx,inputs.history,scale,name);times["dense"].append(perf_counter()-t)
        for fixed,label in ((False,"factorized"),(True,"fixed_two")):
            t=perf_counter();act,beam=operate(state,ctx,name,fixed);times[label].append(perf_counter()-t)
            key=name.replace("adaptive","rank2") if fixed else name
            np.testing.assert_array_equal(act%16,saved["schedule"][key]["rank"])
            recorded=np.asarray(saved["schedule"][key]["boost_indices"])*16+act%16
            if np.any(recorded!=act):
                from physics import form_candidates
                dense=form_candidates(directions(ref,ctx,0),ctx,"coherent")
                deviation=float(np.max(abs(dense[np.arange(6),recorded]-beam)))
                if deviation>1e-8:
                    raise AssertionError((seed,fixed,act,recorded,deviation))
                equivalent_boosts+=int((recorded!=act).sum())
                beam_errors.append(deviation)
            if not fixed:
                np.testing.assert_array_equal(a%16,act%16)
                beam_errors.append(float(np.max(abs(beam-b))))
        numbers.append(seed)
    assert max(beam_errors)<1e-8 and max(channel_errors)<1e-9
    out=dict(lock=file_hash(LOCK),cases=numbers,max_beam_error=max(beam_errors),max_channel_error=max(channel_errors),identical_beam_boost_ties=equivalent_boosts,
             time_ms={k:dict(median=float(np.median(v)*1000),p95=float(np.quantile(v,.95)*1000)) for k,v in times.items()})
    write_json(DIR/"runtime.json",out);print(out)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--upstream",type=Path,required=True)
    benchmark(cli.parse_args().upstream)

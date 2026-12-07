"""Local rank-1/2 proposals appended to the locked bank under the identical wire cap."""
import sys
import json
from pathlib import Path
import hashlib
from scale_entry import study

np, bw, cb = study.np, study.bw, study.cb


def run(scale, seed, group):
    sites,users=study.SCALES[scale]
    cfg,upstream=study.initialize(sites,users)
    view,rx,ch,prefix,refs,ctrl,prior,_,_,_=study.setup(cfg,upstream,seed,group)
    roles,weak=view.ctx.online.roles,view.ctx.weak
    tags=np.full((2,12,users),2,dtype=np.uint8)
    basis,ids,_=cb.select_trp_bases(study.BOOK,ch,roles,weak,8,prior_wave=prior)
    pilots=bw.rx.pilot_draws(seed,8,48,3,842189)
    models=study.small_models(np.asarray(ch),basis,pilots)
    service=bw.freq.port.BASE.field.trajectory.parent.guarded_references(refs,weak,(.55,.67))
    target=bw.restore.floors(service,weak)
    bank=bw.make_beamspace_bank(view,models,ch,basis,prior,tags,prefix,service,arm="locked")
    cap=cb.beamspace_packet_bits(roles,tags,8,7)
    fixed,fixed_score,_,_,_=study.solve(view,models,prior,basis,tags,prefix,refs,(.55,.67),bank,cap)
    # One coherent two-to-one eigenvector merge per UE, using the two full-port hypotheses.
    full=[bw.solver.spacetime.flatten(view,ch,part,True) for part in bw.BLOCKS]
    edited,alt_tags=bw.freq.moves.possible_edits(view,prior,tags,np.asarray(full),bw.freq.preceding.TUNING)
    new_coeff=[]; new_tags=[]
    for u in range(users):
        seed_wave=prior.copy()
        sl=slice(2*u,2*u+2)
        seed_wave[...,sl]=edited[...,sl]
        rank=tags.copy()
        rank[...,u]=alt_tags[...,u]
        new_coeff.append(bw._project_preserve_power(seed_wave,basis,view.cap))
        new_tags.append(rank)
    coeff=np.stack(new_coeff,axis=1)
    ranks=np.stack(new_tags,axis=1)
    rates=np.stack([np.stack([bw.rx.per_band(m,c,r) for c,r in zip(cs,rs)],axis=1)
                    for m,cs,rs in zip(models,coeff,ranks)])
    augmented=dict(coeffs=np.concatenate((bank["coeffs"],coeff),1),ranks=np.concatenate((bank["ranks"],ranks),1),
                   rates=np.concatenate((bank["rates"],rates),2))
    choice,status=bw.beamspace_seed_choice(view,augmented,prefix,service,8,7,cap)
    t,f=np.indices(choice.shape)
    selected=augmented["ranks"][t,choice,f]
    initial=bw.fp16_beam_round(augmented["coeffs"][t,choice,f],view.cap)
    c,score,_=bw.beamspace_optimize(view,models,initial,selected,prefix,service,study.learned.WMMSE_CFG)
    def priority(values):
        defeat=np.maximum(-bw.restore.margins(values,target),0)
        return -float(defeat.sum()+defeat[:,-1].sum()),float(values[:,weak].min())
    fallback=priority(fixed_score)>priority(score)
    if fallback:
        c,selected=fixed,tags
    out={}
    for name,weights,labels in (("locked",fixed,tags),("joint",c,selected)):
        rate,bits,_=bw.send_beamspace_packet(rx,study.BOOK,ids,weights,labels,cap)
        assert bits==cb.beamspace_packet_bits(roles,labels,8,7)<=cap
        margin=bw.restore.margins(rate[None],bw.restore.floors(ctrl[None],weak))[0]
        passed=bool(margin.min()>=-4e-7)
        out[name]=dict(rate=rate.tolist(),bits=bits,passed=passed,J=float((rate[weak]-ctrl[2,weak])*passed),
                       rank_one_cells=int((labels==1).sum()),rank_cells=int(labels.size))
    return dict(seed=seed,scale=scale,group=group,weak=weak,cap=cap,
                joint_status=status,fallback=fallback,methods=out,signature=study.signature(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    scale=sys.argv[1]
    folder=study.HERE/"rank_windows"/scale
    folder.mkdir(exist_ok=True,parents=True)
    for seed,group in study.roster():
        if seed%1000>=2:
            continue
        dest=folder/f"{seed}.json"
        if dest.exists():
            saved=json.loads(dest.read_text())
            assert saved["signature"]==study.signature() and saved["script_sha256"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            continue
        item=run(scale,seed,group)
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(item,allow_nan=False))
        tmp.replace(dest)
        print(scale,seed,flush=True)

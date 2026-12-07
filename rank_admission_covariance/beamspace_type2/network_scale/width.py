"""Fixed-rank codebook and serialized coefficient-width diagnostics on matched windows."""
import hashlib
import json
import sys
import time
from scale_entry import study

np, bw, cb, HERE = study.np, study.bw, study.cb, study.HERE
ARMS = [("type1", "os", 2, "type1")]
ARMS += [(f"{book}_{mode}_{width}", book, width, mode)
         for book,mode,widths in (("1d","energy",(6,8)),("orth","role_aware",(6,8)),
                                  ("os","energy",(4,6,8,12)),("os","role_aware",(4,6,8,12)))
         for width in widths]
ARMS += [("full_port","port",32,None)]


def solve(view, channels, models, basis, prior, rank, prefix, refs, bits, index_bits):
    weak = view.ctx.weak
    service = bw.freq.port.BASE.field.trajectory.parent.guarded_references(refs,weak,(.55,.67))
    target = bw.restore.floors(service,weak)
    bank = bw.make_beamspace_bank(view,models,channels,basis,prior,rank,prefix,service,arm="locked")
    projected = bw._project_preserve_power(prior,basis,view.cap)
    baseline = prefix+sum(3*view.post/8*bw.rx.per_band(m,c,r).mean(1)
                          for m,c,r in zip(models,projected,rank))
    choice,status = bw.beamspace_seed_choice(view,bank,prefix,service,basis.shape[-1],index_bits,bits)
    t,f = np.indices(choice.shape)
    np.testing.assert_array_equal(bank["ranks"][t,choice,f], rank)
    start = bw.fp16_beam_round(bank["coeffs"][t,choice,f],view.cap)
    coeff,score,_ = bw.beamspace_optimize(view,models,start,rank,prefix,service,study.learned.WMMSE_CFG)
    def priority(values):
        deficit = np.maximum(-bw.restore.margins(values,target),0)
        return -float(deficit.sum()+deficit[:,-1].sum()),float(values[:,weak].min())
    return (projected if priority(score)<priority(baseline) else coeff),int(status)


def run(scale, seed, group):
    sites,users = study.SCALES[scale]
    cfg,upstream = study.initialize(sites,users)
    view,rx,ch,prefix,refs,ctrl,prior,_,_,_ = study.setup(cfg,upstream,seed,group)
    rank = np.full((2,12,users),2,dtype=np.uint8)
    pilots = bw.rx.pilot_draws(seed,8,48,3,842189)
    fields = np.asarray(ch)
    roles,weak = view.ctx.online.roles,view.ctx.weak
    books = {"os":study.BOOK,"1d":cb.build_dft_1d(),"orth":cb.build_dft_2d(4,8,1,1)}
    out = {}
    for name,kind,width,mode in ARMS:
        begin = time.perf_counter()
        if kind=="port":
            basis = np.broadcast_to(np.eye(32,dtype=complex),(sites,32,32))
            index_bits = 0
        else:
            book = books[kind]
            basis,indices,_ = cb.select_trp_bases(book,fields,roles,weak,width,mode=mode,prior_wave=prior)
            index_bits = cb.codebook_index_bits(book.shape[1])
        bits = cb.beamspace_packet_bits(roles,rank,width,index_bits)
        models = study.small_models(fields,basis,pilots)
        coeff,status = solve(view,ch,models,basis,prior,rank,prefix,refs,bits,index_bits)
        if kind=="port":
            rate,wire,_ = bw.freq.send(rx,coeff,rank,bits)
        else:
            rate,wire,_ = bw.send_beamspace_packet(rx,book,indices,coeff,rank,bits)
        assert bits==wire
        m = bw.restore.margins(rate[None],bw.restore.floors(ctrl[None],weak))[0]
        passed = bool(m.min()>=-4e-7)
        out[name] = dict(rate=rate.tolist(),bits=bits,weak_se=float(rate[weak]),net_se=float(rate.mean()),
                         passed=passed,J=float((rate[weak]-ctrl[2,weak])*passed),status=status,
                         seconds=time.perf_counter()-begin)
    return dict(scale=scale,seed=seed,group=group,weak=weak,signature=study.signature(),
                script_sha256=hashlib.sha256(open(__file__,"rb").read()).hexdigest(),methods=out)


if __name__=="__main__":
    scale=sys.argv[1]
    folder=HERE/"width_windows"/scale
    folder.mkdir(parents=True,exist_ok=True)
    for seed,group in study.roster():
        if seed%1000>=2:
            continue
        path=folder/f"{seed}.json"
        if path.exists():
            saved=json.loads(path.read_text())
            assert saved["signature"]==study.signature() and saved["script_sha256"]==hashlib.sha256(open(__file__,"rb").read()).hexdigest()
            continue
        item=run(scale,seed,group)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(item,allow_nan=False))
        tmp.replace(path)
        print(scale,seed,flush=True)

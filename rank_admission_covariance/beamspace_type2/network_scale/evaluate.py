"""Audit receiver outputs and evaluate held-out federated decisions at each scale."""
import json
from concurrent.futures import ProcessPoolExecutor
import os
import sys
from pathlib import Path
from collections import Counter
from scale_entry import study
np, learned, HERE, GROUPS, PHYS = study.np, study.learned, study.HERE, study.GROUPS, study.PHYS
import torch


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2,ensure_ascii=False),encoding="utf8")
    tmp.replace(path)


def evaluate_rates(row, rates):
    weak=row["weak"]
    ctr=np.array(row["controls"])
    peers=np.arange(len(rates))!=weak
    gap=(rates[peers]-.9*ctr[:,peers].max(0)).min()
    net=rates.mean()-ctr.mean(1).max()+.02
    gain=rates[weak]-ctr[2,weak]
    return np.array([gain,gap,net])


def audit(scale):
    sites,users=study.SCALES[scale]
    folder=HERE/"windows"/scale
    roster=study.roster()
    assert {p.stem for p in folder.glob("*.json")}=={str(s) for s,g in roster}
    rows=[]
    for seed,g in roster:
        w=read(folder/f"{seed}.json")
        assert (w["seed"],w["group"],w["sites"],w["users"],w["signature"])==(seed,g,sites,users,study.signature())
        roles=np.asarray(w["roles"])
        assert roles.shape==(users,sites) and (roles.sum(1)==2).all()
        assert w["all_physical_links"]==users*sites
        assert w["dmrs_re_per_slot"]==4*users and w["sounding_re"]==[6*sites,12*sites]
        assert w["feedback_bits"]==[2*users*(32+12*2*m*12) for m in (6,12)]
        expected=sites*users+2*2*12*users+72+sites*8*7+2*12*2*2*users*8*32
        assert w["bits"]==expected
        assert np.asarray(w["controls"]).shape==(4,users)
        assert len(w["methods"])==10
        for a in w["methods"].values():
            r=np.asarray(a["rate"])
            assert r.shape==(users,) and np.isfinite(r).all() and r.min()>=0
            assert a["bits"]==expected and len(a["indices"])==sites
            for ids in a["indices"]:
                assert len(set(ids))==8 and min(ids)>=0 and max(ids)<128
            actual=evaluate_rates(w,r)
            np.testing.assert_allclose(a["actual"],actual,atol=1e-11,rtol=0)
            assert a["protected"]==bool(actual[1:].min()>=-4e-7)
        w["actions"]=[w["methods"][name] for name,*rest in learned.ACTION_MENU[:6]]
        rows.append(w)
    return rows


def learning(windows, train_budget=24):
    cfg=learned.TRAIN_CFG
    torch.set_num_threads(1)
    folds=learned.make_stratified_folds(windows,4,cfg["fold_seed"])
    assert len(set.union(*folds))==sum(map(len,folds))==len(windows)
    models={"local_moe":(learned.ctrl.BeamspacePFedMoE,"local"),
            "global_fed_mlp":(learned.ctrl.MatchedBeamspaceMLP,"global"),
            "fedper_mlp":(learned.ctrl.MatchedBeamspaceMLP,"fedper"),
            "global_fed_moe":(learned.ctrl.BeamspacePFedMoE,"global"),
            "pfedmoe":(learned.ctrl.BeamspacePFedMoE,"pfedmoe")}
    predictions={}
    for f,held in enumerate(folds):
        train=[w for g in GROUPS for w in [v for v in windows if v["group"]==g and v["seed"] not in held][:train_budget]]
        assert len(train)==train_budget*len(GROUPS)
        val=[w for w in windows if w["seed"] in held]
        x=np.asarray([a["x"] for w in train for a in w["actions"]],np.float32)
        mean=x.mean(0); std=x.std(0); std=np.where(std>1e-6,std,1.)
        by_client={g:learned._to_tensors([w for w in train if w["group"]==g],mean,std) for g in GROUPS}
        for w in val:
            predictions[w["seed"]]={}
        for key,(ctor,mode) in models.items():
            for seed in cfg["train_seeds"]:
                states=learned.ctrl.train_federated_fold(by_client,ctor,mode,cfg,int(seed+100*f))
                with torch.no_grad():
                    for g in GROUPS:
                        group=[w for w in val if w["group"]==g]
                        xv,base,_,_=learned._to_tensors(group,mean,std)
                        variants=[(key,g,False)]
                        if key=="pfedmoe":
                            variants.append(("uniform",g,True))
                            variants.extend(("swapped",other,False) for other in GROUPS if other!=g)
                        for name,client,uniform in variants:
                            net=ctor(); net.load_state_dict(states[client]); net.eval()
                            mu,lo,gate=net(xv,base,uniform=uniform)
                            for i,w in enumerate(group):
                                s=slice(6*i,6*i+6)
                                record=predictions[w["seed"]].setdefault(name,[])
                                record.append((mu[s].numpy(),lo[s].numpy()))
    decisions={}
    for w in windows:
        actions=w["actions"]
        base=np.array([a["base"] for a in actions])
        actual=np.array([a["actual"] for a in actions])
        usable=np.array([a["protected"] for a in actions])
        choose=learned.ctrl.select_closed_loop_action
        def store(k,mu,lo,idx):
            a=actions[idx]
            values=dict(action=a["name"],idx=int(idx))
            if mu is not None:
                values.update(center=mu[idx].tolist(),lower=lo[idx].tolist(),
                              mae=float(abs(mu-actual).mean()),
                              false_approval=bool(lo[idx].min()>=cfg["safety_tau"] and not a["protected"]))
            entry[k]=values
        entry={}
        for name,ensemble in predictions[w["seed"]].items():
            mu=np.mean([m for m,l in ensemble],axis=0,dtype=np.float64)
            lo=np.mean([l for m,l in ensemble],axis=0,dtype=np.float64)
            store(name,mu,lo,choose(mu,lo,cfg["safety_tau"]))
        store("physics_selector",base,base[:,1:],choose(base,base[:,1:],cfg["safety_tau"]))
        oracle=int(np.argmax(np.where(usable,actual[:,0],-np.inf))) if usable.any() else int(np.argmax(actual[:,1:].min(1)))
        store("oracle",None,None,oracle)
        decisions[w["seed"]]=entry
    return decisions, [sorted(f) for f in folds]


def stats(rows, decisions):
    rng=np.random.default_rng(20261201)
    ids=[np.array([i for i,w in enumerate(rows) if w["group"]==g]) for g in GROUPS]
    draws=np.concatenate([rng.choice(idx,(8000,len(idx))) for idx in ids],axis=1)
    def interval(x):
        b=x[draws].mean(1)
        return dict(delta=float(x.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),
                    ci3=np.quantile(b,[.025/3,1-.025/3]).tolist(),
                    ci6=np.quantile(b,[.025/6,1-.025/6]).tolist(),
                    by_group={g:float(x[ix].mean()) for g,ix in zip(GROUPS,ids)})
    records={}; summary={}
    fixed={**PHYS,**{a[0]:a[0] for a in learned.ACTION_MENU[:6]}}
    neural=list(decisions[rows[0]["seed"]])
    for name in [*fixed,*neural]:
        actions=[w["methods"][fixed[name] if name in fixed else decisions[w["seed"]][name]["action"]] for w in rows]
        pass_flags=np.array([a["protected"] for a in actions],float)
        raw=np.array([a["rate"] for a in actions]); weak=np.array([w["weak"] for w in rows])
        gain=np.array([a["actual"][0] for a in actions])
        scores=dict(J=gain*pass_flags,passed=pass_flags,weak_se=raw[np.arange(len(rows)),weak],
                    net_se=raw.mean(1),gain=gain)
        records[name]=scores
        summary[name]={k:float(v.mean()) for k,v in scores.items()}
        summary[name].update(n_pass=int(pass_flags.sum()),actions=dict(Counter(a["name"] for a in actions)),
                             weak_bottom_quartile=float(np.sort(scores["weak_se"])[:len(rows)//4].mean()))
        if name in neural and name!="oracle":
            d=[decisions[w["seed"]][name] for w in rows]
            summary[name].update(mae=float(np.mean([v["mae"] for v in d])),false_approvals=sum(v["false_approval"] for v in d))
    contrasts={}
    for l,r in [("D","A"),("B","A"),("C","A"),("D","B"),("D","C"),("D","E"),("D","Efull"),
                *(("pfedmoe",name) for name in ["D",*neural] if name!="pfedmoe")]:
        contrasts[l+"-"+r]={k:interval(records[l][k]-records[r][k]) for k in records[l]}
    contrasts["interaction"]={"J":interval(records["D"]["J"]-records["C"]["J"]-records["B"]["J"]+records["A"]["J"])}
    return summary,contrasts


def calculate(args):
    rows,budget=args
    decisions,folds=learning(rows,budget)
    summary,contrasts=stats(rows,decisions)
    return budget, summary, contrasts, decisions if budget==24 else None, folds


def main(scale):
    rows=audit(scale)
    folder=HERE/"results"; folder.mkdir(exist_ok=True)
    source=study.hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    hashes={str(w["seed"]):study.hashlib.sha256((HERE/"windows"/scale/f"{w['seed']}.json").read_bytes()).hexdigest()
            for w in rows}
    main_path,low_path=folder/f"{scale}.json",folder/f"{scale}_lowdata.json"
    if main_path.exists() and low_path.exists():
        old,low=read(main_path),read(low_path)
        if (old["evaluation_sha256"]==low.get("evaluation_sha256")==source and
            old["window_hashes"]==hashes and old["signature"]==low["signature"]==study.signature() and
            old["folds"]==low["folds"] and set(low["budgets"])=={"12","18","24"}):
            print(scale,"verified cached train/test results",flush=True)
            return
    sensitivity={}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("MULTITRP_LEARNING_WORKERS","3"))) as pool:
        for budget,sub,sub_c,chosen,split in pool.map(calculate,[(rows,b) for b in (24,12,18)]):
            if chosen is not None:
                summary,contrasts,decisions,folds=sub,sub_c,chosen,split
            assert split==folds
            sensitivity[str(budget)]=dict(summary=sub,contrasts=sub_c)
    payload=dict(scale=scale,n=len(rows),signature=study.signature(),evaluation_sha256=source,folds=folds,
                 bits=rows[0]["bits"],feedback_bits=rows[0]["feedback_bits"],summary=summary,contrasts=contrasts,
                 decisions=decisions,median_window_seconds=float(np.median([w["elapsed"] for w in rows])),
                 milp_status=dict(Counter(a["status"] for w in rows for a in w["methods"].values())),
                 window_hashes=hashes)
    write(main_path,payload)
    write(low_path,dict(signature=study.signature(),evaluation_sha256=source,folds=folds,budgets=sensitivity))
    print(scale,summary["D"],contrasts["D-Efull"]["J"],flush=True)


if __name__=="__main__":
    main(sys.argv[1])

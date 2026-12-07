"""Replay the original packets with joint angle-delay-Doppler refinement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_thirty_four"))
import physical_forecast as parent
from joint_refinement import predict,refined_link
from ray_prediction import aperture,tone
from study import file_hash,read_json,write_json

ladder = parent.ladder
experiment = ladder.experiment
phy = ladder.phy
DATA = ROOT/"development"
PROTOCOL = ROOT/"protocol.json"


def identity():
    return dict(parent=parent.identity(),manifest=file_hash(parent.DATA/"manifest.json"),
                protocol=file_hash(PROTOCOL),source=file_hash(Path(__file__)),
                fit=file_hash(ROOT/"joint_refinement.py"))


def roster():
    return [(*row[:-1],row[-1],DATA/row[-1].name) for row in parent.roster()]


def trial(item):
    reference = read_json(item[-2])
    case = ladder.setup((*item[:4],None))
    forecast,paths,improved = predict(case,ladder)
    exact = ladder.projected_truth(case.data,case.ctx.blocks,case.modes)
    chosen = ladder.solve(case,forecast)
    row = dict(seed=case.seed,group=case.group,weak=case.ctx.weak,risk=case.risk,
               target=reference["target"],wide=reference["wide"],previous=reference["new"],
               base=reference["old"],exact=reference["exact"],scores=chosen,
               nmse=ladder.cross_error(forecast,exact,case),old_nmse=reference["nmse"],
               paths=paths.tolist(),fit_improvement=improved.tolist(),budget=reference["budget"],
               cap=case.cap.tolist())
    if item[-1] is not None:
        write_json(item[-1],row)
    return row


def collect(upstream,workers):
    parent.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA/"receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt)!=proof:
        raise ValueError("Different refinement case inventory or code.")
    write_json(receipt,proof)
    items = roster()
    pending = [x for x in items if not x[-1].exists()]
    if pending:
        began = perf_counter()
        with ProcessPoolExecutor(workers,initializer=experiment.init,initargs=(upstream,)) as pool:
            for i,r in enumerate(pool.map(trial,pending),1):
                if i==1 or i%16==0 or i==len(pending):
                    print(i,len(pending),r["seed"],round(perf_counter()-began,1),flush=True)
    write_json(DATA/"manifest.json",{p.name:file_hash(p) for *_,p in items})


def read_rows():
    assert read_json(DATA/"receipt.json")==identity()
    stamps=read_json(DATA/"manifest.json")
    rows=[]
    for seed,group,*_,p in roster():
        assert file_hash(p)==stamps[p.name]
        r=read_json(p)
        assert (r["seed"],r["group"])==(seed,group)
        rows.append(r)
    return rows


def evaluate():
    rows=read_rows()
    cut=experiment.check_lock()["threshold"]
    output={}
    for geo in ("regular","shift"):
        group=[r for r in rows if r["group"].startswith(geo)]
        output[geo]={}
        for name,panel in (("all",group),("high",[r for r in group if r["risk"]>=cut[geo]])):
            weak=np.asarray([r["weak"] for r in panel])
            draws=experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]),8000,3529451)
            peer=np.arange(phy.USERS)[None]!=weak[:,None]
            score={k:np.asarray([r[k] for r in panel]) for k in ("target","wide","exact")}
            for label in ("predicted","same_bank_truth"):
                for k in ("previous","base","scores"):
                    score[f"{k}_{label}"]=np.asarray([r[k][label]["rate"] for r in panel])
            methods={}
            for label in ("scores_predicted","scores_same_bank_truth"):
                options={k:ladder.physical.design.compare(score[label],sample,weak,draws)
                         for k,sample in score.items() if k!=label}
                misses={k:int((((score[label]<.9*sample-1e-8)&peer).any(1)).sum())
                         for k,sample in score.items() if k!=label}
                methods[label]=dict(pairs=options,peer_misses=misses)
                print(geo,name,label,{k:round(options[k]["relative"]["value"]*100,2)
                                      for k in ("target","wide","previous_predicted")},flush=True)
            output[geo][name]=dict(n=len(panel),comparison=methods,
                cross_nmse=np.mean([r["nmse"] for r in panel],axis=0).tolist(),
                before_nmse=np.mean([r["old_nmse"] for r in panel],axis=0).tolist(),
                fitted_cost_reduction=float(np.mean([r["fit_improvement"] for r in panel])))
    write_json(ROOT/"results.json",dict(source=identity(),manifest=file_hash(DATA/"manifest.json"),results=output))


def synthetic():
    coordinates=aperture((48,4,8))
    a=np.stack((tone(coordinates,[-1.1,.43,1.9]),tone(coordinates,[-2.6,.29,1.18])),axis=1)
    theta=np.asarray([-.81,.69])
    fields=np.asarray([[16.+8j, 11.+9j],[11.+6j,-13.+3j]])
    past=(np.exp(1j*np.arange(-4,0)[:,None]*theta)[:,None]*fields) @ a.T
    past=past.reshape(4,2,48,32).transpose(0,1,3,2)
    modes=np.broadcast_to(np.eye(32)[:,:8],(6,32,8))
    bands=np.arange(48).reshape(6,8)
    field_at_bands = (fields @ a.T).reshape(2,48,32).transpose(1,0,2)[bands]
    report = np.einsum("bfrn,bnm->bfrm", field_at_bands, modes).mean(1)
    times=np.asarray([0.,.25,1.])
    _,prediction,_,gain=refined_link(past,report,modes,bands,times,coordinates)
    truth=((np.exp(1j*times[:,None]*theta)[:,None]*fields) @ a.T).reshape(3,2,48,32).transpose(0,2,1,3)
    error=np.linalg.norm(prediction-truth)/np.linalg.norm(truth)
    assert error < .10,(error,gain)
    print("Two-ray synthetic relative error",float(error),"objective reduction",gain,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("smoke","collect","evaluate"))
    p.add_argument("--upstream",type=Path)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    if a.action=="smoke":
        experiment.init(a.upstream)
        synthetic()
        for item in roster()[::64]:
            r=trial((*item[:-1],None))
            print(r["seed"],r["nmse"],r["old_nmse"],flush=True)
    elif a.action=="collect":
        collect(a.upstream,a.workers)
    else:
        evaluate()

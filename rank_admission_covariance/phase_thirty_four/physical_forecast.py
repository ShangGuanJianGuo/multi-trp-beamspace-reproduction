"""Score the actual received-feedback geometric forecast with the original generator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"phase_thirty_three"))
import information_ladder as ladder
from ray_prediction import aperture, phase_model, predict_link, tone
from study import file_hash, read_json, write_json

phy = ladder.phy
physical = ladder.physical
experiment = ladder.experiment
DATA = ROOT/"development"
PROTOCOL = ROOT/"protocol.json"


def identity():
    return dict(parent=ladder.identity(), manifest=file_hash(ladder.DATA/"manifest.json"),
                source=file_hash(Path(__file__)), model=file_hash(ROOT/"ray_prediction.py"),
                protocol=file_hash(PROTOCOL))


def roster():
    return [(*item[:-1],item[-1],DATA/item[-1].name) for item in ladder.roster()]


def trial(item):
    paired = read_json(item[-2])
    c = ladder.setup((*item[:-2],None))
    estimate,rank = phase_model(c,ladder.projected_truth,ladder.past_phase,
                               ladder.timing.prior.innovation_model,physical)
    reconstructed = ladder.solve(c,estimate)
    realized = ladder.projected_truth(c.data,c.ctx.blocks,c.modes)
    nmse = ladder.cross_error(estimate,realized,c)
    baseline = paired["curves"]["arrived"]
    result = dict(seed=c.seed,group=c.group,weak=c.ctx.weak,risk=c.risk,target=paired["target"],
                  wide=paired["wide"],old=baseline,new=reconstructed,
                  exact=paired["curves"]["exact_future_rb"]["same_bank_truth"]["rate"],
                  nmse=nmse,old_nmse=paired["errors"]["arrived"],paths=rank.tolist(),
                  budget=paired["budget"])
    if item[-1] is not None:
        write_json(item[-1],result)
    return result


def collect(upstream,workers):
    ladder.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA/"receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt)!=proof:
        raise ValueError("The settings are inconsistent with the saved paired trial.")
    write_json(receipt,proof)
    cases = roster()
    pending = [r for r in cases if not r[-1].exists()]
    if pending:
        started = perf_counter()
        with ProcessPoolExecutor(workers,initializer=experiment.init,initargs=(upstream,)) as pool:
            for i,r in enumerate(pool.map(trial,pending),1):
                if i==1 or i%16==0 or i==len(pending):
                    print(i,len(pending),r["seed"],round(perf_counter()-started,1),flush=True)
    write_json(DATA/"manifest.json",{p.name:file_hash(p) for *_,p in cases})


def read_rows():
    assert read_json(DATA/"receipt.json")==identity()
    hashes = read_json(DATA/"manifest.json")
    rows = []
    for seed,g,*_,p in roster():
        assert file_hash(p)==hashes[p.name]
        r = read_json(p)
        assert (r["seed"],r["group"])==(seed,g)
        rows.append(r)
    return rows


def evaluate():
    rows = read_rows()
    cut = experiment.check_lock()["threshold"]
    output = {}
    for geo in ("regular","shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        output[geo] = {}
        for name,panel in (("all",group),("high",[r for r in group if r["risk"]>=cut[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]),8000,3423387)
            peers = np.arange(phy.USERS)[None]!=weak[:,None]
            table = {k:np.asarray([r[k] for r in panel]) for k in ("target","wide","exact")}
            for mode in ("predicted","same_bank_truth"):
                for target in ("old","new"):
                    table[f"{target}_{mode}"] = np.asarray([r[target][mode]["rate"] for r in panel])
            contrast = {}
            for label in ("new_predicted","new_same_bank_truth"):
                pairs = {k:physical.design.compare(table[label],y,weak,draws)
                         for k,y in table.items() if k!=label}
                miss = {k:int((((table[label]<.9*y-1e-8)&peers).any(1)).sum())
                        for k,y in table.items() if k!=label}
                contrast[label] = dict(pairs=pairs,peer_misses=miss)
                print(geo,name,label,{k:round(pairs[k]["relative"]["value"]*100,2)
                                     for k in ("target","wide","old_predicted","old_same_bank_truth")},flush=True)
            output[geo][name] = dict(n=len(panel),comparison=contrast,
                mean_error=np.mean([r["nmse"] for r in panel],axis=0).tolist(),
                prior_mean_error=np.mean([r["old_nmse"] for r in panel],axis=0).tolist(),
                mean_modes=float(np.mean([r["paths"] for r in panel])))
    write_json(ROOT/"results.json",dict(source=identity(),manifest=file_hash(DATA/"manifest.json"),results=output))


def synthetic():
    points = aperture((48,4,8))
    source = tone(points,np.asarray([-1.2,.31,1.21])).reshape(48,32)
    spatial = np.broadcast_to(np.eye(32)[:,:8],(6,32,8))
    blocks = np.arange(48).reshape(6,8)
    phase = -.67
    a = np.asarray([14.+6j,7.+12j])
    past = np.exp(1j*np.arange(-4,0)*phase)[:,None,None,None]*source.T[None,None]*a[None,:,None,None]
    signal = (source[blocks] @ spatial).mean(1)[:,None]*a[None,:,None]
    future = np.asarray([0.,.25,1.])
    _, predict, paths = predict_link(past,signal,spatial,blocks,future,points)
    ground = np.exp(1j*future*phase)[:,None,None,None]*source[None,:,None]*a[None,None,:,None]
    error = np.linalg.norm(predict-ground)/np.linalg.norm(ground)
    assert paths==1 and error<.02, (paths,error)
    print("Single-ray synthetic relative error",float(error),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("synthetic","smoke","collect","evaluate"))
    p.add_argument("--upstream",type=Path)
    p.add_argument("--workers",type=int,default=6)
    a = p.parse_args()
    if a.action=="synthetic":
        synthetic()
    elif a.action=="smoke":
        experiment.init(a.upstream)
        synthetic()
        for tasks in roster()[::64]:
            r = trial((*tasks[:-1],None))
            print(r["seed"],r["nmse"],flush=True)
    elif a.action=="collect":
        collect(a.upstream,a.workers)
    else:
        evaluate()

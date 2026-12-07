"""Development-only selection and precommitted independent paired evaluation."""
import argparse
from math import ceil
from pathlib import Path

import numpy as np
from collect import (CONTRACT, LOCK, MODES, PROBES, ROOT, WEIGHTS, file_hash,
                     identity, old, read_json, write_json)

LEGACY = ("full_mean", "full_physical", "calibrated_calibrated")


def load(split):
    folder = ROOT/split
    receipt = read_json(folder/"receipt.json")
    expected = identity()
    if split != "development":
        expected["lock_sha256"] = file_hash(LOCK)
    assert receipt == expected
    manifest = read_json(folder/"manifest.json")
    order = [(seed, layout) for layout,(a,b) in read_json(CONTRACT)[split].items() for seed in range(a,b)]
    assert set(manifest) == {f"{s}.json" for s,_ in order}
    rows = []
    for seed,layout in order:
        path = folder/f"{seed}.json"
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert row["seed"] == seed and row["layout"] == layout
        rows.append(row)
    return rows


def tail(values):
    n = ceil(values.shape[-1]*.2)
    return np.partition(values,n-1,axis=-1)[...,:n].mean(-1)


def table(rows):
    return {name:np.asarray([r["scores"][name] for r in rows]) for name in rows[0]["scores"]}


def switch(rates, mode, rule, risks):
    if mode in LEGACY:
        return rates[mode]
    key = mode.removesuffix("_equal")
    low, high = (f"{key}_{rule[k]}" for k in ("low","high"))
    return np.where((risks<=rule["cutoff"])[:,None,None],rates[low],rates[high])


def summarize(x,weak):
    w = x[np.arange(len(x)),weak]
    return dict(mean=float(x.mean()),weak_tail=float(tail(w)),weak_mean=float(w.mean()),
                weak_p5=float(np.quantile(w,.05)),actual_worst_mean=float(x.min(-1).mean()),
                other_mean=float((x.sum()-w.sum())/(3*len(w))))


def fit():
    rows = load("development")
    rates = table(rows)
    weak = np.array([r["weak"] for r in rows])
    risks = np.array([r["risk"] for r in rows])
    mean_floor = rates["full_mean"][:,0].mean() - .02
    cuts = np.quantile(risks,[.25,.50,.75,1.])
    settings,metrics,candidates = {},{},{}
    modes = (*MODES, *(x+"_equal" for x in MODES if x not in PROBES))
    for mode in modes:
        offset = len(WEIGHTS) if mode.endswith("_equal") else 0
        trials = []
        for low in range(len(WEIGHTS)):
            for high in range(low+1):
                for cut in cuts:
                    rule=dict(low=low+offset,high=high+offset,cutoff=float(cut))
                    x=switch(rates,mode,rule,risks)[:,0]
                    s=summarize(x,weak)
                    trials.append((s["mean"]>=mean_floor, s["weak_tail"],s["mean"], low==high,rule,s))
        picked=max(trials,key=lambda t:t[:4])
        settings[mode],metrics[mode] = picked[-2:]
        candidates[mode]=trials
    best = lambda names:max(names,key=lambda m:(metrics[m]["mean"]>=mean_floor,metrics[m]["weak_tail"],metrics[m]["mean"]))
    baseline=best(("current","stale","rotate","smoothed"))
    main=best(("forecast","selective","innovation"))
    probe=best(PROBES)
    if metrics[probe]["weak_tail"]>metrics[main]["weak_tail"]+.03 and metrics[probe]["mean"]>=mean_floor:
        main=probe
    # Predesign an additional operational point against the best simple history
    # control, giving its mean rate a development cushion for transfer uncertainty.
    challenge_floor=metrics[baseline]["mean"]+.05
    challenge=max(candidates[main],key=lambda t:(t[2]>=challenge_floor,t[1] if t[2]>=challenge_floor else t[2],t[2]))
    result=dict(identity=identity(),analysis_sha256=file_hash(Path(__file__)),
                development_sha256=file_hash(ROOT/"development"/"manifest.json"),
                primary=main, strong_control=baseline, best_probe=probe, mean_floor=mean_floor,
                settings=settings,development=metrics,challenge_rule=challenge[-2],
                challenge_development=challenge[-1],challenge_floor=challenge_floor)
    if LOCK.exists() and read_json(LOCK)!=result:
        raise ValueError("Refusing to replace a different frozen policy.")
    write_json(LOCK,result)
    print("Chosen policy and strong control:",main,baseline,"development",metrics[main],metrics[baseline],flush=True)


def compare(x,y,weak,draws):
    wx,wy=(a[np.arange(len(a)),weak] for a in (x,y))
    net=(x-y).mean(-1)
    v0,v1 = tail(wy[draws]),tail(wx[draws])
    def stat(value,boot):
        return dict(value=float(value),ci95=np.quantile(boot,[.025,.975]).tolist())
    return dict(mean=stat(net.mean(),net[draws].mean(-1)),tail=stat(tail(wx)-tail(wy),v1-v0),
                relative=stat(tail(wx)/tail(wy)-1,v1/v0-1),
                weak_harm_gt_01=int((wx<wy-.1).sum()),weak_gain_gt_01=int((wx>wy+.1).sum()))


def independent():
    lock=read_json(LOCK)
    assert lock["identity"]==identity() and lock["analysis_sha256"]==file_hash(Path(__file__))
    out = {}
    for split in ("regular","shift"):
        rows=load(split)
        weak=np.array([r["weak"] for r in rows])
        risks=np.array([r["risk"] for r in rows])
        draws=old.bootstrap_indices(np.array([s["layout"] for s in rows]),8000,983634)
        rates=table(rows)
        picked={m:switch(rates,m,rule,risks) for m,rule in {**dict.fromkeys(LEGACY),**lock["settings"]}.items()}
        main=lock["primary"]
        picked["matched"]=switch(rates,main,lock["challenge_rule"],risks)
        compare_to=list(dict.fromkeys((*LEGACY,lock["strong_control"],"current","rotate","smoothed","forecast",
                                       main+"_equal" if main not in PROBES else "forecast_equal")))
        pairs=[(main,m) for m in compare_to if m!=main]
        pairs += [(m,"forecast") for m in PROBES]
        pairs += [("adaptive","fixed"),("forecast","smoothed"),("selective","rotate"),("innovation","forecast")]
        pairs += [("matched",m) for m in (*LEGACY,lock["strong_control"],"current")]
        groups={}
        for i,name in enumerate(("fixed_eight","active_layers","raw")):
            summary={m:summarize(x[:,i],weak) for m,x in picked.items()}
            differences={f"{m}/{b}":compare(picked[m][:,i],picked[b][:,i],weak,draws) for m,b in pairs}
            groups[name]=dict(metrics=summary,comparisons=differences)
        core=groups["fixed_eight"]["comparisons"]
        def passes(base):
            pair=core[f"{main}/{base}"]
            return (pair["tail"]["value"]>=.15 and pair["relative"]["value"]>=.10
                    and pair["tail"]["ci95"][0]>0 and pair["mean"]["ci95"][0]>=-.02)
        timings={k:float(np.median([r["timings"][k] for r in rows])) for k in rows[0]["timings"]}
        requests={m:float(np.mean([sum(item is not None for item in r["requests"][m]) for r in rows])) for m in PROBES}
        out[split]=dict(n=len(rows),data_sha256=file_hash(ROOT/split/"manifest.json"),groups=groups,
                        passes_old=all(passes(b) for b in LEGACY[1:]) and core[f"{main}/full_mean"]["mean"]["ci95"][0]>=-.02,
                        passes_strong=passes(lock["strong_control"]),timings=timings,mean_requests=requests)
        print(split,main,groups["fixed_eight"]["metrics"][main],"vs strong",core[f"{main}/{lock['strong_control']}"],flush=True)
    write_json(ROOT/"independent.json",dict(lock_sha256=file_hash(LOCK),results=out))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","test"))
    args=parser.parse_args()
    (fit if args.stage=="fit" else independent)()

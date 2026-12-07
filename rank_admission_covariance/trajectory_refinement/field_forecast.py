"""Fit coherent desired and cross-user field forecasts using fresh development windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

import trajectory_study as trajectory
import window_setup
from retained_history import extended_archive


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "forecast_development"
PROTOCOL = ROOT / "field_forecast_protocol.json"
read_json, write_json, file_hash = trajectory.read_json, trajectory.write_json, trajectory.file_hash
source, ladder = trajectory.source, trajectory.ladder
FORECASTS = ("coherent_rotated", "coherent_stationary", "original_rotated", "original_stationary")


def identity():
    return dict(source=file_hash(Path(__file__)), parent=trajectory.identity(),
                window=file_hash(Path(window_setup.__file__)), protocol=file_hash(PROTOCOL))


def roster():
    config = read_json(PROTOCOL)
    jobs = [(seed, group, split, DATA / f"{seed}.json") for split in ("fit", "validation")
            for group, bounds in config[split].items() for seed in range(*bounds)]
    assert len(jobs) == len({x[0] for x in jobs})
    assert not {x[0] for x in jobs}.intersection(r[0] for r in source.roster())
    return jobs


def predictors(case, archive):
    visible = source.observed(case, archive)
    forecasts, _ = source.history.four.predict(visible, ladder)
    varied = np.asarray([*forecasts, *case.estimated])
    assert varied.shape[:2] == (len(FORECASTS), 8)
    return varied


def blend(case, predictions, weights):
    """Use only four arrived predictors and the already selected link roles."""
    coefficients = np.asarray(weights).reshape(6, 2, len(FORECASTS))
    roles = case.ctx.online.roles[None, None, :, :, None, None]
    payload = sum((coefficients[:, 0, i, None, None, None, None, None] * (~roles)
                   + coefficients[:, 1, i, None, None, None, None, None] * roles) * predictions[i, 2:]
                  for i in range(len(FORECASTS)))
    return np.concatenate((predictions[0, :2], payload), axis=0)


def fields(matrices, wave, serving):
    return np.einsum("trulxd,rlds,ul->truxs", matrices, wave, serving, optimize=True)


def moments(case, prediction, actual):
    links = case.ctx.online.roles
    bands = case.ctx.blocks
    index = np.empty(len(case.sample_0), dtype=int)
    index[bands.ravel()] = np.repeat(np.arange(len(bands)), bands.shape[1])
    wave = ladder.coordinates(case.ref, case.modes)[index]
    modeled = np.stack([fields(h[2:], wave, role) for role in (~links, links) for h in prediction])
    truth = fields(actual[2:], wave, np.ones_like(links))
    own = np.arange(links.shape[0])[:, None] == np.arange(wave.shape[-1])[None] // 2
    gram, product, power = [], [], []
    for mask in (own, ~own):
        components = (modeled * mask[:, None, :]).reshape(len(modeled), len(truth), -1)
        target = (truth * mask[:, None, :]).reshape(len(truth), -1)
        center = (components[0] + components[len(FORECASTS)] +
                  components[1] + components[len(FORECASTS) + 1]) * .5
        normalizer = max(float(np.linalg.norm(center)**2), 1.)
        gram.append(np.einsum("itv,jtv->tij", components.conj(), components, optimize=True).real / normalizer)
        product.append(np.einsum("itv,tv->ti", components.conj(), target, optimize=True).real / normalizer)
        power.append(np.sum(abs(target)**2, axis=-1) / normalizer)
    return dict(gram=np.asarray(gram).tolist(), product=np.asarray(product).tolist(), power=np.asarray(power).tolist())


def trial(job):
    seed, group, split, out = job
    case = window_setup.setup(seed, group)
    archive = extended_archive(case)
    estimate = predictors(case, archive)
    exact = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
    row = dict(seed=seed, group=group, split=split, **moments(case, estimate, exact))
    if out is not None:
        write_json(out, row)
    return row


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    proof = identity()
    stamp = DATA / "receipt.json"
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The field forecast contract has changed.")
    write_json(stamp, proof)
    jobs = roster()
    missing = [j for j in jobs if not j[-1].exists()]
    if missing:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, missing), 1):
                if i == 1 or i % 8 == 0 or i == len(missing):
                    print(i, len(missing), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {j[-1].name: file_hash(j[-1]) for j in jobs})


def weights_from(rows):
    gram = np.mean(np.asarray([r["gram"] for r in rows]), axis=(0, 1))
    response = np.mean(np.asarray([r["product"] for r in rows]), axis=(0, 1))
    size = len(FORECASTS)
    start = np.full(2 * size, 1 / size)
    design = np.repeat(np.eye(2), size, axis=1)
    weights = []
    for g, p in zip(gram, response):
        cost = lambda x: float(x @ g @ x - 2 * p @ x + .002 * np.square(x - start).sum())
        grad = lambda x: 2 * (g @ x - p + .002 * (x - start))
        solution = minimize(cost, start, jac=grad, method="SLSQP", bounds=[(0., 1.)] * len(start),
                            constraints={"type": "eq", "fun": lambda x: design @ x - 1,
                                         "jac": lambda x: design},
                            options={"maxiter": 120, "ftol": 1e-11})
        assert solution.success, solution.message
        np.testing.assert_allclose(design @ solution.x, 1., atol=1e-8, rtol=0)
        weights.append(solution.x)
    return np.asarray(weights)


def score(rows, weights):
    gram = np.sum(np.asarray([r["gram"] for r in rows]), axis=0)
    response = np.sum(np.asarray([r["product"] for r in rows]), axis=0)
    power = np.sum(np.asarray([r["power"] for r in rows]), axis=0)
    e = np.einsum("ti,dtij,tj->dt", weights, gram, weights) - 2 * np.einsum("ti,dti->dt", weights, response) + power
    return (e.sum(1) / power.sum(1)).tolist()


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    samples = {"fit": [], "validation": []}
    for seed, group, split, path in roster():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (seed, group, split) == (row["seed"], row["group"], row["split"])
        samples[split].append(row)
    fit = weights_from(samples["fit"])
    variants = {"blend": fit}
    n = len(FORECASTS)
    for i, name in enumerate(FORECASTS):
        one = np.zeros(2 * n)
        one[[i, i + n]] = 1
        variants[name] = np.broadcast_to(one, fit.shape)
    variants["coherent_mean"] = (variants["coherent_rotated"] + variants["coherent_stationary"]) / 2
    output = {}
    for key, values in samples.items():
        output[key] = {}
        for scope in ("all", "regular", "shift"):
            group = values if scope == "all" else [r for r in values if r["group"].startswith(scope)]
            table = {name: score(group, weights) for name, weights in variants.items()}
            output[key][scope] = dict(n=len(group), field_nmse=table)
            print(key, scope, len(group), table, flush=True)
    write_json(ROOT / "field_forecast.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                                                weights=fit.tolist(), results=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        seed, group, _, _ = roster()[0]
        case = window_setup.setup(seed, group)
        estimate = predictors(case, extended_archive(case))
        exact = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
        row = moments(case, estimate, exact)
        w = weights_from([row])
        combined = blend(case, estimate, w)
        repeated = moments(case, np.broadcast_to(combined, estimate.shape), exact)
        one = np.zeros(2 * len(FORECASTS))
        one[[0, len(FORECASTS)]] = 1
        np.testing.assert_allclose(score([row], w), score([repeated], np.broadcast_to(one, w.shape)),
                                   atol=3e-13, rtol=0)
        print(seed, w.shape, score([row], w), flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()

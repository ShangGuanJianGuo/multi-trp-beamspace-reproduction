"""Lock a causal second-stream policy on development scenes, then test it."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from admission_policy import (GUARDED, ONLINE_METHODS, Observations, actions_from_locked_fit,
                              choose_rates, differ_from_anchor, predict_point, tail_mean,
                              train_predictor, tune_policies, weak_user_values)
from collect_candidates import (ROOT, file_hash, filename_for, inputs_receipt, list_seeds,
                                phase_one_protocol, read_json, write_json)
from decision_inputs import FEATURE_NAMES, phy


OBS_FIELDS = ("nominal", "features", "sigma_paired", "sigma_independent", "anchor", "weak")
SCORES = ("mean_effective", "weak_mean", "weak_p05", "weak_tail", "all_ue_p05")


def load_panel(folder, protocol, split):
    rows, hashes = [], {}
    for seed, layout in list_seeds(protocol, split):
        path = filename_for(folder, split, layout, seed)
        with np.load(path, allow_pickle=False) as stream:
            row = {name: stream[name] for name in stream.files}
        assert str(row["layout"]) == layout and int(row["seed"]) == seed
        assert row["nominal"].shape == row["actual_eff"].shape == row["actual_raw"].shape
        assert row["features"].shape == (*row["nominal"].shape, len(FEATURE_NAMES))
        assert int(row["cpi_bits"]) == row["nominal"].shape[0] * 40 * row["accepted_edges"].sum()
        assert not (row["accepted_edges"] & row["roles"]).any()
        assert np.all(row["actual_eff"] >= 0) and np.all(row["actual_eff"] <= row["actual_raw"] + 1e-10)
        assert all(np.all(np.isfinite(row[key])) for key in OBS_FIELDS + ("actual_eff", "actual_raw"))
        assert np.all(row["nominal"][np.arange(len(row["anchor"])), row["anchor"]].mean(axis=-1)
                      >= row["nominal"].mean(axis=-1).max(axis=-1) - 2e-10)
        rows.append(row)
        hashes[str(path.relative_to(folder)).replace("\\", "/")] = file_hash(path)
    return {name: np.stack([row[name] for row in rows]) for name in rows[0]}, hashes


def observations(bank):
    return Observations(*(bank[k] for k in OBS_FIELDS))


def policy_sources():
    return {p.name: file_hash(p) for p in (ROOT / "admission_policy.py", Path(__file__))}


def fit_model(args, protocol):
    if args.fit.exists():
        raise ValueError("The selection is already locked. Use evaluate.")
    train, train_hashes = load_panel(args.bank, protocol, "train")
    validate, validation_hashes = load_panel(args.bank, protocol, "validation")
    observed, valid = observations(train), observations(validate)
    predictor = train_predictor(observed, train["actual_eff"], valid, validate["actual_eff"], protocol["ridge"])
    policies, reference = tune_policies(observed, valid, validate["actual_eff"], predictor, protocol["tuning"])
    locked = dict(protocol_sha256=file_hash(args.protocol), candidate_receipt_sha256=file_hash(args.bank / "receipt.json"),
                  source_sha256=policy_sources(), predictor=predictor, policies=policies,
                  validation_baseline=reference, validation_selection=protocol["tuning"],
                  dataset_sha256={**train_hashes, **validation_hashes},
                  counts=dict(train=len(train["seed"]), validation=len(validate["seed"])))
    args.fit.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.fit, locked)
    print(f"Locked using {locked['counts']}; nominal validation RMSE {predictor['nominal_validation_rmse']:.6f}, "
          f"point calibration RMSE {predictor['validation_rmse']:.6f}")
    for name, value in policies.items():
        print(name, value)


def bootstrap_indices(layout, draws, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(layout == h) for h in sorted(set(layout))]
    return np.concatenate([rng.choice(g, size=(draws, len(g)), replace=True) for g in groups], axis=-1)


def method_stats(raw, effective, weak, actions, panel, frame, tail):
    we = weak_user_values(effective, weak)
    ranks = phy.model.PATTERNS[actions]
    nrb = frame["grid"]["rbs"] // frame["grid"]["subbands"]
    dl_pilots = ranks.sum(axis=(1, 2)) * frame["observations"]["dmrs_repetitions_per_layer"] * nrb
    forwarded = np.einsum("nbv,nvl->nbl", ranks, panel["roles"].astype(int)).sum(axis=(1, 2))
    beams = 64 * frame["grid"]["tx"] * forwarded
    return dict(mean_raw=float(raw.mean()), mean_effective=float(effective.mean()), weak_mean=float(we.mean()),
                weak_p05=float(np.quantile(we, .05)), weak_tail=float(tail_mean(we, tail)),
                all_ue_p05=float(np.quantile(effective, .05)), rank2_fraction=float(np.mean(ranks == 2)),
                dl_dmrs_re_per_slot=float(dl_pilots.mean()), cpi_source_bits=float(panel["cpi_bits"].mean()),
                fronthaul_beam_bits_per_interval=float(beams.mean()), extra_online_feedback_bits=0)


def paired_stats(ours, ref, weak, sample, harm, tail):
    new_weak, old_weak = (weak_user_values(v, weak) for v in (ours, ref))
    diff = ours - ref
    network = diff.mean(axis=-1)
    weak_change = new_weak - old_weak
    weak_pair = (new_weak[sample], old_weak[sample])
    all_pair = [v[sample].reshape(sample.shape[0], -1) for v in (ours, ref)]
    by_metric = {
        "mean_effective": (network.mean(), network[sample].mean(axis=1)),
        "weak_mean": (weak_change.mean(), weak_change[sample].mean(axis=1)),
        "weak_p05": (np.quantile(new_weak, .05) - np.quantile(old_weak, .05),
                     np.quantile(weak_pair[0], .05, axis=-1) - np.quantile(weak_pair[1], .05, axis=-1)),
        "weak_tail": (tail_mean(new_weak, tail) - tail_mean(old_weak, tail),
                     tail_mean(weak_pair[0], tail) - tail_mean(weak_pair[1], tail)),
        "all_ue_p05": (np.quantile(ours, .05) - np.quantile(ref, .05),
                      np.quantile(all_pair[0], .05, axis=-1) - np.quantile(all_pair[1], .05, axis=-1)),
    }
    data = {key: dict(delta=float(delta), ci95=np.quantile(draw, [.025, .975]).tolist())
            for key, (delta, draw) in by_metric.items()}
    return dict(**data, weak_harmed=int((weak_change < -harm).sum()), weak_helped=int((weak_change > harm).sum()),
                mean_better=int((network > 1e-9).sum()), mean_worse=int((network < -1e-9).sum()))


def summarize_split(panel, fitted, protocol, frame):
    observed = observations(panel)
    # Run the online methods before using any of the stored labels.
    actions = actions_from_locked_fit(observed, fitted)
    y = panel["actual_eff"]
    actions["offline_oracle_mean"] = y.mean(axis=-1).argmax(axis=-1)
    values = {method: choose_rates(y, selected).mean(axis=1) for method, selected in actions.items()}
    tail = protocol["tuning"]["weak_tail_fraction"]
    e = protocol["evaluation"]
    sample = bootstrap_indices(panel["layout"], e["bootstrap_draws"], e["seed"])
    report = {}
    for name, chosen in actions.items():
        report[name] = method_stats(choose_rates(panel["actual_raw"], chosen).mean(axis=1),
                                    values[name], observed.weak, chosen, panel, frame, tail)
        report[name]["scenes_changed"] = int(np.any(chosen != observed.anchor, axis=1).sum())
        report[name]["subbands_changed"] = int((chosen != observed.anchor).sum())
    comparisons = [(m, "baseline") for m in actions if m != "baseline"]
    comparisons += [("paired_risk", b) for b in ("nominal_guard", "point_guard", "unpaired_risk",
                     "paired_zero_penalty", "paired_independent_penalty")]
    pairwise = {f"{m}__minus__{b}": paired_stats(values[m], values[b], observed.weak, sample,
                                                 e["weak_harm_threshold"], tail) for m, b in comparisons}
    labels_delta = differ_from_anchor(y, observed.anchor)
    nominal_error = differ_from_anchor(observed.nominal, observed.anchor) - labels_delta
    fitted_error = predict_point(observed, fitted["predictor"]) - labels_delta
    coupled = weak_user_values(observed.sigma_paired, observed.weak)
    uncoupled = weak_user_values(observed.sigma_independent, observed.weak)
    positive = uncoupled > 1e-12
    risk_signal = np.max(coupled, axis=(1, 2)) > 1e-12
    diagnostics = dict(nominal_pair_rmse=float(np.sqrt(np.mean(nominal_error**2))),
                       weighted_pair_rmse=float(np.sqrt(np.mean(fitted_error**2))),
                       weak_cpi_risk_scenes=int(risk_signal.sum()),
                       nonzero_cpi_scenes=int((panel["cpi_bits"] > 0).sum()),
                       active_comparisons=int(positive.sum()),
                       paired_sigma_smaller=int((coupled[positive] < uncoupled[positive]).sum()),
                       paired_sigma_larger=int((coupled[positive] > uncoupled[positive]).sum()),
                       weak_sigma_mean_on_active=float(coupled[positive].mean()) if positive.any() else 0.0)
    rows = [dict(seed=int(seed), layout=str(panel["layout"][i]), weak=int(observed.weak[i]),
                 cpi_bits=int(panel["cpi_bits"][i]), cpi_digest=str(panel["cpi_digest"][i]),
                 rank_actions={m: a[i].tolist() for m, a in actions.items()},
                 effective_ue_rates={m: v[i].tolist() for m, v in values.items()})
            for i, seed in enumerate(panel["seed"])]
    return dict(scenes=len(panel["seed"]), summary=report, comparisons=pairwise, diagnostics=diagnostics, rows=rows)


def evaluate_model(args, protocol, frame):
    if args.output.exists():
        raise ValueError("This evaluation is already recorded.")
    fitted = read_json(args.fit)
    if (fitted["source_sha256"] != policy_sources() or fitted["protocol_sha256"] != file_hash(args.protocol)
        or fitted["candidate_receipt_sha256"] != file_hash(args.bank / "receipt.json")):
        raise ValueError("Locked policy does not match the evaluation inputs.")
    manifest = read_json(args.bank / "manifest.json")
    if manifest["receipt_sha256"] != fitted["candidate_receipt_sha256"]:
        raise ValueError("The bank changed since the fit.")
    if any(file_hash(args.bank / name) != h or manifest["evidence_sha256"][name] != h
           for name, h in fitted["dataset_sha256"].items()):
        raise ValueError("The development data changed after selection.")
    by_split, test_hashes = {}, {}
    for kind in ("test", "shift"):
        panel, hashes = load_panel(args.bank, protocol, kind)
        assert all(manifest["evidence_sha256"][name] == h for name, h in hashes.items())
        assert not set(hashes) & set(fitted["dataset_sha256"])
        by_split[kind] = summarize_split(panel, fitted, protocol, frame)
        test_hashes.update(hashes)
    result = dict(fit_sha256=file_hash(args.fit), bank_sha256=file_hash(args.bank / "manifest.json"),
                  test_data_sha256=test_hashes, study_protocol=protocol, source_sha256=policy_sources(), results=by_split)
    write_json(args.output, result)
    for name, group in by_split.items():
        print(name, group["scenes"], "scenes")
        for method in (*ONLINE_METHODS, "offline_oracle_mean"):
            s = group["summary"][method]
            print(f"  {method:27} mean={s['mean_effective']:.6f} weak_p05={s['weak_p05']:.6f} "
                  f"weak_tail={s['weak_tail']:.6f} changed={s['scenes_changed']}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("fit", "evaluate"), required=True)
    cli.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    cli.add_argument("--bank", type=Path, default=ROOT / "candidate_bank")
    cli.add_argument("--fit", type=Path, default=ROOT / "locked_policy.json")
    cli.add_argument("--output", type=Path, default=ROOT / "method_results.json")
    args = cli.parse_args()
    protocol = read_json(args.protocol)
    frame = phase_one_protocol(protocol)
    if read_json(args.bank / "receipt.json")["inputs"] != inputs_receipt(args.protocol):
        raise ValueError("The candidate bank and executable sources differ.")
    if args.stage == "fit":
        fit_model(args, protocol)
    else:
        evaluate_model(args, protocol, frame)


if __name__ == "__main__":
    main()

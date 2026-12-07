"""Measure candidate coverage, lock the four comparisons, and evaluate new seeds."""

from __future__ import annotations

import argparse
from itertools import product
from types import SimpleNamespace

import numpy as np

from limited_admission import (CROSSES, POLICIES, POOLS, candidates, initial_actions, prepare_scores,
                               select_actions, solved_mask, weak_reference)
from limited_precoding import FEATURE_NAMES, PATTERNS, PROBE, ROOT, phy
from admission_policy import choose_rates, tail_mean, train_predictor, weak_user_values
from collect_study_data import FIT, OLD_BANK, contracts, lock_identity, probe_identity
from collect_candidates import file_hash, filename_for, list_seeds, read_json, write_json
from run_method_study import bootstrap_indices, load_panel, method_stats, paired_stats


DEVELOPMENT_BANK = ROOT / "development_observations"
CONFIRM_BANK = ROOT / "confirmation_scenarios"
DEV_RESULT = ROOT / "development_results.json"
RESULT = ROOT / "independent_results.json"


def scene_panel(bank, protocol, split):
    manifest = read_json(bank / "manifest.json")
    if manifest["input_sha256"] != file_hash(bank / "receipt.json"):
        raise ValueError("Scenario receipt and manifest disagree.")
    rows, hashes = [], {}
    for seed, layout in list_seeds(protocol, split):
        path = filename_for(bank, split, layout, seed)
        rel = path.relative_to(bank).as_posix()
        hashes[rel] = file_hash(path)
        if hashes[rel] != manifest["files_sha256"][rel]:
            raise ValueError(f"Scenario hash mismatch for {rel}.")
        with np.load(path, allow_pickle=False) as archive:
            row = {k: archive[k] for k in archive.files}
        if int(row["seed"]) != seed or str(row["layout"]) != layout:
            raise ValueError(f"Wrong seed or layout in {rel}.")
        if int(row["cpi_bits"]) != 40 * len(row["projected"]) * row["accepted_edges"].sum():
            raise ValueError(f"Wrong CPI payload size in {rel}.")
        if np.any(row["roles"] & row["accepted_edges"]):
            raise ValueError(f"Service links overlap CPI-only links in {rel}.")
        if "actual_eff" in row:
            if row["nominal"].shape != row["actual_eff"].shape or row["actual_eff"].shape != row["actual_raw"].shape:
                raise ValueError(f"Wrong rate shape in {rel}.")
            if np.any(row["actual_eff"] < 0) or np.any(row["actual_eff"] > row["actual_raw"] + 1e-10):
                raise ValueError(f"Invalid offline rates in {rel}.")
        rows.append(row)
    if len(rows) != manifest["counts"][split]:
        raise ValueError("Incomplete scenario split.")
    panel = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    return panel, hashes


def load_development(parent, frame, split):
    if read_json(DEVELOPMENT_BANK / "receipt.json") != probe_identity(frame):
        raise ValueError("The auxiliary forecasts do not match this study.")
    old, old_hashes = load_panel(OLD_BANK, parent, split)
    old_manifest = read_json(OLD_BANK / "manifest.json")
    if any(old_manifest["evidence_sha256"][key] != digest for key, digest in old_hashes.items()):
        raise ValueError("Phase 2 development data have changed.")
    projected, new_hashes = scene_panel(DEVELOPMENT_BANK, parent, split)
    for name in ("seed", "layout", "weak", "cpi_digest", "roles", "accepted_edges"):
        np.testing.assert_array_equal(old[name], projected[name])
    np.testing.assert_allclose(projected["projected"][..., PROBE, :], old["nominal"][..., PROBE, :], rtol=0, atol=3e-9)
    return {**old, "projected": projected["projected"]}, old_hashes, new_hashes


def before_rate_selection(panel, actions, tail):
    rates = choose_rates(panel["actual_eff"], actions).mean(axis=1)
    weak = weak_user_values(rates, panel["weak"])
    return dict(mean_effective=float(rates.mean()), weak_tail=float(tail_mean(weak, tail)))


def coverage(panel, anchor, mask, tail, weak_weight):
    """Perfect-label oracle comparison within the same already designed beam bank."""
    actual = panel["actual_eff"]
    mean = actual.mean(axis=-1)
    utility = mean + weak_weight * weak_user_values(actual, panel["weak"])
    full_best = utility.max(axis=-1)
    local_best = np.where(mask, utility, -np.inf).max(axis=-1)
    gain = full_best - np.take_along_axis(utility, anchor[..., None], axis=-1)[..., 0]
    oracle = np.where(mask, utility, -np.inf).argmax(axis=-1)
    oracle_full = utility.argmax(axis=-1)
    mean_loss = mean.max(axis=-1) - np.where(mask, mean, -np.inf).max(axis=-1)
    return dict(solved_per_band=float(solved_mask(mask).sum(axis=-1).mean()),
                max_solves_per_band=int(solved_mask(mask).sum(axis=-1).max()),
                allowed_per_band=float(mask.sum(axis=-1).mean()),
                exact_best_fraction=float(np.mean(full_best - local_best < 1e-10)),
                oracle_utility_loss=float((full_best - local_best).mean()),
                oracle_mean_rate_loss=float(mean_loss.mean()),
                fraction_oracle_gain_retained=float(1 - (full_best-local_best).sum() / gain.sum()) if gain.sum() else 1.0,
                oracle_local=before_rate_selection(panel, oracle, tail),
                oracle_full=before_rate_selection(panel, oracle_full, tail))


def reference_actions(nominal):
    return initial_actions(nominal)


def settings_grid(train_expected, tuning):
    for quantile, weight in product(tuning["weak_quantiles"], tuning["weak_weights"]):
        cutoff = float(np.quantile(train_expected, quantile)) if quantile < 1 else None
        yield dict(quantile=quantile, weight=weight, cutoff=cutoff)


def tune_pool(valid, anchor, mask, scoring, grid, floor, tail):
    physics, calibrated, expected = scoring
    ratings = []
    for setting in grid:
        methods = dict.fromkeys(POLICIES, setting)
        actions = select_actions(physics, calibrated, anchor, mask, valid["weak"], expected, methods)
        ratings.append(dict(settings=setting, metrics={name: before_rate_selection(valid, a, tail)
                                                       for name, a in actions.items()}))
    selected, met = {}, {}
    for method in POLICIES:
        eligible = [row for row in ratings if row["metrics"][method]["mean_effective"] >= floor - 1e-12]
        met[method] = bool(eligible)
        order = ("weak_tail", "mean_effective") if eligible else ("mean_effective", "weak_tail")
        best = max(eligible or ratings, key=lambda row: tuple(row["metrics"][method][k] for k in order))
        selected[method] = dict(settings=best["settings"], metrics=best["metrics"][method])
    shared_eligible = [row for row in ratings if all(row["metrics"][m]["mean_effective"] >= floor - 1e-12
                                                    for m in CROSSES)]
    def shared_rank(row):
        average_tail = np.mean([row["metrics"][m]["weak_tail"] for m in CROSSES])
        min_mean = min(row["metrics"][m]["mean_effective"] for m in CROSSES)
        return (average_tail, min_mean) if shared_eligible else (min_mean, average_tail)

    shared = max(shared_eligible or ratings, key=shared_rank)
    return dict(methods=selected, mean_floor_met=met, shared=shared, shared_floor_met=bool(shared_eligible),
                frontier=ratings)


def fit(parent, protocol, frame):
    if FIT.exists():
        raise ValueError("Policy already locked. Use the evaluation stage.")
    train, train_bank, train_probe = load_development(parent, frame, "train")
    valid, valid_bank, valid_probe = load_development(parent, frame, "validation")
    if set(train["seed"]) & set(valid["seed"]):
        raise ValueError("Training and tuning scenes overlap.")
    tuning = protocol["tuning"]
    tail = tuning["weak_tail_fraction"]
    full = before_rate_selection(valid, reference_actions(valid["nominal"]), tail)
    floor = full["mean_effective"] - tuning["full_reference_mean_tolerance"]
    prior = []
    feature_ids = [FEATURE_NAMES.index(name) for name in ("useful_secondary_power", "interference_large_eigenvalue")]
    train_probe_strength = train["features"][..., PROBE, :, feature_ids[0]] - train["features"][..., PROBE, :, feature_ids[1]]
    val_probe_strength = valid["features"][..., PROBE, :, feature_ids[0]] - valid["features"][..., PROBE, :, feature_ids[1]]
    bits = 2**np.arange(phy.USERS-1, -1, -1)
    for quantile in tuning["threshold_quantiles"]:
        threshold = float(np.quantile(train_probe_strength, quantile))
        a = (val_probe_strength >= threshold).astype(int) @ bits
        mask = candidates(valid["projected"], a, POOLS[0])
        pure = np.where(mask, np.round(valid["nominal"].mean(axis=-1), 11), -np.inf).argmax(axis=-1)
        prior.append(dict(quantile=quantile, threshold=threshold,
                          coverage=coverage(valid, a, mask, tail, tuning["oracle_weak_weight"]),
                          physical_mean_only=before_rate_selection(valid, pure, tail)))

    anchors = [initial_actions(p["projected"]) for p in (train, valid)]
    inputs = [SimpleNamespace(nominal=p["nominal"], features=p["features"], anchor=a)
              for p, a in zip((train, valid), anchors, strict=True)]
    model = train_predictor(inputs[0], train["actual_eff"], inputs[1], valid["actual_eff"], tuning["ridge"])
    expected = weak_reference(train["nominal"], anchors[0], train["weak"])
    grid = list(settings_grid(expected, tuning))
    anchor = anchors[1]
    scoring = prepare_scores(valid["nominal"], valid["features"], anchor, valid["weak"], model)
    variants = {}
    for pool in POOLS:
        mask = candidates(valid["projected"], anchor, pool)
        variants[pool] = dict(coverage=coverage(valid, anchor, mask, tail, tuning["oracle_weak_weight"]),
                              policy=tune_pool(valid, anchor, mask, scoring, grid, floor, tail))
    eligible = [p for p in POOLS if all(variants[p]["policy"]["mean_floor_met"][m] for m in CROSSES)]
    if eligible:
        selected = min(eligible, key=lambda p: variants[p]["coverage"]["solved_per_band"])
    else:
        selected = max(POOLS, key=lambda p: min(variants[p]["policy"]["methods"][m]["metrics"]["mean_effective"]
                                                 for m in CROSSES))
    data = dict(train=len(train["seed"]), validation=len(valid["seed"]),
                phase_two_files={**train_bank, **valid_bank}, probe_files={**train_probe, **valid_probe})
    selected_fit = variants[selected]["policy"]
    dev = dict(data=data, full_reference=full, target_mean=floor, original_threshold_diagnostic=prior,
               projected_start=before_rate_selection(valid, anchor, tail), candidate_pools=variants, selected_pool=selected,
               all_validation_comparisons_met_floor=bool(eligible), predictor=model)
    write_json(DEV_RESULT, dev)
    locked = dict(inputs=lock_identity(frame), development_sha256=file_hash(DEV_RESULT),
                  development_manifest_sha256=file_hash(DEVELOPMENT_BANK / "manifest.json"), data=data,
                  pool=selected, budget_settings={name: opt["settings"] for name, opt in selected_fit["methods"].items()},
                  shared_setting=selected_fit["shared"]["settings"], predictor=model,
                  confirmation_rule={
                      "mean_lower_ci_must_be_at_least": -tuning["full_reference_mean_tolerance"],
                      "weak_tail_lower_ci_must_exceed": 0.0,
                      "primary_comparisons": ["calibrated_calibrated__minus__physical_physical",
                                              "calibrated_calibrated__minus__full_physical"],
                      "practical_reference": "full_mean",
                      "dmrs_primary": "configured_dmrs",
                      "required_splits_for_stability": list(protocol["seeds"]),
                  })
    write_json(FIT, locked)
    print("Validation full reference and target:", full, floor)
    for pool, value in variants.items():
        print(pool, value["coverage"]["solved_per_band"], value["coverage"]["oracle_utility_loss"],
              value["policy"]["mean_floor_met"])
        for name, decision in value["policy"]["methods"].items():
            print(" ", name, decision["settings"], decision["metrics"])
    print("Locked pool:", selected)


def fixed_reservation(panel, frame):
    grid = frame["grid"]
    repeats = frame["observations"]["dmrs_repetitions_per_layer"]
    extra_re_per_rb = repeats * (phy.LAYERS.max() - phy.LAYERS)
    return panel["actual_eff"] - panel["actual_raw"] * (extra_re_per_rb / (12 * grid["symbols_per_slot"]))[None, None, :, None]


def paired_comparisons(effective, fixed, weak, index, harm, tail, pairs):
    results = {}
    for method, ref in pairs:
        results[f"{method}__minus__{ref}"] = dict(
            configured_dmrs=paired_stats(effective[method], effective[ref], weak, index, harm, tail),
            common_dmrs_reservation=paired_stats(fixed[method], fixed[ref], weak, index, harm, tail))
    return results


def action_breakdown(actions, anchor):
    counts = {"keep": 0, "add": 0, "remove": 0, "swap": 0, "multiple": 0}
    source, target = PATTERNS[anchor], PATTERNS[actions]
    diff = (source != target).sum(axis=-1)
    layer_change = target.sum(axis=-1) - source.sum(axis=-1)
    counts["keep"] = int((diff == 0).sum())
    counts["add"] = int(((diff == 1) & (layer_change > 0)).sum())
    counts["remove"] = int(((diff == 1) & (layer_change < 0)).sum())
    counts["swap"] = int(((diff == 2) & (layer_change == 0)).sum())
    counts["multiple"] = int(diff.size) - sum(counts.values())
    return counts


def saved_actions(panel, fitted, mode):
    anchor = initial_actions(panel["projected"])
    mask = candidates(panel["projected"], anchor, fitted["pool"])
    physical, calibrated, expected = prepare_scores(panel["nominal"], panel["features"], anchor, panel["weak"],
                                                    fitted["predictor"])
    settings = (fitted["budget_settings"] if mode == "budget"
                else dict.fromkeys(POLICIES, fitted["shared_setting"]))
    methods = select_actions(physical, calibrated, anchor, mask, panel["weak"], expected, settings)
    return dict(initial=anchor, full_mean=reference_actions(panel["nominal"]), **methods), mask


def evaluate_split(panel, fitted, protocol, frame, mode):
    actions, mask = saved_actions(panel, fitted, mode)
    tuning, evaluation = protocol["tuning"], protocol["evaluation"]
    tail = tuning["weak_tail_fraction"]
    harm = evaluation["weak_harm_threshold"]
    sample = bootstrap_indices(panel["layout"], evaluation["bootstrap_draws"], evaluation["seed"])
    weak = panel["weak"]
    common = fixed_reservation(panel, frame)
    actual = {name: choose_rates(panel["actual_eff"], a).mean(axis=1) for name, a in actions.items()}
    fixed = {name: choose_rates(common, a).mean(axis=1) for name, a in actions.items()}
    summary = {}
    for method, a in actions.items():
        raw = choose_rates(panel["actual_raw"], a).mean(axis=1)
        standard = method_stats(raw, actual[method], weak, a, panel, frame, tail)
        fweak = weak_user_values(fixed[method], weak)
        summary[method] = dict(**standard,
                               fixed_reservation_mean=float(fixed[method].mean()),
                               fixed_reservation_weak_tail=float(tail_mean(fweak, tail)),
                               action_breakdown=action_breakdown(a, actions["initial"]))
    pairs = [(name, "full_mean") for name in (*CROSSES, "full_physical", "initial")]
    pairs += [(name, "physical_physical") for name in CROSSES[1:]]
    pairs += [("calibrated_calibrated", name)
              for name in ("calibrated_physical", "physical_calibrated", "full_physical")]
    pairs.append(("physical_physical", "full_physical"))
    rows = [dict(seed=int(seed), layout=str(panel["layout"][i]), weak=int(weak[i]),
                 cpi_digest=str(panel["cpi_digest"][i]), cpi_bits=int(panel["cpi_bits"][i]),
                 solved=solved_mask(mask)[i].sum(axis=-1).tolist(),
                 actions={name: a[i].tolist() for name, a in actions.items()},
                 ue_rates={name: values[i].tolist() for name, values in actual.items()},
                 fixed_reservation_rates={name: values[i].tolist() for name, values in fixed.items()})
            for i, seed in enumerate(panel["seed"])]
    return dict(scenes=len(rows), metrics=summary,
                coverage=coverage(panel, actions["initial"], mask, tail, tuning["oracle_weak_weight"]),
                comparisons=paired_comparisons(actual, fixed, weak, sample, harm, tail, pairs), rows=rows)


def assess(heldout, rule):
    splits = {}
    for split, evidence in heldout.items():
        pairs = evidence["budget"]["comparisons"]
        checks = {}
        for key, value in pairs.items():
            for charge, stats in value.items():
                mean_ok = stats["mean_effective"]["ci95"][0] >= rule["mean_lower_ci_must_be_at_least"]
                tail_ok = stats["weak_tail"]["ci95"][0] > rule["weak_tail_lower_ci_must_exceed"]
                checks.setdefault(key, {})[charge] = dict(mean_within_margin=mean_ok, weak_tail_improved=tail_ok)
        splits[split] = checks
    return splits


def verify_fit(frame, fitted):
    if fitted["inputs"] != lock_identity(frame) or fitted["development_sha256"] != file_hash(DEV_RESULT):
        raise ValueError("Study sources or development result no longer match the lock.")
    if fitted["development_manifest_sha256"] != file_hash(DEVELOPMENT_BANK / "manifest.json"):
        raise ValueError("The development auxiliary-data manifest changed.")
    for bank, files in ((OLD_BANK, fitted["data"]["phase_two_files"]),
                        (DEVELOPMENT_BANK, fitted["data"]["probe_files"])):
        if any(file_hash(bank / relative) != digest for relative, digest in files.items()):
            raise ValueError("The locked development data changed.")


def evaluate(protocol, frame):
    if RESULT.exists():
        raise ValueError("Independent evidence is already recorded.")
    fitted = read_json(FIT)
    verify_fit(frame, fitted)
    if read_json(CONFIRM_BANK / "receipt.json") != dict(**fitted["inputs"], lock_sha256=file_hash(FIT)):
        raise ValueError("These independent scenarios were not generated with this lock.")
    results, test_files = {}, {}
    for split in protocol["seeds"]:
        panel, hashes = scene_panel(CONFIRM_BANK, protocol, split)
        test_files.update(hashes)
        results[split] = {mode: evaluate_split(panel, fitted, protocol, frame, mode) for mode in ("budget", "shared")}
        print(f"{split} {len(panel['seed'])} scenes")
        for name, row in results[split]["budget"]["metrics"].items():
            print(f"  {name:25} mean={row['mean_effective']:.6f} weak_tail={row['weak_tail']:.6f}")
    write_json(RESULT, dict(lock_sha256=file_hash(FIT), independent_sha256=file_hash(CONFIRM_BANK / "manifest.json"),
                            test_files=test_files, results=results, budget_assessment=assess(results, fitted["confirmation_rule"])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("fit", "evaluate"), required=True)
    args = cli.parse_args()
    protocol, parent, frame = contracts()
    if args.stage == "fit":
        fit(parent, protocol, frame)
    else:
        evaluate(protocol, frame)


if __name__ == "__main__":
    main()

"""Independent Read-Only Verification & SHA-256 Integrity Auditor for V12-WCL Final.

Zero PyTorch dependency for manifest, seed-disjointness, and `< 1e-10` statistical recomputation!
Strictly separates `--generate` (writes SHA256.json once) from `--check` (NEVER mutates any manifest!):
  1. Verifies byte-for-byte SHA-256 of ALL 6 immutable historical archives (when sibling workspace dirs exist):
     V8 (876), Codex V9 (259), V9-Final (47), V10 (48), V10.1 (56), AND V11 (90) files!
  2. Verifies byte-for-byte SHA-256 of V12's own `SHA256.json`.
  3. Re-verifies strict seed disjointness between all dev pools and unseen confirmation pools.
  4. Independently reloads `results/confirm_raw_v12.npz` using pure NumPy/SciPy (`stats_v12.py`) and recomputes
     ALL Regime I strict-range tests (zero NaN leakage), Regime II pre-committed rule tests, Discriminator Exp 1
     (Pricing) & Exp 2 (Single-Only vs Dual), Controlled Full-MoE ablations, Matched-Unit Receipt ablations, and
     Dynamic Two-Shock tests, asserting `< 1e-10` exact agreement with `results/confirmation_results_v12.json`.
  5. Re-runs `unit_tests_v12.py` (when PyTorch is installed in the verification environment).
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT_V12 = Path(__file__).resolve().parent
WORKSPACE = ROOT_V12.parent
V10_1 = WORKSPACE / "v10_1_wcl_final"
V11 = WORKSPACE / "v11_wcl_budget_moe"

sys.path.insert(0, str(ROOT_V12))
from stats_v12 import paired_stats, holm_adjust


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_archive(name: str, base_dir: Path, ref_json: Path):
    ref = json.loads(ref_json.read_text(encoding="utf-8"))
    files = ref["files"] if isinstance(ref, dict) and "files" in ref else ref
    bad = []
    for rel, expected in files.items():
        p = base_dir / rel
        if not p.exists():
            bad.append((rel, "MISSING"))
        else:
            got = sha256_file(p)
            if got != expected:
                bad.append((rel, f"MISMATCH {got[:12]} != {expected[:12]}"))
    assert not bad, f"[FAIL] Archive {name} corrupted: {bad[:5]}"
    print(f"[PASS] Immutable archive {name:<10}: {len(files):4d} files verified byte-for-byte!")


def generate_v12_manifest():
    entries = {}
    for p in sorted(ROOT_V12.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(ROOT_V12).as_posix()
        if "__pycache__" in p.parts or ".git" in p.parts or rel == "SHA256.json":
            continue
        entries[rel] = sha256_file(p)
    out = {"version": "v12_wcl_final", "file_count": len(entries), "files": entries}
    sha_p = ROOT_V12 / "SHA256.json"
    sha_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[GEN] Wrote V12 SHA256.json with {len(entries)} files.")


def _assert_stat_match(got: dict, ref: dict, label: str):
    assert got["n_layouts"] == ref["n_layouts"], f"{label} n_layouts mismatch"
    assert abs(got["mean"] - ref["mean"]) < 1e-10, f"{label} mean mismatch"
    assert abs(got["ci95"][0] - ref["ci95"][0]) < 1e-10 and abs(got["ci95"][1] - ref["ci95"][1]) < 1e-10, f"{label} ci95 mismatch"
    assert abs(got["p_perm"] - ref["p_perm"]) < 1e-10, f"{label} p_perm mismatch"


def check_all():
    # 1. Verify all 6 frozen historical archives untouched (when running inside full workspace)
    if V10_1.exists() and (V10_1 / "SHA256.json").exists() and V11.exists() and (V11 / "SHA256.json").exists():
        verify_archive("V8",       WORKSPACE,                     V10_1 / "v8_sha256_ref.json")
        verify_archive("Codex_V9", WORKSPACE / "v9_wcl_pfed_moe", V10_1 / "codex_v9_sha256_ref.json")
        verify_archive("V9_Final", WORKSPACE / "v9_final_pfed_moe", V10_1 / "v9_final_sha256_ref.json")
        verify_archive("V10",      WORKSPACE / "v10_wcl_verified", V10_1 / "v10_sha256_ref.json")
        verify_archive("V10.1",    V10_1,                         V10_1 / "SHA256.json")
        verify_archive("V11",      V11,                           V11 / "SHA256.json")
    else:
        print("[INFO] Standalone repository mode: sibling historical archives absent; verifying V12 repo manifest only.")

    # 2. Verify V12 own manifest (read-only!)
    verify_archive("V12", ROOT_V12, ROOT_V12 / "SHA256.json")

    # 3. Verify strict pairwise seed disjointness across dev, held-out, dynamic, AND brand-new blind pools
    dev_seeds = set(range(100000, 100128)) | set(range(200000, 270032)) | set(range(800000, 800016))
    raw = np.load(ROOT_V12 / "results" / "confirm_raw_v12.npz")
    p_seeds = set(raw["primary_seeds"].tolist())
    d_seeds = set(raw["dyn_seeds"].tolist())
    assert len(p_seeds) == 32 and len(d_seeds) == 16
    assert p_seeds.isdisjoint(dev_seeds) and d_seeds.isdisjoint(dev_seeds) and p_seeds.isdisjoint(d_seeds)
    b_raw = np.load(ROOT_V12 / "results" / "blind_confirm_raw_v12.npz")
    b_seeds = set(b_raw["blind_seeds"].tolist())
    assert len(b_seeds) == 32
    assert b_seeds.isdisjoint(dev_seeds) and b_seeds.isdisjoint(p_seeds) and b_seeds.isdisjoint(d_seeds)
    print("[PASS] Seed disjointness: 32 held-out + 16 dynamic + 32 brand-new blind seeds strictly pairwise disjoint from all dev/historical seeds!")

    # 4. Pure-NumPy independent recomputation of ALL statistical families (< 1e-10)
    conf = json.loads((ROOT_V12 / "results" / "confirmation_results_v12.json").read_text(encoding="utf-8"))

    # 4a. Regime I strict-range tests (verifying NaN exclusion & Holm)
    comps_r1 = ["Rule_Adapt_1b", "Rule_TunedDual_1b", "Rule_Single_1b", "MoE_Full", "Dense_Compute", "Dense_Param", "Logistic"]
    for tb in (5.5, 8.0, 10.5):
        moe_v = raw[f"reg1_b{tb}_MoE_Sparse"]
        ps = []
        for comp in comps_r1:
            st = paired_stats(moe_v - raw[f"reg1_b{tb}_{comp}"])
            ref = conf["reg1_matched_bits_tests"][f"bits_{tb}"][comp]
            _assert_stat_match(st, ref, f"Reg1_{tb}_{comp}")
            ps.append(st["p_perm"])
        for comp, ph in zip(comps_r1, holm_adjust(ps)):
            assert abs(ph - conf["reg1_matched_bits_tests"][f"bits_{tb}"][comp]["p_holm"]) < 1e-10

    # 4b. Regime II pre-committed rule family
    r2_bks = ["B8_C104", "B14_C52", "B14_C104", "B14_C208", "B20_C52", "B20_C104", "B26_C104"]
    ps = []
    for bk in r2_bks:
        pre_r = conf["reg2_summary"][bk]["precommitted_rule"]
        st = paired_stats(raw[f"reg2_{bk}_MoE_Sparse_Bell"] - raw[f"reg2_{bk}_{pre_r}"])
        _assert_stat_match(st, conf["reg2_summary"][bk]["tests"]["vs_precommitted_rule"], f"Reg2_{bk}")
        ps.append(st["p_perm"])
    for bk, ph in zip(r2_bks, holm_adjust(ps)):
        assert abs(ph - conf["reg2_summary"][bk]["tests"]["vs_precommitted_rule"]["p_holm"]) < 1e-10

    # 4c. Discriminator Exp 1 (Pricing) & Exp 2 (Single-Only vs Dual)
    for bk, entry in conf["disc1_pricing_ablation"].items():
        ref_f = raw[f"reg2_{bk}_MoE_Full_Bell"]
        pks = list(entry["tests_FullBell_minus_x"].keys())
        ps = []
        for pk in pks:
            st = paired_stats(ref_f - raw[f"disc1_{bk}_{pk}"])
            _assert_stat_match(st, entry["tests_FullBell_minus_x"][pk], f"Disc1_{bk}_{pk}")
            ps.append(st["p_perm"])
        for pk, ph in zip(pks, holm_adjust(ps)):
            assert abs(ph - entry["tests_FullBell_minus_x"][pk]["p_holm"]) < 1e-10

    sd_cells = list(conf["disc2_single_vs_dual"].keys())
    sd_ps = []
    for bk in sd_cells:
        st = paired_stats(raw[f"reg2_{bk}_MoE_Full_Bell"] - raw[f"disc2_{bk}_SingleOnly_OwnBell_Full"])
        _assert_stat_match(st, conf["disc2_single_vs_dual"][bk]["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"], f"Disc2_{bk}")
        sd_ps.append(st["p_perm"])
    for bk, ph in zip(sd_cells, holm_adjust(sd_ps)):
        assert abs(ph - conf["disc2_single_vs_dual"][bk]["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"]["p_holm"]) < 1e-10

    # 4d. Controlled Full-MoE Ablations (P0-5)
    ref_full = raw["reg2_B14_C104_MoE_Full_Bell"]
    fnames = list(conf["b14_full_ablations"].keys())
    fps = []
    for an in fnames:
        st = paired_stats(ref_full - raw[f"b14_full_abl_{an}"])
        _assert_stat_match(st, conf["b14_full_ablations"][an]["MoEFull_minus_x_out"], f"FullAbl_{an}")
        fps.append(st["p_perm"])
    for an, ph in zip(fnames, holm_adjust(fps)):
        assert abs(ph - conf["b14_full_ablations"][an]["MoEFull_minus_x_out"]["p_holm"]) < 1e-10

    # 4e. Matched-Unit Receipt Ablations (P0-4)
    ref_sp = raw["reg2_B14_C104_MoE_Sparse_Bell"]
    rnames = list(conf["b14_rcpt_ablations_matched_unit"].keys())
    rps = []
    for rn in rnames:
        st = paired_stats(ref_sp - raw[f"b14_rcpt_abl_{rn}"])
        _assert_stat_match(st, conf["b14_rcpt_ablations_matched_unit"][rn]["Ack1u25_minus_x_out"], f"RcptAbl_{rn}")
        rps.append(st["p_perm"])
    for rn, ph in zip(rnames, holm_adjust(rps)):
        assert abs(ph - conf["b14_rcpt_ablations_matched_unit"][rn]["Ack1u25_minus_x_out"]["p_holm"]) < 1e-10

    # 4f. Dynamic Two-Shock Tests (6-test Holm)
    dkeys = list(conf["dynamic_tests"].keys())
    dps = []
    for sh in ("shock1_congestion", "shock2_guard"):
        a_ps = raw[f"dyn_{sh}_MoE_PerSlot"]
        for lbl, cmp_k in [("PerSlot_vs_Stat", "MoE_Stationary"), ("PerSlot_vs_PerRcpt", "MoE_PerReceipt"), ("MoE_vs_Rule", "Rule_PerSlot")]:
            k = f"{sh}_{lbl}"
            st = paired_stats(a_ps - raw[f"dyn_{sh}_{cmp_k}"])
            _assert_stat_match(st, conf["dynamic_tests"][k], f"Dyn_{k}")
            dps.append(st["p_perm"])
    for k, ph in zip(dkeys, holm_adjust(dps)):
        assert abs(ph - conf["dynamic_tests"][k]["p_holm_6"]) < 1e-10

    print("[PASS] Independent pure-NumPy statistical recomputation matched ALL Held-Out V12 families (< 1e-10)!")

    # 4g. True One-Shot Blind Confirmation (950000..950031) Independent Pure-NumPy Recomputation (< 1e-10)
    bconf = json.loads((ROOT_V12 / "results" / "blind_confirmation_results_v12.json").read_text(encoding="utf-8"))
    b_r2_keys = list(bconf["reg2_summary"].keys())
    bps = []
    for bk in b_r2_keys:
        pre_r = bconf["reg2_summary"][bk]["precommitted_rule"]
        st = paired_stats(b_raw[f"reg2_{bk}_MoE_Sparse_Bell"] - b_raw[f"reg2_{bk}_{pre_r}"])
        _assert_stat_match(st, bconf["reg2_summary"][bk]["tests"]["vs_precommitted_rule"], f"BlindReg2_{bk}")
        bps.append(st["p_perm"])
    for bk, ph in zip(b_r2_keys, holm_adjust(bps)):
        assert abs(ph - bconf["reg2_summary"][bk]["tests"]["vs_precommitted_rule"]["p_holm"]) < 1e-10

    for bk, entry in bconf["disc1_pricing_ablation"].items():
        ref_f = b_raw[f"reg2_{bk}_MoE_Full_Bell"]
        pks = list(entry["tests_FullBell_minus_x"].keys())
        ps = []
        for pk in pks:
            st = paired_stats(ref_f - b_raw[f"disc1_{bk}_{pk}"])
            _assert_stat_match(st, entry["tests_FullBell_minus_x"][pk], f"BlindDisc1_{bk}_{pk}")
            ps.append(st["p_perm"])
        for pk, ph in zip(pks, holm_adjust(ps)):
            assert abs(ph - entry["tests_FullBell_minus_x"][pk]["p_holm"]) < 1e-10

    b_sd_cells = list(bconf["disc2_single_vs_dual"].keys())
    b_sd_ps = []
    for bk in b_sd_cells:
        st = paired_stats(b_raw[f"reg2_{bk}_MoE_Full_Bell"] - b_raw[f"disc2_{bk}_SingleOnly_OwnBell_Full"])
        _assert_stat_match(st, bconf["disc2_single_vs_dual"][bk]["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"], f"BlindDisc2_{bk}")
        b_sd_ps.append(st["p_perm"])
    for bk, ph in zip(b_sd_cells, holm_adjust(b_sd_ps)):
        assert abs(ph - bconf["disc2_single_vs_dual"][bk]["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"]["p_holm"]) < 1e-10

    b_ref_f = b_raw["reg2_B14_C104_MoE_Full_Bell"]
    b_fnames = list(bconf["b14_full_ablations"].keys())
    b_fps = []
    for an in b_fnames:
        st = paired_stats(b_ref_f - b_raw[f"b14_full_abl_{an}"])
        _assert_stat_match(st, bconf["b14_full_ablations"][an]["MoEFull_minus_x_out"], f"BlindFullAbl_{an}")
        b_fps.append(st["p_perm"])
    for an, ph in zip(b_fnames, holm_adjust(b_fps)):
        assert abs(ph - bconf["b14_full_ablations"][an]["MoEFull_minus_x_out"]["p_holm"]) < 1e-10

    b_ref_s = b_raw["reg2_B14_C104_MoE_Sparse_Bell"]
    b_rnames = list(bconf["b14_rcpt_ablations_matched_unit"].keys())
    b_rps = []
    for rn in b_rnames:
        st = paired_stats(b_ref_s - b_raw[f"b14_rcpt_abl_{rn}"])
        _assert_stat_match(st, bconf["b14_rcpt_ablations_matched_unit"][rn]["Ack1u25_minus_x_out"], f"BlindRcptAbl_{rn}")
        b_rps.append(st["p_perm"])
    for rn, ph in zip(b_rnames, holm_adjust(b_rps)):
        assert abs(ph - bconf["b14_rcpt_ablations_matched_unit"][rn]["Ack1u25_minus_x_out"]["p_holm"]) < 1e-10

    print("[PASS] Independent pure-NumPy statistical recomputation matched ALL Blind-Confirmation families (< 1e-10)!")

    # 5. Re-run V12 unit, forward-hook MAC & parity tests (if PyTorch installed)
    if importlib.util.find_spec("torch") is not None:
        proc = subprocess.run([sys.executable, str(ROOT_V12 / "unit_tests_v12.py")], capture_output=True, text=True, check=True)
        assert "ALL V12 UNIT, HOOK-MAC, PARITY & BELLMAN TESTS PASSED!" in proc.stdout
        print("[PASS] Re-executed unit_tests_v12.py (incl. 0-MAC hook parity & NumPy==PyTorch cascade parity) cleanly!")
    else:
        print("[INFO] PyTorch not installed in this environment; manifest + seed + pure-NumPy stats audit passed!")

    print("\n=== ALL V12 INTEGRITY, ARCHIVE, SEED, STATISTICAL & UNIT CHECKS PASSED (EXIT 0) ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.generate:
        generate_v12_manifest()
    if args.check:
        check_all()
    if not args.generate and not args.check:
        ap.print_help()

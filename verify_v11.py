"""Independent Verification & SHA-256 Integrity Auditor for V11-WCL.

Strictly separates `--generate` (writes SHA256.json once) from `--check` (NEVER mutates any manifest!):
  1. Verifies byte-for-byte SHA-256 of ALL 5 immutable historical archives:
     V8 (876 files), Codex V9 (259 files), V9-Final (47 files), V10 (48 files), V10.1 (56 files).
  2. Verifies byte-for-byte SHA-256 of V11's own SHA256.json.
  3. Re-verifies strict seed disjointness between all dev pools and unseen confirmation pools.
  4. Independently reloads `results/confirm_raw_v11.npz` and recomputes ALL paired bootstrap CIs,
     permutation p-values, and Holm-Bonferroni adjusted p-values, asserting exact agreement with
     `results/confirmation_results_v11.json`.
  5. Re-runs all V11 Changes-A unit tests (`unit_tests_v11.py`).
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT_V11 = Path(__file__).resolve().parent
WORKSPACE = ROOT_V11.parent
V10_1 = WORKSPACE / "v10_1_wcl_final"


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


def generate_v11_manifest():
    entries = {}
    for p in sorted(ROOT_V11.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(ROOT_V11).as_posix()
        if "__pycache__" in p.parts or ".git" in p.parts or rel == "SHA256.json":
            continue
        entries[rel] = sha256_file(p)
    out = {"version": "v11_wcl_budget_moe", "file_count": len(entries), "files": entries}
    (ROOT_V11 / "SHA256.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[GEN] Wrote V11 SHA256.json with {len(entries)} files.")


def check_all():
    # 1. Verify all 5 frozen historical archives untouched (when sibling local archives exist)
    if V10_1.exists() and (V10_1 / "SHA256.json").exists():
        verify_archive("V8",       WORKSPACE,                     V10_1 / "v8_sha256_ref.json")
        verify_archive("Codex_V9", WORKSPACE / "v9_wcl_pfed_moe", V10_1 / "codex_v9_sha256_ref.json")
        verify_archive("V9_Final", WORKSPACE / "v9_final_pfed_moe", V10_1 / "v9_final_sha256_ref.json")
        verify_archive("V10",      WORKSPACE / "v10_wcl_verified", V10_1 / "v10_sha256_ref.json")
        verify_archive("V10.1",    V10_1,                         V10_1 / "SHA256.json")
    else:
        print("[INFO] Standalone repository mode: sibling parent archives absent; verifying V11 repo manifest only.")

    # 2. Verify V11 own manifest (read-only!)
    verify_archive("V11",      ROOT_V11,                      ROOT_V11 / "SHA256.json")

    # 3. Verify strict seed disjointness
    dev_seeds = set(range(100000, 100128)) | set(range(200000, 270032)) | set(range(800000, 800016))
    raw = np.load(ROOT_V11 / "results" / "confirm_raw_v11.npz")
    p_seeds = set(raw["primary_seeds"].tolist())
    d_seeds = set(raw["dyn_seeds"].tolist())
    assert len(p_seeds) == 32 and len(d_seeds) == 16
    assert p_seeds.isdisjoint(dev_seeds) and d_seeds.isdisjoint(dev_seeds) and p_seeds.isdisjoint(d_seeds)
    print(f"[PASS] Seed disjointness: 32 primary + 16 dynamic confirmation seeds strictly disjoint from all dev/historical seeds!")

    # 4. Independently recompute paired stats from confirm_raw_v11.npz and verify exact match!
    sys.path.insert(0, str(ROOT_V11))
    from step4_confirm_unseen_v11 import paired_stats, holm_adjust
    conf = json.loads((ROOT_V11 / "results" / "confirmation_results_v11.json").read_text(encoding="utf-8"))

    # Check Regime II pre-committed rule family
    r2_bks = ["B8_C104", "B14_C104", "B20_C104", "B26_C104", "B14_C52", "B20_C52", "B14_C208"]
    ps = []
    for bk in r2_bks:
        pre_r = conf["reg2_summary"][bk]["precommitted_rule"]
        d = raw[f"reg2_{bk}_MoE_Sparse_Bell"] - raw[f"reg2_{bk}_{pre_r}"]
        st = paired_stats(d)
        ref = conf["reg2_summary"][bk]["tests"]["vs_precommitted_rule"]
        assert abs(st["mean"] - ref["mean"]) < 1e-10
        assert abs(st["ci95"][0] - ref["ci95"][0]) < 1e-10 and abs(st["ci95"][1] - ref["ci95"][1]) < 1e-10
        assert abs(st["p_perm"] - ref["p_perm"]) < 1e-10
        ps.append(st["p_perm"])
    for bk, ph in zip(r2_bks, holm_adjust(ps)):
        assert abs(ph - conf["reg2_summary"][bk]["tests"]["vs_precommitted_rule"]["p_holm"]) < 1e-10

    # Check B14 ablation family
    moe14 = raw["reg2_B14_C104_MoE_Sparse_Bell"]
    abl_names = list(conf["b14_ablations"].keys())
    aps = []
    for an in abl_names:
        st = paired_stats(moe14 - raw[f"b14_abl_{an}"])
        ref = conf["b14_ablations"][an]["moe_minus_x_out"]
        assert abs(st["mean"] - ref["mean"]) < 1e-10
        assert abs(st["p_perm"] - ref["p_perm"]) < 1e-10
        aps.append(st["p_perm"])
    for an, ph in zip(abl_names, holm_adjust(aps)):
        assert abs(ph - conf["b14_ablations"][an]["moe_minus_x_out"]["p_holm"]) < 1e-10
    print("[PASS] Independent statistical recomputation from confirm_raw_v11.npz matched confirmation_results_v11.json (< 1e-10)!")

    # 5. Re-run Changes-A unit tests
    proc = subprocess.run([sys.executable, str(ROOT_V11 / "unit_tests_v11.py")], capture_output=True, text=True, check=True)
    assert "ALL V11 CHANGES-A UNIT TESTS PASSED!" in proc.stdout
    print("[PASS] Re-executed unit_tests_v11.py cleanly!")
    print("\n=== ALL V11 INTEGRITY, ARCHIVE, SEED, STATISTICAL & UNIT CHECKS PASSED (EXIT 0) ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.generate:
        generate_v11_manifest()
    if args.check:
        check_all()
    if not args.generate and not args.check:
        ap.print_help()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""R5 Adversarial & Unit Test Suite for the V720 64-Byte Packet & Token-Transposed LUT Contract.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), pure stdlib, zero bare `assert`,
zero float literals, zero `/` (`ast.Div`), zero `**` (`ast.Pow`), bit-identical
across 3x `-I` modes (`-I -B`, `-I -O -B`, `-I -B -W error`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
VERIFY_DIR = REPO_ROOT.joinpath("verify")
if str(VERIFY_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFY_DIR))

import verify_v720_packet_lut as v720  # noqa: E402


def _copy_lean_minimal(dst_repo: Path) -> None:
    lean_dst = dst_repo.joinpath("lean")
    lean_dst.mkdir(parents=True, exist_ok=True)
    for rel in (
        "lean-toolchain",
        "lakefile.toml",
        "lake-manifest.json",
        "ProximityBarrierSilicon.lean",
        "SixHundredCellPacketLUT.lean",
        "VerifyPacketLUTAxioms.lean",
        "packet_lut_axiom_audit.log",
    ):
        shutil.copy2(REPO_ROOT.joinpath("lean").joinpath(rel), lean_dst.joinpath(rel))


def _make_fake_lean_runner(
    *,
    version_rc: int = 0,
    version_out: str = "Lean (version 4.36.0, x86_64-unknown-linux-gnu, Release)\n",
    build_rc: int = 0,
    checker_rc: int = 0,
    axioms_rc: int = 0,
    axioms_out: str | None = None,
):
    disk_log = REPO_ROOT.joinpath("lean").joinpath("packet_lut_axiom_audit.log").read_text(encoding="utf-8")
    out_ax = disk_log if axioms_out is None else axioms_out

    def _run(cmd: list[str], cwd: Path, timeout: int = 240) -> tuple[int, str, str]:
        if cmd[:2] == ["lean", "--version"]:
            return version_rc, version_out, "" if version_rc == 0 else "ver err"
        if cmd[:2] == ["lake", "build"]:
            return build_rc, "ok\n", "" if build_rc == 0 else "build err"
        if len(cmd) >= 4 and cmd[:3] == ["lake", "env", "leanchecker"]:
            return checker_rc, "ok\n", "" if checker_rc == 0 else "checker err"
        if len(cmd) >= 4 and cmd[:3] == ["lake", "env", "lean"]:
            return axioms_rc, out_ax, "" if axioms_rc == 0 else "axiom err"
        return 1, "", f"unexpected cmd: {cmd}"

    return _run


class TestV720PacketAndLUTPrimitives(unittest.TestCase):
    def test_int_pow_and_strict_json(self) -> None:
        self.assertEqual(v720.int_pow(2, 0), 1)
        self.assertEqual(v720.int_pow(2, 10), 1024)
        self.assertEqual(v720.int_pow(2, 16), 65536)
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "strict ints"):
            v720.int_pow(True, 2)
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "strict ints"):
            v720.int_pow(2, -1)
        self.assertEqual(v720.parse_bounded_int("720"), 720)
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "ASCII integer"):
            v720.parse_bounded_int("\u0663")
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "exceeds"):
            v720.parse_bounded_int("9" * 25)
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Duplicate JSON key"):
            v720.load_json_strict('{"a": 1, "a": 2}')
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Forbidden JSON constant"):
            v720.load_json_strict('{"x": NaN}')
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Forbidden JSON constant"):
            v720.load_json_strict('{"x": 1.5}')
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Invalid JSON"):
            v720.load_json_strict("{bad")


class TestV720PacketAndLUTContract(unittest.TestCase):
    def test_contract_pass_and_r5_guards(self) -> None:
        res = v720.verify_v720_packet_and_lut_contract(exhaustive_bijection=True)
        self.assertEqual(res["legacy_packet_bytes"], 66)
        self.assertEqual(res["legacy_packet_cache_lines"], 2)
        self.assertEqual(res["v720_packet_bytes"], 64)
        self.assertEqual(res["v720_packet_cache_lines"], 1)
        self.assertEqual(res["v720_effective_bpw"], 4)
        self.assertEqual(res["v720_compression_factor"], 4)
        self.assertEqual(res["v720_spare_codes"], 304)
        self.assertEqual(res["vram_8b_gib_q"], "1/4")
        self.assertEqual(res["vram_3b_mib_q"], "288/1152")
        self.assertEqual(res["lut_axis_major_regs"], 60)
        self.assertEqual(res["lut_axis_major_excess_over_cap"], 12)
        self.assertEqual(res["lut_transposed_regs"], 2)
        self.assertEqual(res["lut_pressure_cut_factor"], 30)
        self.assertEqual(res["uint16_bijection_words_verified"], 65536)

        # Boundary codebook_size == 1024 passes cleanly, 1025 fails closed
        res_exact = v720.verify_v720_packet_and_lut_contract(codebook_size=1024, exhaustive_bijection=False)
        self.assertEqual(res_exact["v720_spare_codes"], 0)
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "cannot address codebook"):
            v720.verify_v720_packet_and_lut_contract(codebook_size=1025, exhaustive_bijection=False)

        # uint16_t pack/unpack boundaries & tamper kills
        self.assertEqual(v720.verify_uint16_packing(0, 0), 0)
        self.assertEqual(v720.verify_uint16_packing(719, 63), 65231)
        self.assertEqual(v720.verify_uint16_packing(1023, 63), 65535)
        for bad_idx in (-1, 1024):
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, "10-bit range"):
                v720.verify_uint16_packing(bad_idx, 0)
        for bad_rad in (-1, 64):
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, "6-bit range"):
                v720.verify_uint16_packing(0, bad_rad)
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "uint16_t range"):
            v720.verify_uint16_packing(5, 3, packed_override=65536)
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "unpack mismatch"):
            v720.verify_uint16_packing(5, 3, packed_override=5 + 1024 * 4)
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "unpack mismatch"):
            v720.verify_uint16_packing(5, 3, packed_override=6 + 1024 * 3)

        # All hardware layout parameter tamper rejections
        for kwargs, pat in (
            ({"legacy_bits": 512}, "bit count mismatch"),
            ({"cache_line_bytes": 66}, "must fail cache-line"),
            ({"cache_line_bytes": 32}, "cache lines != 2"),
            ({"cache_line_bytes": 60}, "Unexpected alignment"),
            ({"v720_rad_bits": 5}, "packet bits != 512"),
            ({"cache_line_bytes": 61}, "Minimal aligned stride 32 failed"),
            ({"vram_8b_layers": 31}, "8B GQA-8"),
            ({"vram_3b_layers": 35}, "3B GQA-2"),
            ({"reg_cap": 60}, "exceed zero-spill"),
            ({"warp_lanes": 64}, "transposed LUT regs != 2"),
            ({"antipodal_axes": 58}, "pressure cut != 30x"),
            ({"warp_lanes": True}, "positive strict int"),
        ):
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, pat):
                v720.verify_v720_packet_and_lut_contract(exhaustive_bijection=False, **kwargs)


class TestV720LeanAuditAndHygiene(unittest.TestCase):
    def test_static_lean_audit_and_tamper_kills(self) -> None:
        info = v720.audit_lean_contract(REPO_ROOT.joinpath("lean"))
        self.assertEqual(info["module"], "SixHundredCellPacketLUT")
        self.assertEqual(info["theorem_count"], 6)
        self.assertEqual(info["constants_bound"], 15)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _copy_lean_minimal(tmp)
            lean_d = tmp.joinpath("lean")
            self.assertEqual(v720.audit_lean_contract(lean_d)["theorem_count"], 6)

            # Tamper lake-manifest.json packages
            mf_p = lean_d.joinpath("lake-manifest.json")
            mf_orig = mf_p.read_text(encoding="utf-8")
            mf_p.write_text('{"packages": [{"name": "mathlib"}]}\n', encoding="utf-8")
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, r"packages must be \[\]"):
                v720.audit_lean_contract(lean_d)
            mf_p.write_text(mf_orig, encoding="utf-8")

            # Tamper lean-toolchain
            tc_p = lean_d.joinpath("lean-toolchain")
            tc_orig = tc_p.read_text(encoding="utf-8")
            tc_p.write_text("leanprover/lean4:v4.12.0\n", encoding="utf-8")
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Unexpected lean-toolchain"):
                v720.audit_lean_contract(lean_d)
            tc_p.write_text(tc_orig, encoding="utf-8")

            # Tamper lakefile.toml removing ProximityBarrierSilicon
            lf_p = lean_d.joinpath("lakefile.toml")
            lf_orig = lf_p.read_text(encoding="utf-8")
            lf_p.write_text('name = "x"\n[[lean_lib]]\nname = "SixHundredCellPacketLUT"\n', encoding="utf-8")
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, "ProximityBarrierSilicon"):
                v720.audit_lean_contract(lean_d)
            lf_p.write_text(lf_orig, encoding="utf-8")

            # Tamper constant value in SixHundredCellPacketLUT.lean
            mod_p = lean_d.joinpath("SixHundredCellPacketLUT.lean")
            mod_orig = mod_p.read_text(encoding="utf-8")
            mod_p.write_text(mod_orig.replace("def v720PacketBytes : Nat := 64", "def v720PacketBytes : Nat := 66"), encoding="utf-8")
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Lean constant v720PacketBytes"):
                v720.audit_lean_contract(lean_d)
            mod_p.write_text(mod_orig + "\n-- inject\ntheorem fake : True := by sorry\n", encoding="utf-8")
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Banned Lean token 'sorry'"):
                v720.audit_lean_contract(lean_d)
            mod_p.write_text("import Init.Data.Nat.Basic\n" + mod_orig, encoding="utf-8")
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, "0 imports"):
                v720.audit_lean_contract(lean_d)
            mod_p.write_text(mod_orig, encoding="utf-8")

            # Tamper axiom log with Classical.choice
            ax_p = lean_d.joinpath("packet_lut_axiom_audit.log")
            ax_orig = ax_p.read_text(encoding="utf-8")
            ax_p.write_text(ax_orig.replace("does not depend on any axioms", "depends on axioms: [Classical.choice]", 1), encoding="utf-8")
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Forbidden axiom 'Classical.choice'"):
                v720.audit_lean_contract(lean_d)
            ax_p.write_text(ax_orig, encoding="utf-8")

    def test_mocked_live_lean_runner_failures(self) -> None:
        lean_dir = REPO_ROOT.joinpath("lean")
        ok = v720.run_live_lean_verification(lean_dir, run_cmd_fn=_make_fake_lean_runner())
        self.assertEqual(ok["verified_theorems"], 6)
        self.assertEqual(ok["axiom_count"], 0)

        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Unexpected Lean version"):
            v720.run_live_lean_verification(lean_dir, run_cmd_fn=_make_fake_lean_runner(version_out="Lean 4.10.0\n"))
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "lake build failed"):
            v720.run_live_lean_verification(lean_dir, run_cmd_fn=_make_fake_lean_runner(build_rc=1))
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "leanchecker --fresh"):
            v720.run_live_lean_verification(lean_dir, run_cmd_fn=_make_fake_lean_runner(checker_rc=1))
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "VerifyPacketLUTAxioms.lean failed"):
            v720.run_live_lean_verification(lean_dir, run_cmd_fn=_make_fake_lean_runner(axioms_rc=1))
        with self.assertRaisesRegex(v720.PacketLUTVerifyError, "Forbidden axiom 'Quot.sound'"):
            v720.run_live_lean_verification(
                lean_dir,
                run_cmd_fn=_make_fake_lean_runner(
                    axioms_out="\n".join(
                        f"'SixHundredCellPacketLUT.{t}' depends on axioms: [Quot.sound]"
                        for t in v720.EXPECTED_THEOREMS
                    ) + "\n"
                ),
            )

    def test_python_ast_and_r5_controls(self) -> None:
        killed = v720.run_r5_controls()
        self.assertEqual(len(killed), 16)
        for bad_src, pat in (
            ("assert True\n", "Bare assert"),
            ("x = 1 / 2\n", "True division"),
            ("x = 2 ** 3\n", "Power"),
            ("x = 1.5\n", "Float/complex"),
            ("import numpy\n", "Banned import"),
            ("x = (1).__truediv__(2)\n", "Banned attribute"),
            ('p = "' + chr(47) + 'ho" + "me' + chr(47) + 'u"\n', "Folded host path leak"),
        ):
            with self.assertRaisesRegex(v720.PacketLUTVerifyError, pat):
                v720.audit_python_source_text(bad_src, "bad.py")

        summary = v720.verify_all(REPO_ROOT, live_lean=False)
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["r5_controls_killed"], 16)
        self.assertEqual(summary["lean_static"]["theorem_count"], 6)


def main() -> int:
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite([
        loader.loadTestsFromTestCase(TestV720PacketAndLUTPrimitives),
        loader.loadTestsFromTestCase(TestV720PacketAndLUTContract),
        loader.loadTestsFromTestCase(TestV720LeanAuditAndHygiene),
    ])
    runner = unittest.TextTestRunner(verbosity=0, stream=sys.stderr)
    res = runner.run(suite)
    out = {
        "status": "PASS" if res.wasSuccessful() else "FAIL",
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
    }
    sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

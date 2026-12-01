#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-Z/Q & Lean 4.36.0 Exact Verifier for the V720 64-Byte Packet & Token-Transposed LUT Contract.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), pure Python stdlib (`int`, `fractions.Fraction`),
zero float literals, zero `/` (`ast.Div`), zero `**` (`ast.Pow`), zero bare `assert`,
zero `.lake/` or `__pycache__` artifacts retained in the repository.

Verifies:
  1. Legacy 66-byte packet cache-line misalignment obstruction (`528 bits = 66 B`, `66 % 64 = 2`,
     `2` cache lines, zero alignment across strides `k = 1..31`, minimal aligned stride `k = 32`).
  2. V720 `32 x uint16_t = 64 B` exact cache-line alignment (`512 bits`, `1` line, `4` bpw,
     exact `4x` compression vs FP16, `720 <= 2^10 = 1024`) and 32k KV-cache VRAM bounds
     (`8B GQA-8: 4 GiB -> 1 GiB`, `3B GQA-2: 1152 MiB -> 288 MiB`).
  3. Exhaustive `65,536/65,536` `uint16_t` `(rad << 10) | idx` bijection over `[0,1024) x [0,64)`.
  4. Token-transposed warp-tiling LUT register contract (`60` axis-major regs `> 48` zero-spill cap
     vs `ceil(60/32) = 2` regs/lane `<= 48`, exact `30x` pressure reduction).
  5. Pure-Init Lean 4.36.0 module `lean/SixHundredCellPacketLUT.lean`, `lean/VerifyPacketLUTAxioms.lean`,
     `lean/packet_lut_axiom_audit.log`, `lean/lakefile.toml`, and `lean/lake-manifest.json`
     (`packages = []`, `6/6` zero-axiom theorems, optional `--live-lean` isolated tempdir replay).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

VERIFY_DIR = Path(__file__).resolve().parent
REPO_ROOT = VERIFY_DIR.parent
LEAN_DIR = REPO_ROOT.joinpath("lean")
TESTS_DIR = REPO_ROOT.joinpath("tests")

_SLASH = chr(47)
HOME_NEEDLE = _SLASH + "ho" + "me" + _SLASH
USERS_NEEDLE = _SLASH + "Us" + "ers" + _SLASH

EXPECTED_CONSTANTS = {
    "v120TotalCount": 120,
    "v120AntipodalAxes": 60,
    "v720UnionCount": 720,
    "legacyPacketBits": 528,
    "legacyPacketBytes": 66,
    "cacheLineBytes": 64,
    "v720PacketBits": 512,
    "v720PacketBytes": 64,
    "v720IndexBits": 10,
    "v720RadiusBits": 6,
    "warpLanes": 32,
    "silikernelsRegCap": 48,
    "lutAxisMajorRegs": 60,
    "lutTransposedRegs": 2,
    "lutPressureFactor": 30,
}

EXPECTED_THEOREMS = [
    "legacy_66b_cacheline_misalignment_obstruction",
    "v720_uint16_64b_exact_cacheline_alignment_and_vram_4x",
    "lut60_axis_major_spill_vs_token_transposed_30x_register_bound",
    "v720_codebook_bit_packing_injective_and_bounds",
    "v720_uint16_pack_unpack_bijection",
    "v720_bit_or_equals_linear_pack",
]

BANNED_LEAN_TOKENS = (
    "sorry",
    "admit",
    "axiom",
    "unsafe",
    "partial",
    "private",
    "native_decide",
    "bv_decide",
    "bv_check",
    "implemented_by",
    "extern",
    "omega",
    "simp",
    "ac_rfl",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
    "#eval",
    "#check",
)

FORBIDDEN_AXIOMS = (
    "Classical.choice",
    "propext",
    "Quot.sound",
    "sorryAx",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
)


class PacketLUTVerifyError(Exception):
    """Fail-closed exact arithmetic, Lean contract, or hygiene violation."""


def require_ok(cond: bool, msg: str) -> None:
    if cond is not True:
        raise PacketLUTVerifyError(msg)


def int_pow(base: int, exp: int) -> int:
    """Exact integer exponentiation without Python `**`."""
    require_ok(type(base) is int and type(exp) is int and exp >= 0, "int_pow requires non-negative strict ints")
    result = 1
    b = base
    e = exp
    while e > 0:
        if e & 1:
            result = result * b
        b = b * b
        e = e >> 1
    return result


def parse_bounded_int(raw: str, max_digits: int = 24) -> int:
    s = raw.strip()
    require_ok(
        re.fullmatch(r"-?[0-9]+", s) is not None,
        f"Expected ASCII integer literal, got {raw!r}",
    )
    digits = s[1:] if s.startswith("-") else s
    require_ok(len(digits) <= max_digits, f"Integer literal exceeds {max_digits} digits")
    return int(s)


def read_bytes_nofollow(path: Path) -> bytes:
    require_ok(not path.is_symlink(), f"Symlink forbidden: {path.name}")
    flags = os.O_RDONLY | (os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0)
    fd = os.open(str(path), flags)
    try:
        chunks = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_utf8_no_crlf(path: Path) -> str:
    raw = read_bytes_nofollow(path)
    require_ok(b"\r" not in raw, f"CR byte forbidden in {path.name}")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PacketLUTVerifyError(f"Invalid UTF-8 in {path.name}: {exc}") from exc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(read_bytes_nofollow(path))


def _reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out = {}
    for k, v in pairs:
        require_ok(k not in out, f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_bad_constant(tok: str) -> object:
    raise PacketLUTVerifyError(f"Forbidden JSON constant: {tok!r}")


def load_json_strict(text: str) -> object:
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_dup_keys,
            parse_constant=_reject_bad_constant,
            parse_float=_reject_bad_constant,
        )
    except PacketLUTVerifyError:
        raise
    except json.JSONDecodeError as exc:
        raise PacketLUTVerifyError(f"Invalid JSON: {exc}") from exc


def dumps_json_canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


# ===========================================================================
# Exact Integer Contract: 66 B Obstruction, 64 B Packet, Bijection, & LUT
# ===========================================================================

def verify_uint16_packing(idx: int, rad: int, packed_override: int | None = None) -> int:
    require_ok(type(idx) is int and 0 <= idx < 1024, "V720 index out of 10-bit range")
    require_ok(type(rad) is int and 0 <= rad < 64, "E3M3 radius out of 6-bit range")
    bit_packed = (rad << 10) | idx
    linear_packed = idx + 1024 * rad
    require_ok(bit_packed == linear_packed, "Bitwise OR pack differs from linear pack")
    packed = bit_packed if packed_override is None else packed_override
    require_ok(type(packed) is int and 0 <= packed < 65536, "Packed word out of uint16_t range")
    require_ok(packed % 1024 == idx and packed // 1024 == rad, "uint16 bit-pack/unpack mismatch")
    return packed


def verify_v720_packet_and_lut_contract(
    legacy_bits: int = 528,
    v720_idx_bits: int = 10,
    v720_rad_bits: int = 6,
    codebook_size: int = 720,
    cache_line_bytes: int = 64,
    warp_lanes: int = 32,
    antipodal_axes: int = 60,
    reg_cap: int = 48,
    vram_8b_layers: int = 32,
    vram_3b_layers: int = 36,
    exhaustive_bijection: bool = True,
) -> dict[str, object]:
    for name, val in (
        ("legacy_bits", legacy_bits),
        ("v720_idx_bits", v720_idx_bits),
        ("v720_rad_bits", v720_rad_bits),
        ("codebook_size", codebook_size),
        ("cache_line_bytes", cache_line_bytes),
        ("warp_lanes", warp_lanes),
        ("antipodal_axes", antipodal_axes),
        ("reg_cap", reg_cap),
        ("vram_8b_layers", vram_8b_layers),
        ("vram_3b_layers", vram_3b_layers),
    ):
        require_ok(type(val) is int and val > 0, f"{name} must be a positive strict int")

    require_ok(legacy_bits == 16 + 32 * 4 + 32 * 12, "Legacy 66 B packet bit count mismatch")
    legacy_bytes = legacy_bits // 8
    require_ok(legacy_bytes * 8 == legacy_bits, "Legacy packet bit count not byte-aligned")
    require_ok(legacy_bytes % cache_line_bytes != 0, "Legacy packet must fail cache-line alignment")
    legacy_lines = (legacy_bytes + cache_line_bytes - 1) // cache_line_bytes
    require_ok(legacy_lines == 2, "Legacy packet cache lines != 2")
    for k in range(1, 32):
        require_ok((legacy_bytes * k) % cache_line_bytes != 0, f"Unexpected alignment at stride {k}")
    require_ok((legacy_bytes * 32) % cache_line_bytes == 0, "Minimal aligned stride 32 failed")

    v720_bits = 32 * (v720_idx_bits + v720_rad_bits)
    require_ok(v720_bits == 512, "V720 packet bits != 512")
    v720_bytes = v720_bits // 8
    require_ok(v720_bytes % cache_line_bytes == 0, "V720 packet not cache-line aligned")
    v720_lines = (v720_bytes + cache_line_bytes - 1) // cache_line_bytes
    require_ok(v720_lines == 1, "V720 packet cache lines != 1")
    idx_cap = int_pow(2, v720_idx_bits)
    require_ok(codebook_size <= idx_cap, "V720 index width cannot address codebook")
    spare_codes = idx_cap - codebook_size

    vram_8b_fp16 = vram_8b_layers * 2 * 8 * 32768 * 256
    vram_8b_v720 = vram_8b_layers * 2 * 8 * 32768 * v720_bytes
    gib = int_pow(2, 30)
    mib = int_pow(2, 20)
    require_ok(vram_8b_fp16 == 4 * gib and vram_8b_v720 == 1 * gib, "8B GQA-8 32k KV VRAM mismatch")
    vram_3b_fp16 = vram_3b_layers * 2 * 2 * 32768 * 256
    vram_3b_v720 = vram_3b_layers * 2 * 2 * 32768 * v720_bytes
    require_ok(vram_3b_fp16 == 1152 * mib and vram_3b_v720 == 288 * mib, "3B GQA-2 32k KV VRAM mismatch")

    require_ok(antipodal_axes > reg_cap, "Axis-major LUT must exceed zero-spill register cap")
    axis_major_excess = antipodal_axes - reg_cap
    warp_axis_regs = warp_lanes * antipodal_axes
    warp_axis_bytes = warp_axis_regs * 4
    transposed_regs = (antipodal_axes + warp_lanes - 1) // warp_lanes
    require_ok(transposed_regs == 2 and transposed_regs <= reg_cap, "Token-transposed LUT regs != 2")
    require_ok(warp_lanes < antipodal_axes <= transposed_regs * warp_lanes, "Warp-tiling bracket failed")
    pressure_cut = antipodal_axes // transposed_regs
    require_ok(pressure_cut == 30 and pressure_cut * transposed_regs == antipodal_axes, "Register pressure cut != 30x")

    bijection_words = 0
    if exhaustive_bijection:
        seen = bytearray(65536)
        for rad in range(64):
            base_word = rad << 10
            for idx in range(1024):
                w = base_word | idx
                require_ok(w == idx + 1024 * rad, "Bitwise/linear pack mismatch")
                require_ok(w % 1024 == idx and w // 1024 == rad, "uint16 unpack mismatch")
                require_ok(seen[w] == 0, "Duplicate packed uint16 word")
                seen[w] = 1
        require_ok(sum(seen) == 65536, "Bijection surjectivity mismatch")
        bijection_words = 65536
    else:
        for idx in (0, 1, 119, 120, 511, 719, 1023):
            for rad in (0, 1, 31, 63):
                verify_uint16_packing(idx, rad)
                bijection_words = bijection_words + 1

    return {
        "legacy_packet_bytes": legacy_bytes,
        "legacy_packet_cache_lines": legacy_lines,
        "legacy_min_aligned_stride": 32,
        "v720_packet_bytes": v720_bytes,
        "v720_packet_cache_lines": v720_lines,
        "v720_effective_bpw": v720_bits // 128,
        "v720_compression_factor": (128 * 16) // v720_bits,
        "v720_codebook_size": codebook_size,
        "v720_index_capacity": idx_cap,
        "v720_spare_codes": spare_codes,
        "vram_8b_gib_q": f"{vram_8b_v720 // gib}/{vram_8b_fp16 // gib}",
        "vram_3b_mib_q": f"{vram_3b_v720 // mib}/{vram_3b_fp16 // mib}",
        "lut_axis_major_regs": antipodal_axes,
        "lut_axis_major_excess_over_cap": axis_major_excess,
        "lut_warp_axis_major_regs": warp_axis_regs,
        "lut_warp_axis_major_bytes": warp_axis_bytes,
        "lut_transposed_regs": transposed_regs,
        "lut_pressure_cut_factor": pressure_cut,
        "uint16_bijection_words_verified": bijection_words,
    }


# ===========================================================================
# Lean 4.36.0 Static Audit, Axiom Log Parser, & Optional Live Kernel Replay
# ===========================================================================

def _scan_lean_interp_string(src: str, i: int, out: list[str]) -> tuple[int, bool]:
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "\\" and i + 1 < n:
            out.append("  ")
            i = i + 2
        elif ch == "{":
            out.append(" ")
            return i + 1, True
        elif ch == '"':
            out.append(" ")
            return i + 1, False
        else:
            out.append("\n" if ch == "\n" else " ")
            i = i + 1
    raise PacketLUTVerifyError("Unclosed Lean interpolated string")


def strip_lean_comments_and_strings(src: str) -> str:
    """Character-by-character nested-comment, raw/interp string, & char-literal stripper."""
    out = []
    n = len(src)
    i = 0
    comment_depth = 0
    interp_stack = []
    special = frozenset("/-r!\"'{}")
    while i < n:
        ch = src[i]
        if comment_depth == 0 and ch not in special:
            out.append(ch)
            i = i + 1
            continue
        nxt = src[i + 1] if i + 1 < n else ""
        if comment_depth > 0:
            if ch == "/" and nxt == "-":
                comment_depth = comment_depth + 1
                out.append("  ")
                i = i + 2
            elif ch == "-" and nxt == "/":
                comment_depth = comment_depth - 1
                out.append("  ")
                i = i + 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i = i + 1
        elif ch == "/" and nxt == "-":
            comment_depth = 1
            out.append("  ")
            i = i + 2
        elif ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i = i + 1
        elif ch == "r" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in "_'")):
            k = i + 1
            while k < n and src[k] == "#":
                k = k + 1
            if k < n and src[k] == '"':
                end_marker = '"' + ("#" * (k - (i + 1)))
                out.append(" " * (k - i + 1))
                i = k + 1
                closed = False
                while i < n:
                    if src.startswith(end_marker, i):
                        out.append(" " * len(end_marker))
                        i = i + len(end_marker)
                        closed = True
                        break
                    out.append("\n" if src[i] == "\n" else " ")
                    i = i + 1
                require_ok(closed, "Unclosed Lean raw string")
                continue
            out.append(ch)
            i = i + 1
        elif ch == "!" and nxt == '"' and i > 0 and (src[i - 1].isalnum() or src[i - 1] == "_"):
            out.append("  ")
            i = i + 2
            i, entered_brace = _scan_lean_interp_string(src, i, out)
            if entered_brace:
                interp_stack.append(1)
        elif ch == "{" and len(interp_stack) > 0:
            interp_stack[-1] = interp_stack[-1] + 1
            out.append(ch)
            i = i + 1
        elif ch == "}" and len(interp_stack) > 0:
            interp_stack[-1] = interp_stack[-1] - 1
            if interp_stack[-1] == 0:
                interp_stack.pop()
                out.append(" ")
                i = i + 1
                i, entered_brace = _scan_lean_interp_string(src, i, out)
                if entered_brace:
                    interp_stack.append(1)
            else:
                out.append(ch)
                i = i + 1
        elif ch == '"':
            out.append(" ")
            i = i + 1
            closed = False
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i = i + 2
                elif src[i] == '"':
                    out.append(" ")
                    i = i + 1
                    closed = True
                    break
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i = i + 1
            require_ok(closed, "Unclosed Lean string literal")
        elif ch == "'":
            prev_is_id = i > 0 and (src[i - 1].isalnum() or src[i - 1] in "_'")
            if not prev_is_id:
                end_j = -1
                if i + 1 < n and src[i + 1] == "\\":
                    if i + 5 < n and src[i + 2] == "x" and src[i + 5] == "'":
                        end_j = i + 5
                    elif i + 7 < n and src[i + 2] == "u" and src[i + 7] == "'":
                        end_j = i + 7
                    elif i + 3 < n and src[i + 3] == "'":
                        end_j = i + 3
                elif i + 2 < n and src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                    end_j = i + 2
                if end_j > i:
                    out.append(" " * (end_j - i + 1))
                    i = end_j + 1
                    continue
            out.append(ch)
            i = i + 1
        else:
            out.append(ch)
            i = i + 1
    require_ok(comment_depth == 0, "Unclosed Lean block comment")
    require_ok(len(interp_stack) == 0, "Unclosed Lean string interpolation")
    return "".join(out)


def check_lean_banned_tokens(cleaned: str, filename: str) -> None:
    special = [re.escape(tok) for tok in BANNED_LEAN_TOKENS if tok.startswith("#") or tok.startswith("@")]
    words = [re.escape(tok) for tok in BANNED_LEAN_TOKENS if not (tok.startswith("#") or tok.startswith("@"))]
    pat = "|".join(special + [r"\b(?:" + "|".join(words) + r")\b"])
    m = re.search(pat, cleaned)
    require_ok(m is None, f"Banned Lean token {m.group(0) if m is not None else ''!r} in {filename}")


def parse_axiom_audit_log(log_text: str, module: str, theorem_names: list[str]) -> list[str]:
    lines = [ln.strip() for ln in log_text.splitlines() if ln.strip()]
    require_ok(len(lines) == len(theorem_names), f"Axiom log line count {len(lines)} != {len(theorem_names)}")
    seen = []
    prefix = module + "."
    for ln in lines:
        for bad in FORBIDDEN_AXIOMS:
            require_ok(bad not in ln, f"Forbidden axiom {bad!r} in log line: {ln!r}")
        m = re.fullmatch(r"'([A-Za-z0-9_.]+)' does not depend on any axioms", ln)
        require_ok(m is not None, f"Unexpected axiom audit line: {ln!r}")
        full_name = m.group(1)
        require_ok(full_name.startswith(prefix), f"Axiom line module mismatch: {full_name!r}")
        seen.append(full_name[len(prefix):])
    require_ok(seen == theorem_names, "Axiom audit theorem order/set mismatch")
    return seen


def audit_lean_contract(lean_dir: Path) -> dict[str, object]:
    toolchain = read_utf8_no_crlf(lean_dir.joinpath("lean-toolchain")).strip()
    require_ok(toolchain == "leanprover/lean4:v4.36.0", f"Unexpected lean-toolchain: {toolchain!r}")

    manifest_path = lean_dir.joinpath("lake-manifest.json")
    manifest = load_json_strict(read_utf8_no_crlf(manifest_path))
    require_ok(isinstance(manifest, dict) and manifest.get("packages") == [], "lake-manifest.json packages must be []")

    lakefile_text = read_utf8_no_crlf(lean_dir.joinpath("lakefile.toml"))
    try:
        lake_cfg = tomllib.loads(lakefile_text)
    except tomllib.TOMLDecodeError as exc:
        raise PacketLUTVerifyError(f"Invalid lakefile.toml: {exc}") from exc
    allowed_lake_keys = {"name", "version", "defaultTargets", "lean_lib"}
    require_ok(
        set(lake_cfg.keys()) <= allowed_lake_keys,
        f"lakefile.toml has forbidden keys: {sorted(set(lake_cfg.keys()) - allowed_lake_keys)}",
    )
    lean_libs = lake_cfg.get("lean_lib")
    require_ok(isinstance(lean_libs, list), "lakefile.toml lean_lib must be list")
    lib_names = []
    for entry in lean_libs:
        require_ok(isinstance(entry, dict) and set(entry.keys()) == {"name"}, "Unexpected lean_lib options")
        lib_names.append(entry["name"])
    require_ok(
        "ProximityBarrierSilicon" in lib_names and "SixHundredCellPacketLUT" in lib_names,
        f"lakefile.toml must declare both ProximityBarrierSilicon and SixHundredCellPacketLUT, got {lib_names!r}",
    )

    module_path = lean_dir.joinpath("SixHundredCellPacketLUT.lean")
    verify_path = lean_dir.joinpath("VerifyPacketLUTAxioms.lean")
    cleaned_map = {}
    for lp in (module_path, verify_path):
        cleaned = strip_lean_comments_and_strings(read_utf8_no_crlf(lp))
        cleaned_map[lp.name] = cleaned
        check_lean_banned_tokens(cleaned, lp.name)
        seen_body = False
        for ln in cleaned.splitlines():
            s_ln = ln.strip()
            if not s_ln:
                continue
            m_imp = re.fullmatch(r"import\s+([A-Za-z0-9_.]+)", s_ln)
            if m_imp is not None:
                require_ok(not seen_body, f"Mid-file Lean import forbidden in {lp.name}")
                imp = m_imp.group(1)
                if lp.name == "SixHundredCellPacketLUT.lean":
                    require_ok(False, f"SixHundredCellPacketLUT.lean must be pure-Init with 0 imports, got {imp!r}")
                require_ok(imp == "SixHundredCellPacketLUT", f"Forbidden Lean import {imp!r} in {lp.name}")
            else:
                require_ok(re.search(r"\bimport\b", s_ln) is None, f"Inline/mid-file Lean import forbidden in {lp.name}")
                seen_body = True
        decls = re.findall(r"(?:^|;)\s*(?:def|theorem)\s+([A-Za-z0-9_.']+)", cleaned, flags=re.MULTILINE)
        require_ok(len(decls) == len(set(decls)), f"Duplicate Lean declaration in {lp.name}")

    mod_clean = cleaned_map["SixHundredCellPacketLUT.lean"]
    bound_constants = 0
    for cname, expected_val in EXPECTED_CONSTANTS.items():
        m = re.search(r"^\s*def\s+" + re.escape(cname) + r"\s*:\s*Nat\s*:=\s*([0-9]+)\s*$", mod_clean, flags=re.MULTILINE)
        require_ok(m is not None, f"Missing Lean constant {cname}")
        actual_val = parse_bounded_int(m.group(1))
        require_ok(actual_val == expected_val, f"Lean constant {cname}={actual_val} != {expected_val}")
        bound_constants = bound_constants + 1

    # Extract top-level contract theorems (outside NatArith helper sub-namespace)
    in_nat_arith = False
    exported_thms = []
    for ln in mod_clean.splitlines():
        st = ln.strip()
        if st == "namespace NatArith":
            in_nat_arith = True
            continue
        if st == "end NatArith":
            in_nat_arith = False
            continue
        if not in_nat_arith:
            mt = re.match(r"^theorem\s+([A-Za-z0-9_]+)\b", st)
            if mt is not None:
                exported_thms.append(mt.group(1))
    require_ok(exported_thms == EXPECTED_THEOREMS, f"Exported theorem list mismatch: {exported_thms!r}")

    verify_clean = cleaned_map["VerifyPacketLUTAxioms.lean"]
    printed_thms = re.findall(
        r"^\s*#print\s+axioms\s+SixHundredCellPacketLUT\.([A-Za-z0-9_]+)\s*$",
        verify_clean,
        flags=re.MULTILINE,
    )
    require_ok(printed_thms == EXPECTED_THEOREMS, "VerifyPacketLUTAxioms.lean #print axioms list mismatch")

    audit_log_path = lean_dir.joinpath("packet_lut_axiom_audit.log")
    parse_axiom_audit_log(read_utf8_no_crlf(audit_log_path), "SixHundredCellPacketLUT", EXPECTED_THEOREMS)

    return {
        "module": "SixHundredCellPacketLUT",
        "theorem_count": len(exported_thms),
        "constants_bound": bound_constants,
        "lean_sha256": sha256_file(module_path),
        "verify_sha256": sha256_file(verify_path),
        "audit_log_sha256": sha256_file(audit_log_path),
        "lakefile_sha256": sha256_file(lean_dir.joinpath("lakefile.toml")),
        "manifest_sha256": sha256_file(manifest_path),
    }


def _default_run_cmd(cmd: list[str], cwd: Path, timeout: int = 240) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (subprocess.SubprocessError, OSError) as exc:
        raise PacketLUTVerifyError(f"Subprocess failed for {cmd[0]}: {exc}") from exc


def run_live_lean_verification(lean_dir: Path, run_cmd_fn=None) -> dict[str, object]:
    """Build ProximityBarrierSilicon + SixHundredCellPacketLUT, run leanchecker --fresh, & check #print axioms."""
    runner = _default_run_cmd if run_cmd_fn is None else run_cmd_fn
    with tempfile.TemporaryDirectory(prefix="v720_packet_lut_lean_") as tmp_str:
        tmp = Path(tmp_str)
        for rel in (
            "lean-toolchain",
            "lakefile.toml",
            "lake-manifest.json",
            "ProximityBarrierSilicon.lean",
            "SixHundredCellPacketLUT.lean",
            "VerifyPacketLUTAxioms.lean",
        ):
            shutil.copy2(lean_dir.joinpath(rel), tmp.joinpath(rel))

        rc_ver, out_ver, err_ver = runner(["lean", "--version"], tmp, 30)
        require_ok(rc_ver == 0, f"lean --version failed: {err_ver}")
        lean_ver = out_ver.strip()
        require_ok("4.36.0" in lean_ver, f"Unexpected Lean version: {lean_ver!r}")

        rc_build, out_build, err_build = runner(
            ["lake", "build", "ProximityBarrierSilicon", "SixHundredCellPacketLUT"],
            tmp,
            240,
        )
        require_ok(rc_build == 0, f"lake build failed (rc={rc_build}): {err_build or out_build}")

        rc_chk, out_chk, err_chk = runner(
            ["lake", "env", "leanchecker", "--fresh", "SixHundredCellPacketLUT"],
            tmp,
            180,
        )
        require_ok(rc_chk == 0, f"leanchecker --fresh SixHundredCellPacketLUT failed (rc={rc_chk}): {err_chk or out_chk}")

        rc_ax, out_ax, err_ax = runner(["lake", "env", "lean", "VerifyPacketLUTAxioms.lean"], tmp, 120)
        require_ok(rc_ax == 0, f"VerifyPacketLUTAxioms.lean failed (rc={rc_ax}): {err_ax or out_ax}")

        seen = parse_axiom_audit_log(out_ax, "SixHundredCellPacketLUT", EXPECTED_THEOREMS)
        disk_log = read_utf8_no_crlf(lean_dir.joinpath("packet_lut_axiom_audit.log"))
        require_ok(out_ax == disk_log, "Live VerifyPacketLUTAxioms output differs from pinned packet_lut_axiom_audit.log")
        axiom_dep_lines = sum(1 for ln in out_ax.splitlines() if "depends on axioms" in ln)
        require_ok(axiom_dep_lines == 0, f"Non-zero axiom dependency count: {axiom_dep_lines}")

        return {
            "lean_version": lean_ver,
            "lake_build_rc": rc_build,
            "leanchecker_rc": rc_chk,
            "verify_axioms_rc": rc_ax,
            "verified_theorems": len(seen),
            "axiom_count": axiom_dep_lines,
        }


# ===========================================================================
# Hardened Python AST & Contract Hygiene Audit
# ===========================================================================

def _fold_str_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and type(node.value) is str:
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_str_expr(node.left)
        right = _fold_str_expr(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _check_block_dup_defs(stmts: list[ast.stmt], filename: str) -> None:
    seen = set()
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            require_ok(st.name not in seen, f"AST_DUP_DEF {st.name} in {filename}")
            seen.add(st.name)
            _check_block_dup_defs(st.body, filename)
        elif isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            _check_block_dup_defs(st.body, filename)
            _check_block_dup_defs(st.orelse, filename)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            _check_block_dup_defs(st.body, filename)
        elif isinstance(st, ast.Try):
            _check_block_dup_defs(st.body, filename)
            for h in st.handlers:
                _check_block_dup_defs(h.body, filename)
            _check_block_dup_defs(st.orelse, filename)
            _check_block_dup_defs(st.finalbody, filename)


def audit_python_source_text(src: str, filename: str) -> dict[str, int]:
    require_ok("\r" not in src, f"CR byte forbidden in {filename}")
    require_ok(HOME_NEEDLE not in src and USERS_NEEDLE not in src, f"Host path leak detected in {filename}")
    tree = ast.parse(src, filename=filename)
    _check_block_dup_defs(tree.body, filename)

    banned_imports = {
        "torch", "numpy", "scipy", "importlib", "ctypes", "pickle",
        "operator", "builtins", "decimal", "cmath",
    }
    banned_calls = {
        "float", "complex", "pow", "eval", "exec", "getattr", "setattr",
        "delattr", "globals", "locals", "vars", "round", "divmod",
        "compile", "__import__",
    }
    banned_attrs = {
        "__truediv__", "__rtruediv__", "__itruediv__", "__pow__", "__rpow__",
        "__ipow__", "__float__", "__complex__", "__builtins__", "__globals__",
        "__subclasses__", "__class__", "__base__", "__bases__", "__mro__",
        "__dict__", "__getattribute__", "__reduce__", "__reduce_ex__",
        "__new__", "attrgetter", "truediv", "modules", "from_float", "from_decimal",
    }
    assert_nodes = 0
    div_nodes = 0
    pow_nodes = 0
    float_nodes = 0
    complex_nodes = 0
    named_expr_nodes = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assert_nodes = assert_nodes + 1
        elif isinstance(node, ast.Div):
            div_nodes = div_nodes + 1
        elif isinstance(node, ast.Pow):
            pow_nodes = pow_nodes + 1
        elif isinstance(node, ast.NamedExpr):
            named_expr_nodes = named_expr_nodes + 1
        elif isinstance(node, (ast.TryStar, ast.Match)):
            require_ok(False, f"Forbidden syntax {type(node).__name__} in {filename}")
        elif isinstance(node, ast.Constant):
            if type(node.value) is float:
                float_nodes = float_nodes + 1
            elif type(node.value) is complex:
                complex_nodes = complex_nodes + 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                require_ok(alias.name.split(".")[0] not in banned_imports, f"Banned import {alias.name} in {filename}")
        elif isinstance(node, ast.ImportFrom):
            require_ok(node.level == 0, f"Relative import forbidden in {filename}")
            for alias in node.names:
                require_ok(alias.name != "*", f"Star import forbidden in {filename}")
            if node.module is not None:
                require_ok(node.module.split(".")[0] not in banned_imports, f"Banned import {node.module} in {filename}")
        elif isinstance(node, ast.Attribute):
            require_ok(node.attr not in banned_attrs, f"Banned attribute {node.attr} in {filename}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                require_ok(node.func.id not in banned_calls, f"Banned call {node.func.id} in {filename}")
            elif isinstance(node.func, ast.Attribute):
                require_ok(node.func.attr not in banned_calls, f"Banned attr call {node.func.attr} in {filename}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            folded = _fold_str_expr(node)
            if folded is not None:
                require_ok(
                    HOME_NEEDLE not in folded and USERS_NEEDLE not in folded,
                    f"Folded host path leak detected in {filename}",
                )

    require_ok(assert_nodes == 0, f"Bare assert forbidden in {filename}")
    require_ok(div_nodes == 0, f"True division `/` forbidden in {filename}")
    require_ok(pow_nodes == 0, f"Power `**` forbidden in {filename}")
    require_ok(named_expr_nodes == 0, f"NamedExpr `:=` forbidden in {filename}")
    require_ok(float_nodes == 0 and complex_nodes == 0, f"Float/complex literal in {filename}")
    return {
        "assert_nodes": assert_nodes,
        "div_nodes": div_nodes,
        "pow_nodes": pow_nodes,
        "float_nodes": float_nodes,
        "complex_nodes": complex_nodes,
        "named_expr_nodes": named_expr_nodes,
    }


def audit_contract_hygiene(repo_root: Path) -> dict[str, object]:
    lean_dir = repo_root.joinpath("lean")
    require_ok(not lean_dir.joinpath(".lake").exists(), ".lake/ directory must not exist in repository")
    for sub in (lean_dir, repo_root.joinpath("verify"), repo_root.joinpath("tests")):
        if sub.is_dir():
            for p in sub.rglob("*"):
                require_ok(p.name != "__pycache__" and p.suffix not in (".pyc", ".pyo"), f"Bytecode artifact forbidden: {p.name}")

    py_path = repo_root.joinpath("verify").joinpath("verify_v720_packet_lut.py")
    ast_stats = audit_python_source_text(read_utf8_no_crlf(py_path), py_path.name)
    test_path = repo_root.joinpath("tests").joinpath("test_v720_packet_lut_r5.py")
    if test_path.is_file():
        audit_python_source_text(read_utf8_no_crlf(test_path), test_path.name)

    for rel in (
        "lean/SixHundredCellPacketLUT.lean",
        "lean/VerifyPacketLUTAxioms.lean",
        "lean/packet_lut_axiom_audit.log",
        "lean/lakefile.toml",
        "lean/lake-manifest.json",
        "lean/lean-toolchain",
    ):
        txt = read_utf8_no_crlf(repo_root.joinpath(rel))
        require_ok(HOME_NEEDLE not in txt and USERS_NEEDLE not in txt, f"Host path leak detected in {rel}")

    return {
        "assert_nodes": ast_stats["assert_nodes"],
        "div_nodes": ast_stats["div_nodes"],
        "pow_nodes": ast_stats["pow_nodes"],
        "float_nodes": ast_stats["float_nodes"],
        "complex_nodes": ast_stats["complex_nodes"],
        "script_sha256": sha256_file(py_path),
    }


# ===========================================================================
# Built-In R5 Must-Fail Controls
# ===========================================================================

def must_fail_control(name: str, expected_regex: str, fn) -> str:
    caught = None
    try:
        fn()
    except PacketLUTVerifyError as exc:
        caught = str(exc)
    require_ok(caught is not None, f"R5 must-fail control unexpectedly PASSED: {name}")
    require_ok(
        re.search(expected_regex, caught) is not None,
        f"R5 control {name} raised wrong error {caught!r} (expected /{expected_regex}/)",
    )
    return name


def run_r5_controls() -> list[str]:
    controls = (
        ("r5_01_legacy_false_64b_claim", "Legacy 66 B packet bit count", lambda: verify_v720_packet_and_lut_contract(legacy_bits=512, exhaustive_bijection=False)),
        ("r5_02_legacy_false_aligned_line", "must fail cache-line alignment", lambda: verify_v720_packet_and_lut_contract(cache_line_bytes=66, exhaustive_bijection=False)),
        ("r5_03_v720_packet_bits_504", "V720 packet bits != 512", lambda: verify_v720_packet_and_lut_contract(v720_rad_bits=5, exhaustive_bijection=False)),
        ("r5_04_v720_index_9bit_overflow", "cannot address codebook", lambda: verify_v720_packet_and_lut_contract(v720_idx_bits=9, v720_rad_bits=7, exhaustive_bijection=False)),
        ("r5_05_vram_8b_layer_mismatch", "8B GQA-8 32k KV VRAM", lambda: verify_v720_packet_and_lut_contract(vram_8b_layers=31, exhaustive_bijection=False)),
        ("r5_06_vram_3b_layer_mismatch", "3B GQA-2 32k KV VRAM", lambda: verify_v720_packet_and_lut_contract(vram_3b_layers=35, exhaustive_bijection=False)),
        ("r5_07_lut_axis_major_fake_cap_64", "exceed zero-spill register cap", lambda: verify_v720_packet_and_lut_contract(reg_cap=64, exhaustive_bijection=False)),
        ("r5_08_lut_wrong_warp_width_64", "Token-transposed LUT regs != 2", lambda: verify_v720_packet_and_lut_contract(warp_lanes=64, exhaustive_bijection=False)),
        ("r5_09_uint16_index_overflow", "index out of 10-bit range", lambda: verify_uint16_packing(1024, 0)),
        ("r5_10_uint16_radius_overflow", "radius out of 6-bit range", lambda: verify_uint16_packing(0, 64)),
        ("r5_11_uint16_tampered_word", "unpack mismatch", lambda: verify_uint16_packing(719, 63, packed_override=718 + 1024 * 63)),
        ("r5_12_lean_axiom_propext_leak", "Forbidden axiom 'propext'", lambda: parse_axiom_audit_log(
            "\n".join(f"'SixHundredCellPacketLUT.{t}' depends on axioms: [propext]" for t in EXPECTED_THEOREMS),
            "SixHundredCellPacketLUT",
            EXPECTED_THEOREMS,
        )),
        ("r5_13_lean_unclosed_comment", "Unclosed Lean block comment", lambda: strip_lean_comments_and_strings("/- unclosed")),
        ("r5_14_lean_char_quote_sorry_bypass", "Banned Lean token 'sorry'", lambda: check_lean_banned_tokens(strip_lean_comments_and_strings('let q := \'"\' ++ sorry'), "bad.lean")),
        ("r5_15_py_ast_bare_assert", "Bare assert forbidden", lambda: audit_python_source_text("assert True\n", "bad.py")),
        ("r5_16_py_ast_div_and_home_leak", "True division", lambda: audit_python_source_text("x = 1 / 2\n", "bad.py")),
    )
    return [must_fail_control(name, pat, fn) for name, pat, fn in controls]


def verify_all(repo_root: Path = REPO_ROOT, live_lean: bool = False, run_cmd_fn=None) -> dict[str, object]:
    lean_dir = repo_root.joinpath("lean")
    contract = verify_v720_packet_and_lut_contract(exhaustive_bijection=True)
    lean_static = audit_lean_contract(lean_dir)
    hygiene = audit_contract_hygiene(repo_root)
    r5_names = run_r5_controls()
    live_info = run_live_lean_verification(lean_dir, run_cmd_fn=run_cmd_fn) if live_lean else None

    result = {
        "schema": "silikernels.v720_packet_lut.verify.v1",
        "status": "PASS",
        "execution_mode": "CPU_ONLY_PURE_ZQ_AND_LEAN436",
        "live_lean_executed": live_lean,
        "contract": contract,
        "lean_static": lean_static,
        "lean_live": live_info,
        "hygiene": hygiene,
        "r5_controls_killed": len(r5_names),
        "r5_controls": r5_names,
    }
    digest = sha256_bytes(dumps_json_canonical(result).encode("utf-8"))
    out = dict(result)
    out["payload_sha256"] = digest
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify V720 64-byte packet & token-transposed LUT Lean 4.36.0 contract")
    parser.add_argument("--check", action="store_true", help="Run exact integer, static Lean, AST hygiene, and R5 checks")
    parser.add_argument("--live-lean", action="store_true", help="Also run isolated Lean 4.36.0 lake build + leanchecker --fresh + VerifyPacketLUTAxioms")
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON output")
    args = parser.parse_args(argv)
    summary = verify_all(REPO_ROOT, live_lean=args.live_lean)
    sys.stdout.write(dumps_json_canonical(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

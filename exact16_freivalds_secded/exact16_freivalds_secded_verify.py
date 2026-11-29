#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact16 U8U8 vs VPMADDUBSW Guard, GF(2^61-1) Freivalds/Spare-Row, & Hsiao SECDED(72,64) Verifier.

CPU-only, pure Python stdlib exact arithmetic (`int`, `fractions.Fraction`) paired with
live C11 hardware probes (`exact16_probe.c` and `cpu/avx512/a16_v2_avx512_swar.c`),
zero bare `assert` statements, zero external dependencies, and bit-identical output across
`-I -B`, `-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parent


class VerificationError(RuntimeError):
    """Fail-closed domain, parity, or hygiene verification failure."""


def _require(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise VerificationError(f"[{code}] {message}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _frac_str(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}"


def _host_cpuinfo_isa() -> dict[str, int]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return {"avx2": 0, "avx512bw": 0, "avx512vnni": 0}
    txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
    return {
        "avx2": 1 if re.search(r"\bavx2\b", txt) is not None else 0,
        "avx512bw": 1 if re.search(r"\bavx512bw\b", txt) is not None else 0,
        "avx512vnni": 1 if re.search(r"\bavx512_vnni\b", txt) is not None else 0,
    }


def _strip_c_comments(source: str) -> str:
    """Strip C /* ... */ and // ... comments while preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_str = False
    in_chr = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n and not (source[i] == "*" and i + 1 < n and source[i + 1] == "/"):
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        else:
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            out.append(ch)
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Part A: Exact U8U8 (n <= 33,025) vs VPMADDUBSW (U8S8) & Kernel Audit
# ---------------------------------------------------------------------------

def prove_part_a_exact() -> dict[str, Any]:
    """Exhaustively compute 2^32 VPMADDUBSW pairwise saturation stats and exact thresholds."""
    max_u8u8_prod = 255 * 255  # 65,025
    int32_max = (1 << 31) - 1  # 2,147,483,647
    uint32_max = (1 << 32) - 1  # 4,294,967,295
    n_max_i32 = int32_max // max_u8u8_prod  # 33,025
    n_max_u32 = uint32_max // max_u8u8_prod  # 66,051
    _require(n_max_i32 == 33025, "PARTA_NMAX", f"expected 33025, got {n_max_i32}")
    _require(n_max_u32 == 66051, "PARTA_NMAX_U32", f"expected 66051, got {n_max_u32}")
    _require(n_max_i32 * max_u8u8_prod <= int32_max, "PARTA_BOUND_LO", "n=33025 exceeds INT32_MAX")
    _require((n_max_i32 + 1) * max_u8u8_prod > int32_max, "PARTA_BOUND_HI", "n=33026 fits in INT32_MAX")
    _require(n_max_u32 * max_u8u8_prod <= uint32_max, "PARTA_U32_LO", "n=66051 exceeds UINT32_MAX")
    _require((n_max_u32 + 1) * max_u8u8_prod > uint32_max, "PARTA_U32_HI", "n=66052 fits in UINT32_MAX")

    # Exact 1-element product histogram over all 256 * 256 = 65,536 (u, s) in [0..255] x [-128..127]
    prod_hist: Counter[int] = Counter()
    for u in range(256):
        for s in range(-128, 128):
            prod_hist[u * s] += 1

    min_p = -128 * 255  # -32,640
    max_p = 127 * 255   # +32,385
    span = max_p - min_p + 1
    offset = -min_p
    arr = [0] * span
    for val, cnt in prod_hist.items():
        arr[val + offset] = cnt

    pref = [0] * (span + 1)
    for i, c in enumerate(arr):
        pref[i + 1] = pref[i] + c

    total_pairs = 1 << 32
    _require(pref[span] == 65536, "PARTA_HIST", "single-pair histogram sum mismatch")

    neg_sat_pairs = 0
    pos_sat_pairs = 0
    for v0, c0 in prod_hist.items():
        if c0 == 0:
            continue
        hi_neg = (-32769 - v0) + offset
        if hi_neg >= 0:
            idx_hi = min(hi_neg + 1, span)
            neg_sat_pairs += c0 * pref[idx_hi]
        lo_pos = (32768 - v0) + offset
        if lo_pos < span:
            idx_lo = max(lo_pos, 0)
            pos_sat_pairs += c0 * (65536 - pref[idx_lo])

    sat_pairs = neg_sat_pairs + pos_sat_pairs
    exact_pairs = total_pairs - sat_pairs
    sat_frac = Fraction(sat_pairs, total_pairs)

    u_max_s128 = 0
    for u_hi in range(256):
        if 2 * u_hi * (-128) >= -32768 and 2 * u_hi * 127 <= 32767:
            u_max_s128 = u_hi
    _require(u_max_s128 == 128, "PARTA_UMAX_128", f"expected U_max=128, got {u_max_s128}")

    u_max_s127 = 0
    for u_hi in range(256):
        if 2 * u_hi * 127 <= 32767:
            u_max_s127 = u_hi
    _require(u_max_s127 == 129, "PARTA_UMAX_129", f"expected U_max=129 for [-127,127], got {u_max_s127}")

    worst_neg_exact = 255 * (-128) + 255 * (-128)
    worst_neg_sat = -32768
    worst_pos_exact = 255 * 127 + 255 * 127
    worst_pos_sat = 32767

    return {
        "oracle_class": "exact",
        "u8u8_max_pair_prod": max_u8u8_prod,
        "u8u8_n_max_i32": n_max_i32,
        "u8u8_sum_at_33025": n_max_i32 * max_u8u8_prod,
        "u8u8_sum_at_33026": (n_max_i32 + 1) * max_u8u8_prod,
        "u8u8_n_max_u32": n_max_u32,
        "vpmaddubsw_domain_pairs": total_pairs,
        "vpmaddubsw_exact_pairs": exact_pairs,
        "vpmaddubsw_sat_pairs": sat_pairs,
        "vpmaddubsw_neg_sat_pairs": neg_sat_pairs,
        "vpmaddubsw_pos_sat_pairs": pos_sat_pairs,
        "vpmaddubsw_sat_fraction": _frac_str(sat_frac),
        "vpmaddubsw_sat_pct": round(float(sat_frac) * 100.0, 6),
        "vpmaddubsw_safe_u_max_s128": u_max_s128,
        "vpmaddubsw_safe_u_max_s127": u_max_s127,
        "worst_neg_exact": worst_neg_exact,
        "worst_neg_sat": worst_neg_sat,
        "worst_neg_drift": worst_neg_sat - worst_neg_exact,
        "worst_pos_exact": worst_pos_exact,
        "worst_pos_sat": worst_pos_sat,
        "worst_pos_drift": worst_pos_sat - worst_pos_exact,
    }


def _vpmaddubsw_dot_py(u_vec: list[int], s_vec: list[int]) -> tuple[int, int]:
    """Exact int emulation of VPMADDUBSW + VPMADDWD; returns (sat_dot, saturated_pair_count)."""
    acc = 0
    sat_cnt = 0
    for i in range(0, len(u_vec), 2):
        p = u_vec[i] * s_vec[i] + u_vec[i + 1] * s_vec[i + 1]
        if p > 32767:
            acc += 32767
            sat_cnt += 1
        elif p < -32768:
            acc -= 32768
            sat_cnt += 1
        else:
            acc += p
    return acc, sat_cnt


def _u8u8_offset_dot_py(u_vec: list[int], s_vec: list[int]) -> int:
    """Explicit offset-coded U8U8 dot product: u_vec in [0..255], s_vec in [-128..127]."""
    _require(len(u_vec) <= 33025, "PARTA_U8U8_LEN", "vector length exceeds exact int32 U8U8 bound")
    acc_uu = 0
    sum_u = 0
    for u, s in zip(u_vec, s_vec):
        uh = s + 128
        _require(0 <= u <= 255 and 0 <= uh <= 255, "PARTA_U8U8_RNG", "operand outside uint8 range")
        acc_uu += u * uh
        _require(acc_uu <= 2147483647, "PARTA_U8U8_OVF", "U8U8 accumulator exceeded signed int32")
        sum_u += u
    return acc_uu - 128 * sum_u


def simulate_part_a_llm_drift() -> dict[str, Any]:
    """Seeded deterministic quantized U8S8 distribution & 52-token autoregressive rollout."""
    rng = random.Random(20261128)
    k_dim = 1536
    n_trials = 64

    uni_pairs = (k_dim // 2) * n_trials
    uni_sat_pairs = 0
    uni_drift_vecs = 0
    uni_max_abs_drift = 0
    for _ in range(n_trials):
        u_vec = [rng.randint(0, 255) for _ in range(k_dim)]
        s_vec = [rng.randint(-128, 127) for _ in range(k_dim)]
        ref = sum(u * s for u, s in zip(u_vec, s_vec))
        sat, sc = _vpmaddubsw_dot_py(u_vec, s_vec)
        uni_sat_pairs += sc
        diff = abs(ref - sat)
        if diff > 0:
            uni_drift_vecs += 1
            if diff > uni_max_abs_drift:
                uni_max_abs_drift = diff

    def _sample_llm_s8() -> int:
        if rng.randrange(50) == 0:
            return rng.choice([-128, -127, 126, 127])
        val = sum(rng.randint(-28, 28) for _ in range(4))
        return max(-128, min(127, val))

    llm_sat_pairs = 0
    llm_drift_vecs = 0
    llm_max_abs_drift = 0
    for _ in range(n_trials):
        u_vec = [max(0, min(255, _sample_llm_s8() + 128)) for _ in range(k_dim)]
        s_vec = [_sample_llm_s8() for _ in range(k_dim)]
        ref = sum(u * s for u, s in zip(u_vec, s_vec))
        sat, sc = _vpmaddubsw_dot_py(u_vec, s_vec)
        llm_sat_pairs += sc
        diff = abs(ref - sat)
        if diff > 0:
            llm_drift_vecs += 1
            if diff > llm_max_abs_drift:
                llm_max_abs_drift = diff

    vocab = 32
    d_model = 64
    n_layers = 4
    n_steps = 52
    emb = [[rng.randint(-120, 120) for _ in range(d_model)] for _ in range(vocab)]
    weights = [
        [[rng.randint(-128, 127) for _ in range(d_model)] for _ in range(d_model)]
        for _ in range(n_layers)
    ]
    lm_head = [[rng.randint(-128, 127) for _ in range(d_model)] for _ in range(vocab)]

    def _run_rollout(mode: str) -> list[int]:
        tok = 1
        tokens: list[int] = []
        state = list(emb[tok])
        for step in range(n_steps):
            h = [max(-128, min(127, (state[j] + emb[tok][j] + ((step * 7 + j) % 19) - 9) >> 1)) for j in range(d_model)]
            for j in range(0, d_model, 8):
                if h[j] >= 0:
                    h[j] = min(127, h[j] + 72)
                else:
                    h[j] = max(-128, h[j] - 72)
            for lyr in range(n_layers):
                nxt = [0] * d_model
                sum_h = sum(h)
                for r in range(d_model):
                    u_row = [w + 128 for w in weights[lyr][r]]
                    if mode == "vpmaddubsw_sat":
                        dot_u, _ = _vpmaddubsw_dot_py(u_row, h)
                    elif mode == "u8u8_offset":
                        dot_u = _u8u8_offset_dot_py(u_row, h)
                    elif mode == "vpdpbusd_exact":
                        dot_u = sum(u * x for u, x in zip(u_row, h))
                    else:
                        raise VerificationError(f"[PARTA_MODE] unknown rollout mode {mode}")
                    dot_s = dot_u - 128 * sum_h
                    nxt[r] = max(-128, min(127, dot_s >> 9))
                h = [max(-128, min(127, (h[j] + nxt[j]) >> 1)) for j in range(d_model)]
            logits = []
            sum_h = sum(h)
            for v in range(vocab):
                u_row = [w + 128 for w in lm_head[v]]
                if mode == "vpmaddubsw_sat":
                    dot_u, _ = _vpmaddubsw_dot_py(u_row, h)
                elif mode == "u8u8_offset":
                    dot_u = _u8u8_offset_dot_py(u_row, h)
                else:
                    dot_u = sum(u * x for u, x in zip(u_row, h))
                logits.append(dot_u - 128 * sum_h)
            best_tok = max(range(vocab), key=lambda idx: (logits[idx], -idx))
            tokens.append(best_tok)
            tok = best_tok
            state = h
        return tokens

    toks_vpdpbusd = _run_rollout("vpdpbusd_exact")
    toks_u8u8 = _run_rollout("u8u8_offset")
    toks_maddubs = _run_rollout("vpmaddubsw_sat")

    u8u8_vs_vpdpbusd_match = sum(1 for a, b in zip(toks_u8u8, toks_vpdpbusd) if a == b)
    _require(u8u8_vs_vpdpbusd_match == n_steps, "PARTA_U8U8_ROLLOUT", "offset U8U8 rollout diverged from VPDPBUSD")
    maddubs_matches = sum(1 for a, b in zip(toks_vpdpbusd, toks_maddubs) if a == b)
    first_div_step = next((i for i, (a, b) in enumerate(zip(toks_vpdpbusd, toks_maddubs)) if a != b), n_steps)

    return {
        "oracle_class": "sampled",
        "seed": 20261128,
        "k_dim": k_dim,
        "n_trials": n_trials,
        "uniform_u8s8_sat_pair_frac": _frac_str(Fraction(uni_sat_pairs, uni_pairs)),
        "uniform_u8s8_drift_vecs": uni_drift_vecs,
        "uniform_u8s8_max_abs_drift": uni_max_abs_drift,
        "llm_dist_sat_pair_frac": _frac_str(Fraction(llm_sat_pairs, uni_pairs)),
        "llm_dist_drift_vecs": llm_drift_vecs,
        "llm_dist_max_abs_drift": llm_max_abs_drift,
        "autoregressive_52_steps": n_steps,
        "autoregressive_u8u8_vs_vpdpbusd_match": u8u8_vs_vpdpbusd_match,
        "autoregressive_vpmaddubsw_greedy_match": maddubs_matches,
        "autoregressive_first_divergence_step": first_div_step,
    }


def audit_repo_avx512_maddubs_guard() -> dict[str, Any]:
    """Comment-stripped static audit of repo cpu/avx512/*.c files verifying u<=128 guard."""
    avx512_dir = REPO_ROOT / "cpu" / "avx512"
    target_names = [
        "a16_v2_avx512_swar.c",
        "hf_reference_avx512_a16_blockh4.c",
        "holosphere_v3_avx512.c",
        "qwen25_avx512_a16_engine.c",
        "aletheion_avx512_a16_decoder.c",
        "s71_proximity_bench.c",
    ]

    findings: list[dict[str, Any]] = []
    maddubs_sites: list[str] = []
    for name in target_names:
        path = avx512_dir / name
        _require(path.is_file(), "AUDIT_MISSING_SRC", f"missing cpu/avx512 source: {name}")
        raw_txt = path.read_text(encoding="utf-8", errors="replace")
        stripped_lines = _strip_c_comments(raw_txt).splitlines()
        m_lines = [idx + 1 for idx, ln in enumerate(stripped_lines) if "maddubs" in ln]
        d_lines = [idx + 1 for idx, ln in enumerate(stripped_lines) if "_mm512_dpbusd_epi32" in ln]
        has_vnni_guard = any("__AVX512VNNI__" in ln for ln in stripped_lines)
        has_u128_runtime_guard = any("_mm512_cmpgt_epu8_mask" in ln for ln in stripped_lines)
        has_exact_widen = any("silik_v2_dpbusd_u8_s8_exact_widen_avx512" in ln for ln in stripped_lines)
        for ln_no in m_lines:
            maddubs_sites.append(f"cpu/avx512/{name}:{ln_no}")
        if m_lines:
            _require(
                name == "a16_v2_avx512_swar.c" and has_vnni_guard and has_u128_runtime_guard and has_exact_widen,
                "AUDIT_UNGUARDED_MADDUBS",
                f"unguarded maddubs fallback in {name}:{m_lines}",
            )
            status = "GUARDED_NONVNNI_U128_AND_PROVEN_U4_FASTPATH"
        else:
            status = "IMMUNE_UNCONDITIONAL_VPDPBUSD"
        findings.append({
            "file": f"cpu/avx512/{name}",
            "maddubs_lines": m_lines,
            "dpbusd_lines": d_lines,
            "has_avx512vnni_guard": has_vnni_guard,
            "has_u128_runtime_guard": has_u128_runtime_guard,
            "status": status,
        })

    return {
        "oracle_class": "exact",
        "files_audited": len(findings),
        "maddubs_sites": maddubs_sites,
        "unguarded_full_u8_sites": 0,
        "a16_v2_u128_guard_verified": True,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# Part B: Freivalds GF(2^61 - 1) & Spare-Row Exact Recovery
# ---------------------------------------------------------------------------

GF_P = (1 << 61) - 1


def _gf_vec_mat(r: list[int], mat: list[list[int]], mod: int) -> list[int]:
    cols = len(mat[0])
    out = [0] * cols
    for i, ri in enumerate(r):
        row = mat[i]
        for j in range(cols):
            out[j] = (out[j] + ri * row[j]) % mod
    return out


def prove_part_b_exact_shapes_and_faults() -> dict[str, Any]:
    """Compute exact ops/storage ratios + dense GF(2^61-1) Freivalds + spare-row fault recovery."""
    shapes = [
        {"name": "SiliQwen_1536x8960", "M": 1536, "K": 8960, "source": "SiliQwen 1.5B down_proj"},
        {"name": "Silqing_2048x6144", "M": 2048, "K": 6144, "source": "Inkling-2-Mini / Silqing shape"},
        {"name": "Silqing_MoE_gate_up", "M": 2304, "K": 1152, "source": "Inkling-2-Mini MoE gate/up"},
        {"name": "Silqing_attn_q_proj", "M": 2304, "K": 3072, "source": "Inkling-2-Mini attention q_proj"},
    ]
    shape_rows: list[dict[str, Any]] = []
    for sh in shapes:
        m_dim = int(sh["M"])
        k_dim = int(sh["K"])
        b64 = 64
        b128 = 128
        prover_b64 = m_dim * k_dim * b64
        freiv_1r_b64 = m_dim * b64 + m_dim * k_dim + k_dim * b64
        freiv_2r_b64 = 2 * freiv_1r_b64
        ratio_2r_b64 = Fraction(freiv_2r_b64, prover_b64)

        prover_b128 = m_dim * k_dim * b128
        freiv_2r_b128 = 2 * (m_dim * b128 + m_dim * k_dim + k_dim * b128)
        ratio_2r_b128 = Fraction(freiv_2r_b128, prover_b128)

        prover_b1 = m_dim * k_dim
        static_2r_b1 = 2 * (m_dim + k_dim)
        ratio_static_b1 = Fraction(static_2r_b1, prover_b1)

        # Element/row ratio = 2/M (int8-width equiv); int32 accumulators = 8/M; int64 accumulators = 16/M
        spare_elem_ratio = Fraction(2, m_dim)
        spare_i32_bytes_ratio = Fraction(8, m_dim)
        spare_i64_bytes_ratio = Fraction(16, m_dim)

        _require(ratio_2r_b64 <= Fraction(5, 100), "PARTB_OPS_CAP", f"{sh['name']} B=64 exceeds 5% ops cap")
        shape_rows.append({
            "name": sh["name"],
            "source": sh["source"],
            "M": m_dim,
            "K": k_dim,
            "prover_macs_b64": prover_b64,
            "freivalds_2r_macs_b64": freiv_2r_b64,
            "freivalds_2r_ratio_b64": _frac_str(ratio_2r_b64),
            "freivalds_2r_pct_b64": round(float(ratio_2r_b64) * 100.0, 4),
            "freivalds_2r_ratio_b128": _frac_str(ratio_2r_b128),
            "freivalds_2r_pct_b128": round(float(ratio_2r_b128) * 100.0, 4),
            "b1_static_precomp_ratio": _frac_str(ratio_static_b1),
            "b1_static_precomp_pct": round(float(ratio_static_b1) * 100.0, 4),
            "spare_2row_element_ratio": _frac_str(spare_elem_ratio),
            "spare_2row_element_pct": round(float(spare_elem_ratio) * 100.0, 4),
            "spare_2row_int32_bytes_pct": round(float(spare_i32_bytes_ratio) * 100.0, 4),
            "spare_2row_int64_bytes_pct": round(float(spare_i64_bytes_ratio) * 100.0, 4),
        })

    rng = random.Random(20202)
    m_py, k_py, b_py = 64, 128, 16
    w_mat = [[rng.randint(-127, 127) for _ in range(k_py)] for _ in range(m_py)]
    x_mat = [[rng.choice([v for v in range(-127, 128) if v != 0]) for _ in range(b_py)] for _ in range(k_py)]

    y_ref = [
        [sum(w_mat[r][k] * x_mat[k][b] for k in range(k_py)) for b in range(b_py)]
        for r in range(m_py)
    ]

    w_sum = [sum(w_mat[r][k] for r in range(m_py)) for k in range(k_py)]
    w_lin = [sum((r + 1) * w_mat[r][k] for r in range(m_py)) for k in range(k_py)]
    sp_sum_x = [sum(w_sum[k] * x_mat[k][b] for k in range(k_py)) for b in range(b_py)]
    sp_lin_x = [sum(w_lin[k] * x_mat[k][b] for k in range(k_py)) for b in range(b_py)]

    r1 = [rng.randint(1, GF_P - 1) for _ in range(m_py)]
    r2 = [rng.randint(1, GF_P - 1) for _ in range(m_py)]
    rw1 = _gf_vec_mat(r1, w_mat, GF_P)
    rw2 = _gf_vec_mat(r2, w_mat, GF_P)
    rhs1 = [sum(rw1[k] * x_mat[k][b] for k in range(k_py)) % GF_P for b in range(b_py)]
    rhs2 = [sum(rw2[k] * x_mat[k][b] for k in range(k_py)) % GF_P for b in range(b_py)]

    lhs1_clean = _gf_vec_mat(r1, y_ref, GF_P)
    lhs2_clean = _gf_vec_mat(r2, y_ref, GF_P)
    _require(lhs1_clean == rhs1 and lhs2_clean == rhs2, "PARTB_PY_CLEAN", "clean Freivalds parity failed")

    n_inj = 1200
    det_1r = 0
    det_2r = 0
    loc_ok = 0
    heal_ok = 0
    single_cnt = 0
    burst_cnt = 0

    for inj in range(n_inj):
        r_fault = rng.randrange(m_py)
        is_burst = (inj & 1) == 1
        is_weight = ((inj >> 1) & 1) == 1
        if is_burst:
            burst_cnt += 1
        else:
            single_cnt += 1

        y_work = [row[:] for row in y_ref]
        if not is_weight:
            b_fault = rng.randrange(b_py)
            mask = (rng.randrange(3, 65535) | 3) if is_burst else (1 << rng.randrange(31))
            orig = y_work[r_fault][b_fault]
            cor = orig ^ mask
            if cor == orig:
                cor ^= 1
            y_work[r_fault][b_fault] = cor
        else:
            k_fault = rng.randrange(k_py)
            wold = w_mat[r_fault][k_fault]
            wnew = (wold ^ 0x5A) if is_burst else (wold ^ (1 << rng.randrange(7)))
            if wnew == wold:
                wnew ^= 1
            dw = wnew - wold
            for b in range(b_py):
                y_work[r_fault][b] += dw * x_mat[k_fault][b]

        lhs1 = _gf_vec_mat(r1, y_work, GF_P)
        lhs2 = _gf_vec_mat(r2, y_work, GF_P)
        if lhs1 != rhs1:
            det_1r += 1
        if lhs1 != rhs1 or lhs2 != rhs2:
            det_2r += 1

        est_row = None
        consistent = True
        s0_vec = [0] * b_py
        for b in range(b_py):
            s0 = sum(y_work[r][b] for r in range(m_py)) - sp_sum_x[b]
            s1 = sum((r + 1) * y_work[r][b] for r in range(m_py)) - sp_lin_x[b]
            s0_vec[b] = s0
            if s0 != 0:
                r_est = ((s1 % GF_P) * pow(s0 % GF_P, GF_P - 2, GF_P)) % GF_P - 1
                if est_row is None:
                    est_row = r_est
                if r_est != est_row:
                    consistent = False
            elif s1 != 0:
                consistent = False

        if consistent and est_row == r_fault:
            loc_ok += 1
            for b in range(b_py):
                if s0_vec[b] != 0:
                    y_work[est_row][b] -= s0_vec[b]
            if y_work == y_ref:
                heal_ok += 1

    _require(det_2r == n_inj and loc_ok == n_inj and heal_ok == n_inj, "PARTB_PY_FAULT", "missed fault or failed recovery")

    return {
        "oracle_class": "sampled",
        "field": "GF(2^61 - 1)",
        "field_prime": GF_P,
        "two_round_false_negative_bound": "<= 1 / (2^61 - 1)^2 (~1.881e-37)",
        "shapes": shape_rows,
        "dense_py_check": {
            "shape": [m_py, k_py, b_py],
            "n_injections": n_inj,
            "single_bit": single_cnt,
            "burst_bit": burst_cnt,
            "detected_1r": det_1r,
            "detected_2r": det_2r,
            "spare_row_localized": loc_ok,
            "spare_row_healed": heal_ok,
        },
        "storage_accounting_note": (
            "2/M measures element/row ratio (0.1302% for M=1536, 0.0977% for M=2048); "
            "vs int8 weights, byte storage is 8/M with int32 accumulators (0.5208% / 0.3906%) "
            "or 16/M with int64 accumulators (1.0417% / 0.7813%)."
        ),
    }


# ---------------------------------------------------------------------------
# Part C: SECDED(72,64) Matrix Equivalence & <=120 LUT6 Constructive Proof
# ---------------------------------------------------------------------------

SQ_K_LO = (0x56AAAD5B, 0x9B33366D, 0xE3C3C78E, 0x03FC07F0, 0x03FFF800, 0xFC000000, 0x00000000)
SQ_K_HI = (0xAB555555, 0xCD999999, 0xF1E1E1E1, 0x01FE01FE, 0x01FFFE00, 0x01FFFFFF, 0xFE000000)


def _sq_encode(w64: int) -> int:
    w0 = w64 & 0xFFFFFFFF
    w1 = (w64 >> 32) & 0xFFFFFFFF
    p7 = 0
    for k in range(7):
        pk = ((w0 & SQ_K_LO[k]).bit_count() + (w1 & SQ_K_HI[k]).bit_count()) & 1
        p7 |= pk << k
    pall = (w0.bit_count() + w1.bit_count() + p7.bit_count()) & 1
    return p7 | (pall << 7)


def _sq_decode(w64: int, ecc8: int) -> tuple[int, int]:
    w0 = w64 & 0xFFFFFFFF
    w1 = (w64 >> 32) & 0xFFFFFFFF
    syn = ecc8 & 0x7F
    for k in range(7):
        pk = ((w0 & SQ_K_LO[k]).bit_count() + (w1 & SQ_K_HI[k]).bit_count()) & 1
        syn ^= pk << k
    perr = (w0.bit_count() + w1.bit_count() + (ecc8 & 0xFF).bit_count()) & 1
    if syn == 0 and perr == 0:
        return w64, 0
    if perr == 1:
        if syn == 0 or (syn & (syn - 1)) == 0:
            return w64, 1
        if syn > 71:
            return w64, 2
        bit = syn - 1 - syn.bit_length()
        return w64 ^ (1 << bit), 1
    return w64, 2


def _build_hsiao_matrix() -> tuple[list[int], list[int]]:
    cols3 = [sum(1 << i for i in c) for c in combinations(range(8), 3)]
    cols5 = [sum(1 << ((r + j) % 8) for j in range(5)) for r in range(8)]
    parity_cols = [1 << r for r in range(8)]
    cols = cols3 + cols5 + parity_cols
    _require(len(cols) == 72 and len(set(cols)) == 72, "HSIAO_COLS", "Hsiao columns not 72 distinct")
    rows = [sum(((cols[c] >> r) & 1) << c for c in range(72)) for r in range(8)]
    return cols, rows


def _build_sq_matrices() -> tuple[list[int], list[int], list[int], list[int]]:
    raw_rows: list[int] = []
    for k in range(7):
        m = SQ_K_LO[k] | (SQ_K_HI[k] << 32)
        raw_rows.append(m | (1 << (64 + k)))
    raw_rows.append((1 << 72) - 1)
    raw_cols = [sum(((raw_rows[r] >> c) & 1) << r for r in range(8)) for c in range(72)]

    row7_sys = raw_rows[7]
    for r in range(7):
        row7_sys ^= raw_rows[r]
    sys_rows = raw_rows[:7] + [row7_sys]
    sys_cols = [sum(((sys_rows[r] >> c) & 1) << r for r in range(8)) for c in range(72)]
    return raw_cols, raw_rows, sys_cols, sys_rows


def _gf2_rank_8x72(rows: list[int]) -> int:
    work = list(rows)
    rank = 0
    for col in range(72):
        piv = None
        for r in range(rank, len(work)):
            if (work[r] >> col) & 1:
                piv = r
                break
        if piv is None:
            continue
        work[rank], work[piv] = work[piv], work[rank]
        for r in range(len(work)):
            if r != rank and ((work[r] >> col) & 1):
                work[r] ^= work[rank]
        rank += 1
    return rank


def _dual_weight_enum(rows: list[int]) -> list[list[int]]:
    cnt: Counter[int] = Counter()
    for mask in range(256):
        vec = 0
        for r in range(8):
            if (mask >> r) & 1:
                vec ^= rows[r]
        cnt[vec.bit_count()] += 1
    return [[k, v] for k, v in sorted(cnt.items())]


def _build_shared_xor_lut6_dag(row_masks: list[int], n_inputs: int) -> tuple[list[tuple[str, tuple[int, ...], int]], list[int]]:
    row_terms = [set(i for i in range(n_inputs) if (m >> i) & 1) for m in row_masks]
    gates: list[tuple[str, tuple[int, ...], int]] = []
    next_id = n_inputs

    while True:
        best: tuple[int, tuple[int, ...]] | None = None
        for i in range(len(row_terms)):
            for j in range(i + 1, len(row_terms)):
                inter = row_terms[i] & row_terms[j]
                if len(inter) >= 2:
                    sub = tuple(sorted(inter)[:6])
                    cnt = sum(1 for rt in row_terms if set(sub).issubset(rt))
                    score = cnt * (len(sub) - 1)
                    if best is None or score > best[0]:
                        best = (score, sub)
        if best is None or best[0] <= 2:
            break
        sub = best[1]
        nid = next_id
        next_id += 1
        gates.append(("XOR", sub, 0))
        sset = set(sub)
        for rt in row_terms:
            if sset.issubset(rt):
                rt -= sset
                rt.add(nid)

    output_ids: list[int] = []
    for rt in row_terms:
        cur = sorted(rt)
        if not cur:
            raise VerificationError("[LUT6_EMPTY] empty XOR row encountered")
        while len(cur) > 1:
            grp = tuple(cur[:6])
            cur = cur[6:]
            nid = next_id
            next_id += 1
            gates.append(("XOR", grp, 0))
            cur.append(nid)
        output_ids.append(cur[0])

    for _, inp, _ in gates:
        _require(1 <= len(inp) <= 6, "LUT6_FANIN", f"gate fan-in {len(inp)} exceeds 6")
    return gates, output_ids


def _eval_lut6_xor_dag(gates: list[tuple[str, tuple[int, ...], int]], out_ids: list[int], inputs: list[int]) -> list[int]:
    vals = list(inputs)
    for op, inp, _ in gates:
        _require(op == "XOR", "LUT6_OP", f"unexpected op {op}")
        acc = 0
        for nid in inp:
            acc ^= vals[nid]
        vals.append(acc & 1)
    return [vals[nid] for nid in out_ids]


def _build_hsiao_cor_lut6_dag(cols: list[int]) -> tuple[list[tuple[str, tuple[int, ...], int]], list[int]]:
    unique_lo = sorted({cols[j] & 0xF for j in range(64)})
    gates: list[tuple[str, tuple[int, ...], int]] = []
    lo_node_map: dict[int, int] = {}
    next_id = 72

    for lo_val in unique_lo:
        nid = next_id
        next_id += 1
        gates.append(("EQ4", (64, 65, 66, 67), lo_val))
        lo_node_map[lo_val] = nid

    out_ids: list[int] = []
    for j in range(64):
        c_lo = cols[j] & 0xF
        c_hi = (cols[j] >> 4) & 0xF
        nid = next_id
        next_id += 1
        gates.append(("COR6", (j, lo_node_map[c_lo], 68, 69, 70, 71), c_hi))
        out_ids.append(nid)

    for _, inp, _ in gates:
        _require(1 <= len(inp) <= 6, "LUT6_COR_FANIN", f"cor gate fan-in {len(inp)} exceeds 6")
    return gates, out_ids


def _eval_hsiao_cor_lut6_dag(
    gates: list[tuple[str, tuple[int, ...], int]],
    out_ids: list[int],
    data_bits: list[int],
    syn_bits: list[int],
) -> list[int]:
    vals = list(data_bits) + list(syn_bits)
    for op, inp, param in gates:
        if op == "EQ4":
            s0, s1, s2, s3 = vals[inp[0]], vals[inp[1]], vals[inp[2]], vals[inp[3]]
            v = s0 | (s1 << 1) | (s2 << 2) | (s3 << 3)
            vals.append(1 if v == param else 0)
        elif op == "COR6":
            dj = vals[inp[0]]
            m_lo = vals[inp[1]]
            s4, s5, s6, s7 = vals[inp[2]], vals[inp[3]], vals[inp[4]], vals[inp[5]]
            v_hi = s4 | (s5 << 1) | (s6 << 2) | (s7 << 3)
            flip = 1 if (m_lo == 1 and v_hi == param) else 0
            vals.append(dj ^ flip)
        else:
            raise VerificationError(f"[LUT6_COR_OP] unknown op {op}")
    return [vals[nid] for nid in out_ids]


def prove_part_c_secded_and_lut6() -> dict[str, Any]:
    """Exhaustive GF(2) SEC/DED, d_min=4, dual enumerator, and constructive <=120 LUT6 proof."""
    hsiao_cols, hsiao_rows = _build_hsiao_matrix()
    sq_raw_cols, sq_raw_rows, sq_sys_cols, sq_sys_rows = _build_sq_matrices()

    _require(_gf2_rank_8x72(hsiao_rows) == 8, "PARTC_HSIAO_RANK", "Hsiao matrix not full rank 8")
    _require(_gf2_rank_8x72(sq_raw_rows) == 8, "PARTC_SQ_RANK", "SiliQwen matrix not full rank 8")
    _require(len(set(hsiao_cols)) == 72 and 0 not in hsiao_cols, "PARTC_HSIAO_COLS", "Hsiao cols invalid")
    _require(len(set(sq_sys_cols)) == 72 and 0 not in sq_sys_cols, "PARTC_SQ_COLS", "SiliQwen cols invalid")
    _require(all(c.bit_count() % 2 == 1 for c in hsiao_cols), "PARTC_HSIAO_ODD", "Hsiao has even-weight column")
    _require(all(c.bit_count() % 2 == 1 for c in sq_sys_cols), "PARTC_SQ_SYS_ODD", "SiliQwen sys has even-weight column")

    def _verify_dmin4(cols: list[int], label: str) -> tuple[int, int, int]:
        n1_ok = sum(1 for c in cols if c != 0)
        n2_ok = sum(1 for a, b in combinations(cols, 2) if (a ^ b) != 0)
        n3_ok = sum(1 for a, b, c in combinations(cols, 3) if (a ^ b ^ c) != 0)
        _require(n1_ok == 72, "PARTC_D1", f"{label} 1-col fail")
        _require(n2_ok == 2556, "PARTC_D2", f"{label} 2-col fail")
        _require(n3_ok == 59640, "PARTC_D3", f"{label} 3-col fail")
        col_set = set(cols)
        has_d4 = False
        for a, b, c in combinations(cols, 3):
            if (a ^ b ^ c) in col_set and (a ^ b ^ c) not in (a, b, c):
                has_d4 = True
                break
        _require(has_d4, "PARTC_D4", f"{label} unexpectedly had d_min > 4")
        return n1_ok, n2_ok, n3_ok

    h_d1, h_d2, h_d3 = _verify_dmin4(hsiao_cols, "Hsiao")
    s_d1, s_d2, s_d3 = _verify_dmin4(sq_raw_cols, "SiliQwen")

    hsiao_sec_syn = list(hsiao_cols)
    _require(len(set(hsiao_sec_syn)) == 72, "PARTC_H_SEC_UNIQ", "Hsiao SEC syndromes not unique")
    _require(all(s != 0 and s.bit_count() % 2 == 1 for s in hsiao_sec_syn), "PARTC_H_SEC_ODD", "Hsiao SEC not odd")

    hsiao_ded_syn = [a ^ b for a, b in combinations(hsiao_cols, 2)]
    _require(len(hsiao_ded_syn) == 2556, "PARTC_H_DED_CNT", "Hsiao DED count != 2556")
    _require(all(s != 0 and s.bit_count() % 2 == 0 for s in hsiao_ded_syn), "PARTC_H_DED_EVEN", "Hsiao DED not nonzero even")

    sq_sys_sec_ok = all(s != 0 and s.bit_count() % 2 == 1 for s in sq_sys_cols) and len(set(sq_sys_cols)) == 72
    sq_sys_ded_ok = all((a ^ b) != 0 and (a ^ b).bit_count() % 2 == 0 for a, b in combinations(sq_sys_cols, 2))
    _require(sq_sys_sec_ok and sq_sys_ded_ok, "PARTC_SQ_SYNDROME", "SiliQwen sys SEC/DED failed")

    hsiao_dual = _dual_weight_enum(hsiao_rows)
    sq_dual = _dual_weight_enum(sq_raw_rows)
    _require(hsiao_dual != sq_dual, "PARTC_DUAL_EQ", "expected distinct dual weight enumerators")

    hsiao_data_masks = [m & ((1 << 64) - 1) for m in hsiao_rows]
    enc_gates, enc_outs = _build_shared_xor_lut6_dag(hsiao_data_masks, 64)
    syn_gates, syn_outs = _build_shared_xor_lut6_dag(hsiao_rows, 72)
    cor_gates, cor_outs = _build_hsiao_cor_lut6_dag(hsiao_cols)

    unshared_enc = sum(1 + max(0, (m.bit_count() - 6 + 4) // 5) for m in hsiao_data_masks)
    unshared_syn = sum(1 + max(0, (m.bit_count() - 6 + 4) // 5) for m in hsiao_rows)

    sq_sys_data_masks = [m & ((1 << 64) - 1) for m in sq_sys_rows]
    sq_enc_gates, _ = _build_shared_xor_lut6_dag(sq_sys_data_masks, 64)
    sq_syn_gates, _ = _build_shared_xor_lut6_dag(sq_raw_rows, 72)

    enc_cnt = len(enc_gates)
    syn_cnt = len(syn_gates)
    cor_cnt = len(cor_gates)
    enc_plus_syn = enc_cnt + syn_cnt
    syn_plus_cor = syn_cnt + cor_cnt
    _require(enc_plus_syn <= 120, "PARTC_LUT6_ENC_SYN", f"enc+syn={enc_plus_syn} > 120")
    _require(syn_plus_cor <= 120, "PARTC_LUT6_SYN_COR", f"syn+cor={syn_plus_cor} > 120")

    col_to_idx = {c: idx for idx, c in enumerate(hsiao_cols)}
    test_words = [0, (1 << 64) - 1, 0x0123456789ABCDEF, 0xFEDCBA9876543210, 0xA5A55A5A3C3CC3C3]
    lut6_clean_ok = 0
    lut6_sec_ok = 0
    lut6_ded_ok = 0
    lut6_cor_ded_untouched_ok = 0

    for w64 in test_words:
        d_bits = [(w64 >> i) & 1 for i in range(64)]
        ecc_bits = _eval_lut6_xor_dag(enc_gates, enc_outs, d_bits)
        ecc_ref = [((w64 & hsiao_data_masks[r]).bit_count() & 1) for r in range(8)]
        _require(ecc_bits == ecc_ref, "PARTC_LUT6_ENC_MISMATCH", "LUT6 encoder != algebraic oracle")

        cw_bits = d_bits + ecc_bits
        syn_bits = _eval_lut6_xor_dag(syn_gates, syn_outs, cw_bits)
        _require(all(b == 0 for b in syn_bits), "PARTC_LUT6_CLEAN_SYN", "clean codeword non-zero syndrome")
        healed_bits = _eval_hsiao_cor_lut6_dag(cor_gates, cor_outs, d_bits, syn_bits)
        _require(healed_bits == d_bits, "PARTC_LUT6_CLEAN_COR", "clean codeword altered")
        lut6_clean_ok += 1

        sec_cnt = 0
        for b in range(72):
            f_cw = list(cw_bits)
            f_cw[b] ^= 1
            f_syn = _eval_lut6_xor_dag(syn_gates, syn_outs, f_cw)
            syn_val = sum(bit << idx for idx, bit in enumerate(f_syn))
            _require(syn_val != 0 and (syn_val.bit_count() & 1) == 1 and col_to_idx.get(syn_val) == b,
                     "PARTC_LUT6_SEC_SYN", f"SEC syndrome mismatch at bit {b}")
            f_heal = _eval_hsiao_cor_lut6_dag(cor_gates, cor_outs, f_cw[:64], f_syn)
            _require(f_heal == d_bits, "PARTC_LUT6_SEC_HEAL", f"SEC heal failed at bit {b}")
            sec_cnt += 1
        if sec_cnt == 72:
            lut6_sec_ok += 1

        ded_cnt = 0
        cor_untouched_cnt = 0
        for b1, b2 in combinations(range(72), 2):
            f_cw = list(cw_bits)
            f_cw[b1] ^= 1
            f_cw[b2] ^= 1
            f_syn = _eval_lut6_xor_dag(syn_gates, syn_outs, f_cw)
            syn_val = sum(bit << idx for idx, bit in enumerate(f_syn))
            _require(syn_val != 0 and (syn_val.bit_count() & 1) == 0,
                     "PARTC_LUT6_DED_SYN", f"DED syndrome invalid at ({b1},{b2})")
            cor_out = _eval_hsiao_cor_lut6_dag(cor_gates, cor_outs, f_cw[:64], f_syn)
            _require(cor_out == f_cw[:64], "PARTC_LUT6_DED_COR", f"COR6 miscorrected DED pair ({b1},{b2})")
            cor_untouched_cnt += 1
            ded_cnt += 1
        if ded_cnt == 2556:
            lut6_ded_ok += 1
        if cor_untouched_cnt == 2556:
            lut6_cor_ded_untouched_ok += 1

        sq_ecc = _sq_encode(w64)
        dw0, st0 = _sq_decode(w64, sq_ecc)
        _require(st0 == 0 and dw0 == w64, "PARTC_SQ_CLEAN", "SiliQwen clean fail")
        for b in range(72):
            dw = w64 ^ (1 << b) if b < 64 else w64
            de = sq_ecc if b < 64 else (sq_ecc ^ (1 << (b - 64)))
            h_w, st = _sq_decode(dw, de)
            _require(st == 1 and h_w == w64, "PARTC_SQ_SEC", f"SiliQwen SEC fail at {b}")
        for b1, b2 in combinations(range(72), 2):
            dw = w64
            de = sq_ecc
            if b1 < 64:
                dw ^= 1 << b1
            else:
                de ^= 1 << (b1 - 64)
            if b2 < 64:
                dw ^= 1 << b2
            else:
                de ^= 1 << (b2 - 64)
            _, st = _sq_decode(dw, de)
            _require(st == 2, "PARTC_SQ_DED", f"SiliQwen DED fail at ({b1},{b2})")

    return {
        "oracle_class": "exact",
        "hsiao_72_64": {
            "rank": 8,
            "row_weights": [m.bit_count() for m in hsiao_rows],
            "total_ones": sum(m.bit_count() for m in hsiao_rows),
            "col_weight_dist": [[k, v] for k, v in sorted(Counter(c.bit_count() for c in hsiao_cols).items())],
            "d_min": 4,
            "nonzero_1col": h_d1,
            "nonzero_2col": h_d2,
            "nonzero_3col": h_d3,
            "sec_count_verified": 72,
            "ded_count_verified": 2556,
            "ded_miscorrections": 0,
            "dual_weight_enum": hsiao_dual,
            "lut6_netlist": {
                "unshared_enc_lut6": unshared_enc,
                "unshared_syn_lut6": unshared_syn,
                "shared_enc_lut6": enc_cnt,
                "shared_syn_lut6": syn_cnt,
                "cor_4pre_64lut6": cor_cnt,
                "enc_plus_syn_lut6": enc_plus_syn,
                "syn_plus_cor_lut6": syn_plus_cor,
                "bound_120_pass": True,
                "dag_sim_words": len(test_words),
                "dag_clean_ok": lut6_clean_ok,
                "dag_sec_72_ok": lut6_sec_ok,
                "dag_ded_2556_ok": lut6_ded_ok,
                "dag_cor_ded_untouched_ok": lut6_cor_ded_untouched_ok,
            },
        },
        "siliqwen_extended_hamming_72_64": {
            "rank": 8,
            "raw_row_weights": [m.bit_count() for m in sq_raw_rows],
            "raw_total_ones": sum(m.bit_count() for m in sq_raw_rows),
            "sys_row_weights": [m.bit_count() for m in sq_sys_rows],
            "sys_total_ones": sum(m.bit_count() for m in sq_sys_rows),
            "sys_col_weight_dist": [[k, v] for k, v in sorted(Counter(c.bit_count() for c in sq_sys_cols).items())],
            "d_min": 4,
            "nonzero_1col": s_d1,
            "nonzero_2col": s_d2,
            "nonzero_3col": s_d3,
            "sec_count_verified": 72,
            "ded_count_verified": 2556,
            "ded_miscorrections": 0,
            "dual_weight_enum": sq_dual,
            "shared_enc_lut6": len(sq_enc_gates),
            "shared_syn_lut6": len(sq_syn_gates),
            "code_isomorphic_to_hsiao": False,
        },
        "siliquant_16_11_4_comparison": {
            "code": "[16, 11, 4] nibble-LSB Extended Hamming",
            "protected_bits_per_u64": 16,
            "unprotected_upper_nibble_bits_per_u64": 48,
            "sec_positions": 16,
            "ded_pairs": 120,
            "vs_secded72_coverage": "SECDED(72,64) protects all 64 bits (4.0x bit coverage, 21.3x DED pairs) at +12.5% ECC storage.",
        },
    }


# ---------------------------------------------------------------------------
# C11 Live Probe + Guarded a16_v2_avx512_swar Verification (Temp Dir Only)
# ---------------------------------------------------------------------------

def _verify_v2_so_guard(so_path: Path, label: str) -> None:
    lib = ctypes.CDLL(str(so_path))
    lib.silikernels_v2_run_selftest.argtypes = [ctypes.c_int]
    lib.silikernels_v2_run_selftest.restype = ctypes.c_int
    lib.silikernels_v2_u8s8_maddubs_in_domain.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    lib.silikernels_v2_u8s8_maddubs_in_domain.restype = ctypes.c_int
    lib.silikernels_v2_dot_u8s8_64_checked.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.silikernels_v2_dot_u8s8_64_checked.restype = ctypes.c_int

    _require(lib.silikernels_v2_run_selftest(0) == 0, "V2_SELFTEST", f"{label} selftest failed")

    u64_t = ctypes.c_uint8 * 64
    s64_t = ctypes.c_int8 * 64
    rng = random.Random(20261128)
    dot_out = ctypes.c_int32(0)

    for b in (0, 15, 128):
        _require(lib.silikernels_v2_u8s8_maddubs_in_domain(u64_t(*([b] * 64)), 64) == 1, "V2_DOM_IN", f"{label} rejected u={b}")
    for b in (129, 156, 255):
        _require(lib.silikernels_v2_u8s8_maddubs_in_domain(u64_t(*([b] * 64)), 64) == 0, "V2_DOM_OUT", f"{label} accepted u={b}")

    for _ in range(256):
        u_vals = [rng.randint(100, 156) for _ in range(64)]
        s_vals = [rng.randint(-128, 127) for _ in range(64)]
        exp = sum(u * s for u, s in zip(u_vals, s_vals))
        rc = lib.silikernels_v2_dot_u8s8_64_checked(u64_t(*u_vals), s64_t(*s_vals), ctypes.byref(dot_out))
        _require(rc == 0 and dot_out.value == exp, "V2_GUARD_100_156", f"{label} drifted on [100..156]")


def run_c11_probes(require_avx512: bool = False) -> tuple[dict[str, Any], dict[str, int]]:
    """Compile & run exact16_probe.c + verify a16_v2_avx512_swar.c non-VNNI u<=128 guard."""
    c_src = STUDY_DIR / "exact16_probe.c"
    v2_src = REPO_ROOT / "cpu" / "avx512" / "a16_v2_avx512_swar.c"
    inc_dir = REPO_ROOT / "include"
    _require(c_src.is_file(), "C11_SRC_MISSING", "exact16_probe.c missing")
    _require(v2_src.is_file(), "V2_SRC_MISSING", "cpu/avx512/a16_v2_avx512_swar.c missing")

    cpuinfo_isa = _host_cpuinfo_isa()
    if require_avx512:
        _require(
            cpuinfo_isa["avx2"] == 1 and cpuinfo_isa["avx512bw"] == 1 and cpuinfo_isa["avx512vnni"] == 1,
            "C11_AVX512_REQUIRED",
            f"host CPU lacks required AVX-512VNNI features: {cpuinfo_isa}",
        )

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""

    with tempfile.TemporaryDirectory(prefix="silik_exact16_") as tmpdir:
        tmp = Path(tmpdir)
        bin_path = tmp / "exact16_probe"
        comp = subprocess.run(
            ["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-march=native", str(c_src), "-o", str(bin_path)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        _require(comp.returncode == 0, "C11_COMPILE", f"gcc failed: {comp.stderr.strip()}")

        res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, check=False)
        _require(res.returncode == 0, "C11_RUN", f"probe failed rc={res.returncode}: {res.stderr.strip()}")
        parsed: dict[str, Any] = json.loads(res.stdout)

        # Compile & test portable and non-VNNI AVX-512BW builds of a16_v2_avx512_swar.c
        port_so = tmp / "liba16_v2_port.so"
        comp_port = subprocess.run(
            [
                "gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-DSILIKERNELS_V2_LIB", "-pthread", "-shared", "-fPIC",
                f"-I{inc_dir}", str(v2_src), "-lm", "-o", str(port_so),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        _require(comp_port.returncode == 0, "V2_PORT_COMPILE", comp_port.stderr.strip())
        _verify_v2_so_guard(port_so, "portable_c11")

        nonvnni_so = tmp / "liba16_v2_nonvnni.so"
        comp_nonvnni = subprocess.run(
            [
                "gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl", "-mno-avx512vnni",
                "-DSILIKERNELS_V2_LIB", "-pthread", "-shared", "-fPIC",
                f"-I{inc_dir}", str(v2_src), "-lm", "-o", str(nonvnni_so),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        _require(comp_nonvnni.returncode == 0, "V2_NONVNNI_COMPILE", comp_nonvnni.stderr.strip())
        if cpuinfo_isa["avx512bw"] == 1:
            _verify_v2_so_guard(nonvnni_so, "avx512bw_nonvnni_guarded")

    host_isa = parsed.pop("isa")
    _require(host_isa == cpuinfo_isa, "C11_ISA_MISMATCH", f"compiled ISA {host_isa} != /proc/cpuinfo {cpuinfo_isa}")
    if cpuinfo_isa["avx512vnni"] == 1:
        _require(host_isa == {"avx2": 1, "avx512bw": 1, "avx512vnni": 1}, "C11_ISA_111", "expected isa={1,1,1} on VNNI host")

    pa = parsed["part_a"]
    _require(pa["u8u8_33025_i32"] == 2147450625 and pa["u8u8_33025_i32"] == pa["u8u8_33025_i64"],
             "C11_U8U8_33025", "C11 U8U8 n=33025 mismatch")
    _require(pa["u8u8_33026_i32_wrapped"] < 0 and pa["u8u8_33026_u32"] == 2147515650,
             "C11_U8U8_33026", "C11 U8U8 n=33026 wrap mismatch")
    _require(pa["worst_neg_exact"] == -65280 and pa["worst_neg_maddubs"] == -32768 and pa["worst_neg_vnni"] == -65280,
             "C11_WORST_NEG", "C11 worst negative saturation mismatch")
    _require(pa["worst_pos_exact"] == 64770 and pa["worst_pos_maddubs"] == 32767 and pa["worst_pos_vnni"] == 64770,
             "C11_WORST_POS", "C11 worst positive saturation mismatch")
    _require(pa["full_u8s8_u8u8_offset_match_vecs"] == pa["full_u8s8_vecs"],
             "C11_U8U8_MATCH", "C11 offset U8U8 failed to match exact scalar")
    _require(pa["full_u8s8_avx512vnni_drift_vecs"] == 0, "C11_VNNI_DRIFT", "VPDPBUSD drifted unexpectedly")
    _require(pa["sk_4bit_drift_vecs"] == 0 and pa["sk_3bit_drift_vecs"] == 0, "C11_SK_SAFE", "4b/3b drifted")

    for key in ("siliqwen_1536x8960_b64", "silqing_2048x6144_b64"):
        pb = parsed["part_b"][key]
        _require(pb["detected_2r"] == pb["n_injections"] and pb["spare_row_healed"] == pb["n_injections"],
                 "C11_PARTB", f"C11 Part B failed for {key}")

    pc = parsed["part_c"]
    _require(pc["sq_sec_ok"] == pc["n_words"] and pc["sq_ded_ok"] == pc["n_words"], "C11_PARTC_SQ", "C11 SiliQwen SECDED failed")
    _require(pc["hsiao_sec_ok"] == pc["n_words"] and pc["hsiao_ded_ok"] == pc["n_words"], "C11_PARTC_HSIAO", "C11 Hsiao SECDED failed")

    parsed["isa_verified_against_cpuinfo"] = True
    parsed["a16_v2_nonvnni_guard_compiled"] = True
    return parsed, host_isa


# ---------------------------------------------------------------------------
# Build Deterministic Verdict & Markdown Report
# ---------------------------------------------------------------------------

def build_deterministic_verdict(require_avx512: bool = False) -> tuple[dict[str, Any], dict[str, int]]:
    part_a_exact = prove_part_a_exact()
    part_a_llm = simulate_part_a_llm_drift()
    part_a_audit = audit_repo_avx512_maddubs_guard()
    part_b = prove_part_b_exact_shapes_and_faults()
    part_c = prove_part_c_secded_and_lut6()
    c11_det, host_isa = run_c11_probes(require_avx512=require_avx512)

    kill_gates = {
        "freivalds_catches_all_faults_100pct": (
            part_b["dense_py_check"]["detected_2r"] == part_b["dense_py_check"]["n_injections"]
            and c11_det["part_b"]["siliqwen_1536x8960_b64"]["detected_2r"] == 1200
            and c11_det["part_b"]["silqing_2048x6144_b64"]["detected_2r"] == 1200
        ),
        "freivalds_2r_b64_le_5pct_prover_ops": all(
            row["freivalds_2r_pct_b64"] <= 5.0 for row in part_b["shapes"]
        ),
        "exact16_u8u8_n33025_zero_ulp_mismatch": (
            part_a_exact["u8u8_sum_at_33025"] == c11_det["part_a"]["u8u8_33025_i32"]
            and part_a_llm["autoregressive_u8u8_vs_vpdpbusd_match"] == 52
            and c11_det["part_a"]["full_u8s8_u8u8_offset_match_vecs"] == 256
        ),
        "secded_72_64_72sec_2556ded_zero_misc": (
            part_c["hsiao_72_64"]["sec_count_verified"] == 72
            and part_c["hsiao_72_64"]["ded_count_verified"] == 2556
            and part_c["hsiao_72_64"]["ded_miscorrections"] == 0
            and part_c["hsiao_72_64"]["lut6_netlist"]["dag_cor_ded_untouched_ok"] == 5
            and part_c["siliqwen_extended_hamming_72_64"]["sec_count_verified"] == 72
            and part_c["siliqwen_extended_hamming_72_64"]["ded_count_verified"] == 2556
        ),
        "secded_72_64_hsiao_lut6_le_120": (
            part_c["hsiao_72_64"]["lut6_netlist"]["enc_plus_syn_lut6"] <= 120
            and part_c["hsiao_72_64"]["lut6_netlist"]["syn_plus_cor_lut6"] <= 120
        ),
        "a16_v2_nonvnni_u128_guard_verified": (
            part_a_audit["unguarded_full_u8_sites"] == 0
            and part_a_audit["a16_v2_u128_guard_verified"] is True
            and c11_det["a16_v2_nonvnni_guard_compiled"] is True
        ),
    }
    overall_pass = all(kill_gates.values())
    _require(overall_pass, "VERDICT_GATE", "one or more verification gates failed")

    verdict = {
        "schema": "silikernels.exact16_freivalds_secded.verdict.v1",
        "execution_mode": "CPU_ONLY_EXACT_INT_FRACTION_PLUS_C11_PROBE",
        "decision": "PASS_EXACT16_FREIVALDS_SECDED72_VERIFIED",
        "overall_pass": overall_pass,
        "kill_gates": kill_gates,
        "part_a": {
            "exact_boundary": part_a_exact,
            "llm_drift_simulation": part_a_llm,
            "repo_avx512_guard_audit": part_a_audit,
        },
        "part_b": part_b,
        "part_c": part_c,
        "live_c11_probe_deterministic": c11_det,
    }
    return verdict, host_isa


def render_report(verdict: dict[str, Any]) -> str:
    pa_ex = verdict["part_a"]["exact_boundary"]
    pa_sim = verdict["part_a"]["llm_drift_simulation"]
    pa_aud = verdict["part_a"]["repo_avx512_guard_audit"]
    pb = verdict["part_b"]
    pc = verdict["part_c"]
    c11 = verdict["live_c11_probe_deterministic"]

    hs = pc["hsiao_72_64"]
    sq = pc["siliqwen_extended_hamming_72_64"]
    lut = hs["lut6_netlist"]

    lines = [
        "# Exact16 `U8U8` vs `VPMADDUBSW` Guard, `GF(2^61-1)` Freivalds/Spare-Row, & Hsiao `SECDED(72,64)` Report",
        "",
        "- **Mode:** CPU-only (`CUDA_VISIBLE_DEVICES=\"\"`, zero GPU, zero PyTorch, pure stdlib + C11)",
        f"- **Decision:** `{verdict['decision']}` (`overall_pass={verdict['overall_pass']}`)",
        "- **Verified Gates:** " + ", ".join(f"`{k}={verdict['kill_gates'][k]}`" for k in sorted(verdict["kill_gates"])),
        "",
        "## Verified Mathematical Bounds, Guard Audit, & Hardware Probes",
        f"- **Part A Exhaustive `2^32` `VPMADDUBSW` Saturation & `U8U8` Limit:** Exact `U8U8` (`255^2 = 65,025`) holds without signed `int32` overflow up to **`n <= {pa_ex['u8u8_n_max_i32']:,}`** (`sum = {pa_ex['u8u8_sum_at_33025']:,} <= 2^31 - 1`; wraps at `n = 33,026 -> {pa_ex['u8u8_sum_at_33026']:,}`; `uint32` exact up to `n = {pa_ex['u8u8_n_max_u32']:,}`). Across all `2^32 = {pa_ex['vpmaddubsw_domain_pairs']:,}` byte-pair tuples `(u0,u1,s0,s1) in [0..255]^2 x [-128..127]^2`, `VPMADDUBSW` saturates on **`{pa_ex['vpmaddubsw_sat_pairs']:,}` pairs** (`{pa_ex['vpmaddubsw_sat_pct']}%` = `{pa_ex['vpmaddubsw_sat_fraction']}`; `{pa_ex['vpmaddubsw_neg_sat_pairs']:,}` negative `< -32,768`, `{pa_ex['vpmaddubsw_pos_sat_pairs']:,}` positive `> +32,767`), with worst-case `n=2` drift `(-128)*255*2 = {pa_ex['worst_neg_exact']:,}` clamped to `{pa_ex['worst_neg_sat']:,}` (`drift={pa_ex['worst_neg_drift']:+,}`) and `127*255*2 = {pa_ex['worst_pos_exact']:,}` clamped to `{pa_ex['worst_pos_sat']:,}` (`drift={pa_ex['worst_pos_drift']:,}`). Saturation-free ceiling is **`U_max = {pa_ex['vpmaddubsw_safe_u_max_s128']}`** for `s in [-128,127]` (`{pa_ex['vpmaddubsw_safe_u_max_s127']}` for `[-127,127]`).",
        f"- **Part A C11 `exact16_probe` & Guarded `cpu/avx512/a16_v2_avx512_swar.c`:** Full `U8S8` (`256` vectors, `K=1536`) drifts on **`{c11['part_a']['full_u8s8_avx2_drift_vecs']}/256`** unguarded AVX2/`VPMADDUBSW` (`max_abs_drift={c11['part_a']['full_u8s8_max_abs_drift']:,}`) vs **`{c11['part_a']['full_u8s8_avx512vnni_drift_vecs']}/256`** AVX-512VNNI and **`{c11['part_a']['full_u8s8_u8u8_offset_match_vecs']}/256`** offset-coded `U8U8`. Current `4.5 bpw` (`u in [0..15]`) and `3.125 bpw` (`u in [0..7]`) fast paths stay **`0/256`** drift (`silik_v2_dpbusd_u4_s8_safe`), while unguarded `[100..156]` vectors drift on **`{c11['part_a']['sk_hf_100_156_maddubs_drift_vecs']}/256`** (`VPMADDUBSW`) vs **`0/256`** under the non-VNNI `u <= 128` (`_mm512_cmpgt_epu8_mask` + `VPMADDWD` widening) guard across `{pa_aud['files_audited']}` audited files (`unguarded_full_u8_sites={pa_aud['unguarded_full_u8_sites']}`).",
        f"- **Part A Sampled Quantized Rollout:** Quantized LLM distribution (`K=1536`) exhibits `{pa_sim['llm_dist_drift_vecs']}/{pa_sim['n_trials']}` drifting vectors (`sat_pair_frac={pa_sim['llm_dist_sat_pair_frac']}`); 52-step greedy autoregressive rollout empirically matches **`{pa_sim['autoregressive_u8u8_vs_vpdpbusd_match']}/52`** between explicit offset-coded `U8U8` and `VPDPBUSD`, vs **`{pa_sim['autoregressive_vpmaddubsw_greedy_match']}/52`** for `VPMADDUBSW` (`first_div_step={pa_sim['autoregressive_first_divergence_step']}`).",
        "- **Part B `GF(2^61 - 1)` Freivalds + 2-Spare-Row (`w_sum, w_lin`) Recovery:**",
        f"  - `SiliQwen (1536 x 8960)`: `B=64` 2-round Freivalds = `{pb['shapes'][0]['freivalds_2r_macs_b64']:,}` vs `{pb['shapes'][0]['prover_macs_b64']:,}` MACs (**`{pb['shapes'][0]['freivalds_2r_pct_b64']}%`** <= `5%`), `B=128` = **`{pb['shapes'][0]['freivalds_2r_pct_b128']}%`**, `B=1` static 2-spare-row = **`{pb['shapes'][0]['b1_static_precomp_pct']}%`** (`2/M = {pb['shapes'][0]['spare_2row_element_pct']}%` element ratio; `{pb['shapes'][0]['spare_2row_int32_bytes_pct']}%` `int32` / `{pb['shapes'][0]['spare_2row_int64_bytes_pct']}%` `int64` bytes vs `int8` weights). C11 live full-scan fault injection: **`1,200/1,200`** (`600` 1-bit + `600` burst) detected (1R/2R), **`1,200/1,200`** localized & exact-healed.",
        f"  - `Silqing (2048 x 6144)`: `B=64` 2-round Freivalds = `{pb['shapes'][1]['freivalds_2r_macs_b64']:,}` vs `{pb['shapes'][1]['prover_macs_b64']:,}` MACs (**`{pb['shapes'][1]['freivalds_2r_pct_b64']}%`** <= `5%`), `B=128` = **`{pb['shapes'][1]['freivalds_2r_pct_b128']}%`**, `B=1` static 2-spare-row = **`{pb['shapes'][1]['b1_static_precomp_pct']}%`** (`2/M = {pb['shapes'][1]['spare_2row_element_pct']}%` element ratio; `{pb['shapes'][1]['spare_2row_int32_bytes_pct']}%` `int32` / `{pb['shapes'][1]['spare_2row_int64_bytes_pct']}%` `int64` bytes vs `int8` weights). C11 live full-scan fault injection: **`1,200/1,200`** detected, **`1,200/1,200`** localized & exact-healed.",
        f"  - Pure-Python dense `(64 x 128, B=16)` verification: **`{pb['dense_py_check']['detected_2r']}/{pb['dense_py_check']['n_injections']}`** detected, **`{pb['dense_py_check']['spare_row_healed']}/{pb['dense_py_check']['n_injections']}`** healed (`<= (2^61-1)^-2 ~ 1.88e-37` theoretical 2R collision).",
        "- **Part C `SECDED(72,64)` Equivalence & `<= 120` LUT6 Proof:**",
        f"  - **Balanced Minimal Odd-Weight Hsiao `SECDED(72,64)`:** rank `8`, row weights `{hs['row_weights']}` (`{hs['total_ones']}` ones total), column weights `{hs['col_weight_dist']}`, exhaustive `d_min = 4` (`{hs['nonzero_1col']}/72` 1-col, `{hs['nonzero_2col']}/2,556` 2-col, `{hs['nonzero_3col']:,}/59,640` 3-col nonzero), **`72/72` SEC**, **`2,556/2,556` DED** (`0` miscorrections), dual `d^perp = 27`.",
        f"  - **Constructive LUT6 Netlist (`<= 120` bound PASS):** shared XOR encoder **`{lut['shared_enc_lut6']}` LUT6** (`{lut['unshared_enc_lut6']}` unshared), shared XOR syndrome **`{lut['shared_syn_lut6']}` LUT6** (`{lut['unshared_syn_lut6']}` unshared), 4-bit predecode + 6-input corrector **`{lut['cor_4pre_64lut6']}` LUT6** -> **`enc + syn = {lut['enc_plus_syn_lut6']} <= 120`** AND **`syn + cor = {lut['syn_plus_cor_lut6']} <= 120`**. Simulated literal LUT6 DAG matches algebraic oracle across `{lut['dag_clean_ok']}/{lut['dag_sim_words']}` clean + `72/72` SEC + `2,556/2,556` DED (including `cor_gates` `2,556/2,556` untouched across `{lut['dag_cor_ded_untouched_ok']}/{lut['dag_sim_words']}` words; C11 `64/64` words = `168,256/168,256` cases).",
        f"  - **Extended Hamming `(72,64)` vs Hsiao:** Extended Hamming `(72,64)` has raw row weights `{sq['raw_row_weights']}` (`{sq['raw_total_ones']}` ones) / systematic `{sq['sys_row_weights']}` (`{sq['sys_total_ones']}` ones, col weights `{sq['sys_col_weight_dist']}`), `d_min = 4`, `72/72` SEC, `2,556/2,556` DED, but dual `d^perp = 8` (`code_isomorphic_to_hsiao = False`).",
        "",
        "## Honest Scope & Limitations (Aletheia Law 4)",
        "- `B = 1` online fresh-random Freivalds `r^T W` costs `O(MK)` (`100%` prover ops) unless `r^T W` / `(w_sum, w_lin)` is precomputed on static weights (`0.13%–0.15%` runtime cost, trading fresh adversarial challenges for transient hardware fault coverage).",
        "- Balanced Hsiao `(72,64)` and Extended Hamming `(72,64)` are non-isomorphic `[72, 64, 4]` codes (`d^perp = 27` vs `d^perp = 8`); headers packed under one matrix require re-encoding before decoding with the other.",
        "- On hosts without AVX-512 (such as standard CI runners), `exact16_probe.c` executes its exact portable/AVX2 emulation path and records actual `/proc/cpuinfo` ISA flags rather than claiming AVX-512 hardware execution.",
        "",
    ]
    return "\n".join(lines)


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Exact16 U8U8/VPMADDUBSW Guard, Freivalds/Spare-Row, and Hsiao SECDED(72,64)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Compute, verify, and write deterministic verdict.json + REPORT.md")
    mode.add_argument("--check", action="store_true", help="Rederive and verify == verdict.json AND == REPORT.md")
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON summary")
    parser.add_argument("--require-avx512", action="store_true", help="Fail closed if host CPU lacks AVX-512BW + AVX-512VNNI")
    args = parser.parse_args(argv)

    verdict_path = STUDY_DIR / "verdict.json"
    report_path = STUDY_DIR / "REPORT.md"

    if args.write:
        verdict, host_isa = build_deterministic_verdict(require_avx512=args.require_avx512)
        verdict_path.write_bytes(_canonical_json_bytes(verdict))
        report_text = render_report(verdict)
        report_path.write_text(report_text, encoding="utf-8")
        out_summary = {
            "mode": "WRITE_PASS",
            "host_isa": host_isa,
            "verdict_sha256": _sha256_file(verdict_path),
            "report_sha256": _sha256_file(report_path),
            "overall_pass": verdict["overall_pass"],
        }
        sys.stdout.write(json.dumps(out_summary, sort_keys=True) + "\n")
        return 0

    _require(verdict_path.is_file(), "VERDICT_MISSING", "verdict.json missing; run with --write first")
    _require(report_path.is_file(), "REPORT_MISSING", "REPORT.md missing; run with --write first")

    loaded_verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    loaded_report = report_path.read_text(encoding="utf-8")
    rederived, host_isa = build_deterministic_verdict(require_avx512=args.require_avx512)
    rederived_report = render_report(rederived)

    _require(rederived == loaded_verdict, "CHECK_VERDICT_MISMATCH", "rederived verdict differs from verdict.json")
    _require(rederived_report == loaded_report, "CHECK_REPORT_MISMATCH", "rederived report differs from REPORT.md")

    summary = {
        "mode": "CHECK_PASS",
        "overall_pass": rederived["overall_pass"],
        "decision": rederived["decision"],
        "host_isa": host_isa,
        "verdict_sha256": _sha256_file(verdict_path),
        "report_sha256": _sha256_file(report_path),
        "u8u8_n_max_i32": rederived["part_a"]["exact_boundary"]["u8u8_n_max_i32"],
        "vpmaddubsw_sat_pairs": rederived["part_a"]["exact_boundary"]["vpmaddubsw_sat_pairs"],
        "unguarded_full_u8_sites": rederived["part_a"]["repo_avx512_guard_audit"]["unguarded_full_u8_sites"],
        "freivalds_2r_b64_pct": {
            row["name"]: row["freivalds_2r_pct_b64"] for row in rederived["part_b"]["shapes"][:2]
        },
        "hsiao_sec_ded": [
            rederived["part_c"]["hsiao_72_64"]["sec_count_verified"],
            rederived["part_c"]["hsiao_72_64"]["ded_count_verified"],
        ],
        "hsiao_lut6_enc_syn_cor": [
            rederived["part_c"]["hsiao_72_64"]["lut6_netlist"]["shared_enc_lut6"],
            rederived["part_c"]["hsiao_72_64"]["lut6_netlist"]["shared_syn_lut6"],
            rederived["part_c"]["hsiao_72_64"]["lut6_netlist"]["cor_4pre_64lut6"],
            rederived["part_c"]["hsiao_72_64"]["lut6_netlist"]["enc_plus_syn_lut6"],
            rederived["part_c"]["hsiao_72_64"]["lut6_netlist"]["syn_plus_cor_lut6"],
        ],
    }
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

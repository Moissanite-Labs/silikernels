# Exact16 `U8U8` vs `VPMADDUBSW` Guard, `GF(2^61-1)` Freivalds/Spare-Row, & Hsiao `SECDED(72,64)` Study

Pure CPU-only (`CUDA_VISIBLE_DEVICES=""`, zero GPU, zero PyTorch, pure Python stdlib + C11) verification study and kernel hardening module for [`cpu/avx512/a16_v2_avx512_swar.c`](../cpu/avx512/a16_v2_avx512_swar.c) and [`include/silikernels_v2_contracts.h`](../include/silikernels_v2_contracts.h).

---

## Summary of Verified Results

1. **Exact `U8U8` Accumulation & `VPMADDUBSW` (`U8S8`) `u <= 128` Guard:**
   - **Exact `U8U8` (`[0..255] x [0..255]`):** Maximum pairwise product is `255 * 255 = 65,025`. Signed `int32_t` accumulation stays exact up to **`n <= 33,025`** (`sum = 2,147,450,625 <= 2^31 - 1`, wrapping at `n = 33,026 -> 2,147,515,650`), and `uint32_t` accumulation stays exact up to **`n <= 66,051`**.
   - **Exhaustive `2^32` `VPMADDUBSW` Saturation Count:** Across all `4,294,967,296` byte-pair tuples `(u0, u1, s0, s1) in [0..255]^2 x [-128..127]^2`, `VPMADDUBSW` saturates to `[-32768, 32767]` on **`153,563,371` pairs (`3.575426%`)** (`78,847,501` negative, `74,715,870` positive), with worst-case `n = 2` drift `+32,512` (`-65,280 -> -32,768`) and `-32,003` (`+64,770 -> +32,767`).
   - **Exact Safe Ceiling (`U_max = 128`):** For `s in [-128, 127]`, `VPMADDUBSW` is saturation-free iff every unsigned byte satisfies **`u <= 128`** (`129` when `s in [-127, 127]`).
   - **Kernel Hardening (`a16_v2_avx512_swar.c`):** Proven `4.5 bpw` (`u in [0..15]`) and `3.125 bpw` (`u in [0..7]`) fast paths stay untouched (`silik_v2_dpbusd_u4_s8_safe`, `0/256` drift), VNNI `_mm512_dpbusd_epi32` remains untouched (`0/256` drift), and the non-VNNI `#else` path in `silik_v2_dpbusd_u8_s8` enforces `u <= 128` via `_mm512_cmpgt_epu8_mask`, diverting `u > 128` vectors to exact `VPMADDWD` (`_mm512_madd_epi16`) widening (`0/256` drift on `[100..156]` vs `238/256` drift unguarded).
   - **52-Step Autoregressive Rollout:** Explicit offset-coded `U8U8` and `VPDPBUSD` match **`52/52`** greedy steps (`0`-step divergence), whereas unguarded `VPMADDUBSW` matches `43/52` (`first_div_step = 1`).

2. **`GF(2^61 - 1)` 2-Round Freivalds + 2-Spare-Row (`w_sum, w_lin`) Fault Recovery:**
   - **`SiliQwen` (`1536 x 8960`, `B=64`):** 2-round Freivalds uses **`3.2775%`** of prover MACs (`28,868,608` vs `880,803,840`, `<= 5%`), `1.715%` at `B=128`, and `0.1525%` with static precomputed `B=1` 2-spare-row (`2/M = 0.1302%` element ratio; `0.5208%` `int32` / `1.0417%` `int64` byte overhead vs `int8` weights).
   - **`Silqing` (`2048 x 6144`, `B=64`):** 2-round Freivalds uses **`3.2552%`** of prover MACs (`26,214,400` vs `805,306,368`, `<= 5%`), `1.6927%` at `B=128`, and `0.1302%` at `B=1` static 2-spare-row (`2/M = 0.0977%` element ratio; `0.3906%` `int32` / `0.7813%` `int64` byte overhead).
   - **Full-Scan Fault Injection:** Both C11 (`1,200/1,200` per shape) and pure Python (`1,200/1,200` on `64 x 128, B=16`) achieve **`100%`** 2-round Freivalds detection (`<= (2^61 - 1)^-2 ~ 1.88e-37` theoretical collision) and **`100%`** single-row exact algebraic healing.

3. **Balanced Minimal Odd-Weight Hsiao `SECDED(72,64)` & `<= 120` LUT6 Synthesis:**
   - **Hsiao `(72,64)`:** Rank `8`, uniform row weights `[27]*8` (`216` ones), column weights `[[1, 8], [3, 56], [5, 8]]`, exhaustive `d_min = 4`, **`72/72` SEC**, **`2,556/2,556` DED** (`0` miscorrections), dual `d^perp = 27`.
   - **Constructive LUT6 Netlist:** Shared XOR encoder **`34` LUT6** (`40` unshared), shared XOR syndrome **`36` LUT6** (`48` unshared), 4-bit predecode + 6-input corrector **`80` LUT6** -> **`enc + syn = 70 <= 120`** and **`syn + cor = 116 <= 120`**. Exhaustively verified bit-for-bit against the algebraic oracle across `5` test codewords (`72/72` SEC and `2,556/2,556` DED untouched by `cor_gates`) plus C11 verification across `64/64` words (`168,256/168,256` cases).
   - **Non-Isomorphism vs Extended Hamming `(72,64)`:** Extended Hamming `(72,64)` has `284` raw / `248` systematic ones and `d^perp = 8 != 27` (codes are non-isomorphic, so cross-matrix wire headers require re-encoding).

---

## Reproducing Locally

```bash
# 1. Verify bit-identical 3x -I deterministic check (verdict.json + REPORT.md + C11 probes):
for flags in "-I -B" "-I -O -B" "-I -B -W error"; do
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
    python3 $flags exact16_freivalds_secded/exact16_freivalds_secded_verify.py --check --json
done

# 2. Verify C11 UBSan + ASan cleanliness (delete temporary binary afterward):
gcc -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=undefined,address \
  exact16_freivalds_secded/exact16_probe.c -o /tmp/exact16_probe_san && \
  CUDA_VISIBLE_DEVICES="" /tmp/exact16_probe_san >/dev/null && \
  rm -f /tmp/exact16_probe_san

# 3. Verify V2 CPU contracts + SWAR127 + non-VNNI guard:
make test-cpu && make clean
```

## Honest Scope & Limitations (Aletheia Law 4)

- `B = 1` fresh-random Freivalds `r^T W` costs `O(MK)` (`100%` prover MACs) unless `r^T W` or `(w_sum, w_lin)` is precomputed on static weights.
- 2-spare-row localization heals single-row errors; multi-row errors are detected by Freivalds and flagged as inconsistent by spare-row parity.
- On CI hosts without AVX-512, `exact16_probe.c` executes its exact portable/AVX2 paths and validates actual `/proc/cpuinfo` ISA flags without overclaiming AVX-512 hardware execution.

# Sloane `Had.16.3` Anti-Collapse RHT & Exact-16 Split-Scale C11/AVX-512 Verification Report

- **Mode:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, zero GPU, zero PyTorch, pure stdlib `int`/`Fraction` + C11)
- **Decision:** `PASS_HAD16_AVX512_RHT_VERIFIED` (`overall_pass=True`)
- **Verification Mode:** `live_c` (`asan_ubsan_executed=True`)
- **Verified Gates:** `anticollapse_and_sqnr_clipping_gain=True`, `c11_simd_parity_u128_ubsan_zero_elf=True`, `had16_orth_and_minimax_exact_q=True`, `pure_q_ast_r5_hygiene=True`
- **Verifier Script SHA-256:** `38a570c2f5fd3a30a3f8bbb61ef36dd23d9b7b976db9784b1af004e0171360d0`
- **C11 Kernel SHA-256:** `af010a2679cb9529c000579cc332a8e92df68ad7d3c64fb5de24486e0d09e48d`

## Pillar 1: Exact Pure-Q Anti-Collapse RHT & `cal/eval` SQNR
- **Exact `16x16` Orthogonality & `S_0` Minimax:** `SLOANE_HAD_16_3` and `SYLVESTER_H16` satisfy `H^T H = H H^T = 16 I` (`0` drift); on `S_0 = [0, 1, 2, 4, 8, 15]`, exact primal/dual LP certificates prove `valD(Had.16.3) = -3/7` `<` `valD(Sylvester H_16) = -1/3` (dual L1 = `1` and `1`).
- **16-D Walsh & `e_k` Traps:** `Sylvester H_16` mean squared crest `16` (`16/16` collapse) vs `Sloane Had.16.3` `43/4` (`7/16` dispersed, rows `[9, 10, 11, 12, 13, 14, 15]`); `Had.16.3 * D * H_16` max `e_k` crest `3` (`crest^2=9 < 16`, `14/16` with `crest<=2`).
- **256-D Anti-Collapse (`768/768` Exact Vectors):** Unsigned `H_256 o (I_16 x H_16) == 16*(H_16 x I_16)` (`True`) collapses `256` strided Walsh to `1/256` (`crest^2=256`), `256` `e_k` to `16/256` (`crest^2=16`), and 1-stage `H_256` `256` global Walsh to `1/256` (`crest^2=256`); `Had.16.3_256 * D * H_16` disperses all classes (`e_k nz>=112`, `crest^2=9`; `strided nz>=220`, `crest^2=225/16`; `global nz>=112`, `crest^2=9`).
- **16-D `cal/eval` Static INT4:** `Sylv H_16` `7.50 dB` (`clip=291321157909/1683567017984`) -> `Had.16.3` `20.07 dB` (`clip=690971375/420891754496`) | `Had.16.3*D*H_16` `16.26 dB` (`clip=0`).
- **16-D `cal/eval` INT8:** `Sylv H_16` dyn `43.06 dB` / static `7.61 dB` -> `Had.16.3` dyn `46.76 dB` / static `27.77 dB` -> `Had.16.3*D*H_16` dyn `49.25 dB` / static `41.63 dB`.
- **256-D `cal/eval` INT4/INT8:** Collapsed `H_256 o H_16` static INT4 `1.73 dB` (`clip=597679525142945/893452485132288`) / dyn INT8 `37.28 dB` -> `Had.16.3_256*D*H_16` static INT4 `16.17 dB` (`clip=6036177215947/446726242566144`) / dyn INT8 `45.76 dB`.

## Pillar 2: Exact-16 Split-Scale C11 / SIMD Parity & `u <= 128` Guard
- **Python Exact Integer Oracle:** `U_max = 128` (`u=129` worst-case exact `-33024` vs VPMADDUBSW clamp `-32768`, drift `+256`); checksums `had16_3=0x2262cdaeb291b7c0`, `rht256=0xb7952eed1c9a9400` (`nz=228, max=52`), `split16=0xf9963d305b46bd26`, `swar127=0x81ffc0e0f0f8fcfe`, `GF(2^61-1)` Freivalds oracle verified.
- **Live C11 (`-O2 -Werror` + ASan/UBSan `-fno-sanitize-recover=all`, `0` stderr):** `orthogonality=(had16_3_err=0, sylvester_err=0)`, `all_supported_simd_paths_zero_err=True`, `had16_3_checksum=0x2262cdaeb291b7c0`, `split16=(k=256, n_vecs=256, checksum=0xf9963d305b46bd26)`, `u128_rc=0` (`u128_scalar=-32768`), `u129_guard_rc=-2` (`u129_scalar=-33024`), `c_arg_bounds_ok=1`, `swar_lane_sweep=1`, `freivalds_gf61=64/64`.
- **Adversarial Controls & Pure-Q AST Hygiene:** `R5 20/20` must-fail controls killed; `0` float literals, `0` `/`, `0` `**`, `0` bare `assert`, `0` ELFs, `0` `__pycache__`, `0` host leaks.

## Honest Scope & Limitations
- Synthetic heavy-tailed and Walsh-coherent `cal/eval` blocks isolate transform dispersion and clipping behavior without claiming end-to-end LLM perplexity.
- Uncontrolled wall-clock micro-benchmarks (`--bench`) are excluded from deterministic `verdict.json` and `REPORT.md` checks.
- On hosts without AVX-512 (such as AVX2-only CI runners), `had16_avx512_kernel.c` executes its portable C11 and AVX2 paths, emits `-1` sentinels for unexecuted AVX-512 paths, and validates runtime CPUID flags against `/proc/cpuinfo` without claiming AVX-512 execution.

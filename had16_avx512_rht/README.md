# Sloane `Had.16.3` 256-D Anti-Collapse RHT & Exact-16 Split-Scale `AVX-512` / C11 Kernel

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, zero GPU, zero PyTorch, pure Python stdlib `int`/`fractions.Fraction` + portable C11/SIMD) verification study and runtime-dispatched kernel for non-Sylvester `16x16` / `256x256` Randomized Hadamard Transforms and exact-16 split-scale `U8S8` dot products.

---

## Summary of Verified Results

1. **Exact `16x16` Orthogonality & `S_0` Minimax Separation (`Sloane Had.16.3` vs `Sylvester H_16`):**
   - Both `SLOANE_HAD_16_3` and `SYLVESTER_H16` satisfy exact integer orthogonality `H^T H = 16 I` and `H H^T = 16 I` (`0` drift), with row `0` all `+1` and rows `1..15` zero-sum.
   - On the `6`-column subset `S_0 = (0, 1, 2, 4, 8, 15)`, exact pure-$\mathbb{Q}$ primal and dual LP certificates prove **`valD(Had.16.3, S_0) = -3/7 < -1/3 = valD(Sylvester H_16, S_0)`** (both dual $\ell_1$ norms identically `1`).

2. **Anti-Collapse Dispersion Across `16-D` and `256-D` (`768/768` Exact Basis & Walsh Traps):**
   - **`16-D` Walsh & `e_k` Traps:** `Sylvester H_16` collapses all `16/16` Walsh rows (`crest^2 = 16`), whereas `Sloane Had.16.3` disperses `7/16` rows (`k in {9..15}`) to `crest = 2` (`crest^2 = 4`), cutting mean squared crest from `16` to **`43/4`**. Two-stage `Had.16.3 * D_16 * H_16` breaks `H_16 * H_16 = 16 I` identity collapse across all `e_k` (`max crest = 3`, `crest^2 = 9 < 16`, `14/16` with `crest <= 2`) and all `16/16` Walsh rows (`crest^2 = 1`).
   - **`256-D` Structural Collapse vs Anti-Collapse (`768/768` Exact Vectors):** Unsigned 2-stage Sylvester `H_256 o (I_16 x H_16)` identically equals `16 * (H_16 x I_16)` (`True`), collapsing all `256` strided Walsh vectors to `1/256` nonzero (`crest^2 = 256`) and all `256` coordinate spikes `e_k` to `16/256` (`crest^2 = 16`), while 1-stage `H_256` collapses all `256` global Walsh vectors to `1/256` (`crest^2 = 256`). Factorized **`Had.16.3_256 * D_256 * (I_16 x H_16)`** eliminates all collapses across all `768` vectors (`e_k`: `nz >= 112`, `crest^2 <= 9`; strided Walsh: `nz >= 220`, `crest^2 <= 225/16`; global Walsh: `nz >= 112`, `crest^2 <= 9`).
   - **Disjoint `cal`/`eval` Pure-$\mathbb{Q}$ INT4/INT8 Quantization:**
     - `16-D` static INT4: `Sylvester H_16` `7.50 dB` (`clip = 291321157909/1683567017984`) -> `Had.16.3` **`20.07 dB`** (`clip = 690971375/420891754496`), `Had.16.3 * D * H_16` **`16.26 dB`** (`clip = 0`).
     - `16-D` INT8: `Sylvester H_16` dyn `43.06 dB` / static `7.61 dB` -> `Had.16.3` dyn **`46.76 dB`** / static **`27.77 dB`** -> `Had.16.3 * D * H_16` dyn **`49.25 dB`** / static **`41.63 dB`**.
     - `256-D` INT4/INT8: collapsed `H_256 o H_16` static INT4 `1.73 dB` / dyn INT8 `37.28 dB` -> `Had.16.3_256 * D * H_16` static INT4 **`16.17 dB`** / dyn INT8 **`45.76 dB`** with strictly lower clipping fraction across both precisions.

3. **Runtime-Dispatched C11 / AVX2 / AVX-512BW / AVX-512VNNI Split-Scale Kernel (`had16_avx512_kernel.c`):**
   - Compiles cleanly with zero warnings under `gcc -O2 -std=c11 -Wall -Wextra -Werror -lm` AND `gcc -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -lm` (`0` stderr, bit-identical stdout).
   - Uses `__builtin_cpu_supports` runtime dispatch (`0` `SIGILL` on non-AVX-512 CPUs) and initializes unexecuted ISA error metrics to sentinel `-1`, verifying `max_abs_err = 0` against scalar C11 and the pure-Python integer oracle across every ISA supported on the host (`Had.16.3`, `Sylvester H_16`, `16x16` via `4x 8x8` in-register AVX2 transpose, and `256`-element exact-16 split-scale `U8S8` dot products).
   - **Fail-Closed `VPMADDUBSW` `u <= 128` Guard:** Enforces `u <= 128` (`2 * 128 * (-128) = -32,768 = INT16_MIN`, exact) on non-VNNI `VPMADDUBSW` paths and returns `HAD16_ERR_U8_SAT_OVERFLOW (-2)` on `u = 129` (where unguarded `VPMADDUBSW` clamps `-33,024` to `-32,768`, `+256` drift, and full `[0..255]` vectors drift on `253/256` cases vs `0/256` on `AVX-512VNNI`).
   - **SWAR127 Domain Guard & `GF(2^61 - 1)` 2-Round Freivalds:** Full `8`-lane byte sweep rejects `0` and `128..255` (`-3`), validates `[1..127]`, and `GF(2^61 - 1)` 2-round Freivalds detects **`64/64`** injected faults with exact C11-to-Python vector parity.

---

## Reproducing Locally

```bash
# 1. Compile and execute both -O2 and ASan/UBSan C11 binaries in a temporary directory:
tmpdir="$(mktemp -d)"
trap 'rm -rf "${tmpdir:?}"' EXIT
gcc -O2 -std=c11 -Wall -Wextra -Werror had16_avx512_rht/had16_avx512_kernel.c -lm -o "$tmpdir/had16_o2"
gcc -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all \
  had16_avx512_rht/had16_avx512_kernel.c -lm -o "$tmpdir/had16_san"
"$tmpdir/had16_o2" > "$tmpdir/o2.json"
"$tmpdir/had16_san" > "$tmpdir/san.json"
cmp -s "$tmpdir/o2.json" "$tmpdir/san.json"

# 2. Run 3-mode isolated -I live-C verification (bit-identical JSON parity):
for flags in "-I -B" "-I -O -B" "-I -B -W error"; do
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
    python3 $flags had16_avx512_rht/had16_avx512_verify.py --live-c --check --json
done

# 3. Run built-in 20/20 R5 adversarial controls & unit test suite:
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  python3 -I -B had16_avx512_rht/had16_avx512_verify.py --test
```

---

## Honest Scope & Limitations

- Synthetic heavy-tailed and Walsh-coherent `cal`/`eval` activation blocks isolate exact transform dispersion and clipping physics without claiming end-to-end LLM perplexity changes.
- Optional `--bench` micro-benchmark timings in `had16_avx512_kernel.c` depend on host frequency scaling, thermals, and cache warmth and are strictly excluded from deterministic `verdict.json` and `REPORT.md` verification.
- On hosts without AVX-512 (such as AVX2-only CI runners), `had16_avx512_kernel.c` executes its exact portable C11 and AVX2 paths, reports `-1` sentinels for unexecuted AVX-512 paths, and cross-checks runtime CPUID features against `/proc/cpuinfo` without claiming AVX-512 hardware execution. Pass `--require-avx512` on AVX-512VNNI hosts to require all five ISA flags (`avx2`, `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni`).

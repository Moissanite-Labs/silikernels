/*
 * exact16_probe.c — Standalone C11 AVX2 / AVX-512BW / AVX-512VNNI Probe
 *
 * Verifies on host CPU silicon:
 *   Part A:
 *     1. Exact U8U8 integer accumulation boundary at n = 33,025 (INT32 exact) vs n = 33,026 (INT32 wrap)
 *     2. VPMADDUBSW (U8S8 -> sat_i16) pairwise saturation in AVX2 & AVX-512BW vs exact int64 & VPDPBUSD
 *     3. Guarded 4-bit/3-bit ([0..15] / [0..7]) vs full-U8 / [100..156] saturation exposure
 *   Part B:
 *     4. GF(2^61 - 1) 2-round Freivalds trace check + (w_sum, w_lin) 2-spare-row exact fault localization
 *        & recovery on (1536 x 8960, B=64) and (2048 x 6144, B=64) with full M x B buffer scans
 *        across 1,200 deterministic single-bit & burst-bit injections per shape
 *   Part C:
 *     5. Exhaustive 72 SEC + 2,556 DED verification for both Extended Hamming(72,64)
 *        and Balanced Minimal Odd-Weight Hsiao SECDED(72,64) across 64 deterministic 64-bit codewords
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

static inline uint64_t splitmix64_next(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ---------------- Part A: U8U8 vs VPMADDUBSW (U8S8) vs VPDPBUSD ---------------- */

static int64_t dot_u8s8_scalar_i64(const uint8_t* u, const int8_t* s, int n) {
    int64_t acc = 0;
    for (int i = 0; i < n; ++i) {
        acc += (int64_t)u[i] * (int64_t)s[i];
    }
    return acc;
}

static int64_t dot_u8s8_via_u8u8_offset_i32(const uint8_t* u, const int8_t* s, int n, int* overflow_flag) {
    int32_t acc_uu = 0;
    int32_t sum_u = 0;
    if (overflow_flag) *overflow_flag = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t uh = (uint32_t)((int32_t)s[i] + 128);
        uint32_t prod = (uint32_t)u[i] * uh;
        if (overflow_flag && (int64_t)acc_uu + (int64_t)prod > 2147483647LL) {
            *overflow_flag = 1;
        }
        acc_uu += (int32_t)prod;
        sum_u += (int32_t)u[i];
    }
    return (int64_t)acc_uu - 128LL * (int64_t)sum_u;
}

static int64_t dot_u8s8_maddubs_emul_i64(const uint8_t* u, const int8_t* s, int n) {
    int64_t acc = 0;
    int i = 0;
    for (; i + 1 < n; i += 2) {
        int32_t p = (int32_t)u[i] * (int32_t)s[i] + (int32_t)u[i + 1] * (int32_t)s[i + 1];
        if (p > 32767) p = 32767;
        if (p < -32768) p = -32768;
        acc += (int64_t)p;
    }
    if (i < n) {
        int32_t p = (int32_t)u[i] * (int32_t)s[i];
        if (p > 32767) p = 32767;
        if (p < -32768) p = -32768;
        acc += (int64_t)p;
    }
    return acc;
}

#ifdef __AVX2__
static int32_t dot_u8s8_avx2_maddubs(const uint8_t* u, const int8_t* s, int n) {
    __m256i acc = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1);
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m256i vu = _mm256_loadu_si256((const __m256i*)(const void*)(u + i));
        __m256i vs = _mm256_loadu_si256((const __m256i*)(const void*)(s + i));
        __m256i p16 = _mm256_maddubs_epi16(vu, vs);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4E));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xB1));
    int32_t total = _mm_cvtsi128_si32(sum);
    if (i < n) {
        total += (int32_t)dot_u8s8_maddubs_emul_i64(u + i, s + i, n - i);
    }
    return total;
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
static int32_t dot_u8s8_avx512bw_maddubs(const uint8_t* u, const int8_t* s, int n) {
    __m512i acc = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi16(1);
    int i = 0;
    for (; i + 63 < n; i += 64) {
        __m512i vu = _mm512_loadu_si512((const void*)(u + i));
        __m512i vs = _mm512_loadu_si512((const void*)(s + i));
        __m512i p16 = _mm512_maddubs_epi16(vu, vs);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones));
    }
    int32_t total = _mm512_reduce_add_epi32(acc);
    if (i < n) {
        total += (int32_t)dot_u8s8_maddubs_emul_i64(u + i, s + i, n - i);
    }
    return total;
}
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__)
static int32_t dot_u8s8_avx512vnni_dpbusd(const uint8_t* u, const int8_t* s, int n) {
    __m512i acc = _mm512_setzero_si512();
    int i = 0;
    for (; i + 63 < n; i += 64) {
        __m512i vu = _mm512_loadu_si512((const void*)(u + i));
        __m512i vs = _mm512_loadu_si512((const void*)(s + i));
        acc = _mm512_dpbusd_epi32(acc, vu, vs);
    }
    int32_t total = _mm512_reduce_add_epi32(acc);
    if (i < n) {
        total += (int32_t)dot_u8s8_scalar_i64(u + i, s + i, n - i);
    }
    return total;
}
#endif

typedef struct {
    int64_t u8u8_33025_i32;
    int64_t u8u8_33025_i64;
    int64_t u8u8_33026_i32_wrapped;
    int64_t u8u8_33026_u32;
    int64_t worst_neg_exact;
    int64_t worst_neg_maddubs;
    int64_t worst_neg_vnni;
    int64_t worst_pos_exact;
    int64_t worst_pos_maddubs;
    int64_t worst_pos_vnni;
    int     full_u8s8_vecs;
    int     full_u8s8_u8u8_offset_match_vecs;
    int     full_u8s8_avx2_drift_vecs;
    int     full_u8s8_avx512bw_drift_vecs;
    int     full_u8s8_avx512vnni_drift_vecs;
    int64_t full_u8s8_max_abs_drift;
    int     sk_4bit_drift_vecs;
    int     sk_3bit_drift_vecs;
    int     sk_hf_100_156_maddubs_drift_vecs;
    int     sk_hf_100_156_vnni_drift_vecs;
} PartAResult;

static int run_part_a(PartAResult* res) {
    memset(res, 0, sizeof(*res));

    int32_t acc32 = 0;
    uint32_t accu32 = 0;
    int64_t acc64 = 0;
    for (int i = 0; i < 33025; ++i) {
        int32_t prod = 255 * 255;
        acc32 = (int32_t)((uint32_t)acc32 + (uint32_t)prod);
        accu32 += (uint32_t)prod;
        acc64 += (int64_t)prod;
    }
    res->u8u8_33025_i32 = (int64_t)acc32;
    res->u8u8_33025_i64 = acc64;
    acc32 = (int32_t)((uint32_t)acc32 + (uint32_t)(255 * 255));
    accu32 += (uint32_t)(255 * 255);
    res->u8u8_33026_i32_wrapped = (int64_t)acc32;
    res->u8u8_33026_u32 = (int64_t)accu32;

    uint8_t wu[64];
    int8_t  ws[64];
    memset(wu, 0, sizeof(wu));
    memset(ws, 0, sizeof(ws));
    wu[0] = 255u; wu[1] = 255u;
    ws[0] = -128; ws[1] = -128;
    res->worst_neg_exact = dot_u8s8_scalar_i64(wu, ws, 64);
#if defined(__AVX512F__) && defined(__AVX512BW__)
    res->worst_neg_maddubs = (int64_t)dot_u8s8_avx512bw_maddubs(wu, ws, 64);
#else
    res->worst_neg_maddubs = dot_u8s8_maddubs_emul_i64(wu, ws, 64);
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    res->worst_neg_vnni = (int64_t)dot_u8s8_avx512vnni_dpbusd(wu, ws, 64);
#else
    res->worst_neg_vnni = res->worst_neg_exact;
#endif

    ws[0] = 127; ws[1] = 127;
    res->worst_pos_exact = dot_u8s8_scalar_i64(wu, ws, 64);
#if defined(__AVX512F__) && defined(__AVX512BW__)
    res->worst_pos_maddubs = (int64_t)dot_u8s8_avx512bw_maddubs(wu, ws, 64);
#else
    res->worst_pos_maddubs = dot_u8s8_maddubs_emul_i64(wu, ws, 64);
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    res->worst_pos_vnni = (int64_t)dot_u8s8_avx512vnni_dpbusd(wu, ws, 64);
#else
    res->worst_pos_vnni = res->worst_pos_exact;
#endif

    const int K = 1536;
    const int NV = 256;
    res->full_u8s8_vecs = NV;
    uint8_t* u = (uint8_t*)malloc((size_t)K);
    int8_t*  s = (int8_t*)malloc((size_t)K);
    if (!u || !s) {
        free(u);
        free(s);
        return -1;
    }

    uint64_t rng = 0x52020001ULL;
    for (int v = 0; v < NV; ++v) {
        for (int i = 0; i < K; ++i) {
            uint64_t r = splitmix64_next(&rng);
            u[i] = (uint8_t)(r & 0xFFu);
            s[i] = (int8_t)((int)((r >> 8) & 0xFFu) - 128);
        }
        int64_t ref = dot_u8s8_scalar_i64(u, s, K);
        int u8u8_ovf = 0;
        int64_t u8u8_dot = dot_u8s8_via_u8u8_offset_i32(u, s, K, &u8u8_ovf);
        if (!u8u8_ovf && u8u8_dot == ref) ++res->full_u8s8_u8u8_offset_match_vecs;

        int64_t emu = dot_u8s8_maddubs_emul_i64(u, s, K);
#if defined(__AVX512F__) && defined(__AVX512BW__)
        int64_t avx512bw = (int64_t)dot_u8s8_avx512bw_maddubs(u, s, K);
        if (avx512bw != emu) { free(u); free(s); return -3; }
        if (avx512bw != ref) ++res->full_u8s8_avx512bw_drift_vecs;
        int64_t diff = ref - avx512bw;
#else
        if (emu != ref) ++res->full_u8s8_avx512bw_drift_vecs;
        int64_t diff = ref - emu;
#endif
        if (diff < 0) diff = -diff;
        if (diff > res->full_u8s8_max_abs_drift) res->full_u8s8_max_abs_drift = diff;
#ifdef __AVX2__
        int64_t avx2 = (int64_t)dot_u8s8_avx2_maddubs(u, s, K);
        if (avx2 != emu) { free(u); free(s); return -4; }
        if (avx2 != ref) ++res->full_u8s8_avx2_drift_vecs;
#else
        if (emu != ref) ++res->full_u8s8_avx2_drift_vecs;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
        int64_t vnni = (int64_t)dot_u8s8_avx512vnni_dpbusd(u, s, K);
        if (vnni != ref) ++res->full_u8s8_avx512vnni_drift_vecs;
#endif

        for (int i = 0; i < K; ++i) {
            uint64_t r = splitmix64_next(&rng);
            u[i] = (uint8_t)(r & 0x0Fu);
            s[i] = (int8_t)((int)((r >> 8) % 255u) - 127);
        }
        ref = dot_u8s8_scalar_i64(u, s, K);
#if defined(__AVX512F__) && defined(__AVX512BW__)
        if ((int64_t)dot_u8s8_avx512bw_maddubs(u, s, K) != ref) ++res->sk_4bit_drift_vecs;
#else
        if (dot_u8s8_maddubs_emul_i64(u, s, K) != ref) ++res->sk_4bit_drift_vecs;
#endif

        for (int i = 0; i < K; ++i) {
            uint64_t r = splitmix64_next(&rng);
            u[i] = (uint8_t)(r & 0x07u);
            s[i] = (int8_t)((int)((r >> 8) % 255u) - 127);
        }
        ref = dot_u8s8_scalar_i64(u, s, K);
#if defined(__AVX512F__) && defined(__AVX512BW__)
        if ((int64_t)dot_u8s8_avx512bw_maddubs(u, s, K) != ref) ++res->sk_3bit_drift_vecs;
#else
        if (dot_u8s8_maddubs_emul_i64(u, s, K) != ref) ++res->sk_3bit_drift_vecs;
#endif

        for (int i = 0; i < K; ++i) {
            uint64_t r = splitmix64_next(&rng);
            u[i] = (uint8_t)(100u + (r % 57u));
            s[i] = (int8_t)((int)((r >> 8) & 0xFFu) - 128);
        }
        ref = dot_u8s8_scalar_i64(u, s, K);
#if defined(__AVX512F__) && defined(__AVX512BW__)
        if ((int64_t)dot_u8s8_avx512bw_maddubs(u, s, K) != ref) ++res->sk_hf_100_156_maddubs_drift_vecs;
#else
        if (dot_u8s8_maddubs_emul_i64(u, s, K) != ref) ++res->sk_hf_100_156_maddubs_drift_vecs;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
        if ((int64_t)dot_u8s8_avx512vnni_dpbusd(u, s, K) != ref) ++res->sk_hf_100_156_vnni_drift_vecs;
#endif
    }

    free(u);
    free(s);
    return 0;
}

/* ---------------- Part B: GF(2^61 - 1) Freivalds + Spare-Row Recovery ---------------- */

static const uint64_t GF_P = (1ULL << 61) - 1ULL;

static inline uint64_t gf_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= GF_P) ? (s - GF_P) : s;
}

static inline uint64_t gf_mul(uint64_t a, uint64_t b) {
    __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    uint64_t lo = (uint64_t)prod & GF_P;
    uint64_t hi = (uint64_t)(prod >> 61);
    uint64_t s = lo + hi;
    return (s >= GF_P) ? (s - GF_P) : s;
}

static uint64_t gf_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1ULL;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = gf_mul(res, base);
        base = gf_mul(base, base);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t gf_inv(uint64_t a) {
    return gf_pow(a, GF_P - 2ULL);
}

typedef struct {
    int      M;
    int      K;
    int      B;
    uint64_t prover_macs;
    uint64_t freivalds_2r_macs;
    int      n_injections;
    int      single_bit_injections;
    int      burst_bit_injections;
    int      detected_1r;
    int      detected_2r;
    int      spare_row_localized;
    int      spare_row_healed;
    double   prover_ms;
    double   freivalds_2r_ms;
    double   spare_row_check_ms;
} PartBShapeResult;

static int run_part_b_shape(int M, int K, int B, int n_injections, uint64_t seed, PartBShapeResult* out) {
    memset(out, 0, sizeof(*out));
    out->M = M;
    out->K = K;
    out->B = B;
    out->prover_macs = (uint64_t)M * (uint64_t)K * (uint64_t)B;
    out->freivalds_2r_macs = 2ULL * ((uint64_t)M * (uint64_t)B + (uint64_t)M * (uint64_t)K + (uint64_t)K * (uint64_t)B);
    out->n_injections = n_injections;

    int8_t* W = (int8_t*)malloc((size_t)M * (size_t)K);
    int8_t* X = (int8_t*)malloc((size_t)K * (size_t)B);
    int32_t* Y_ref = (int32_t*)malloc((size_t)M * (size_t)B * sizeof(int32_t));
    int32_t* Y_work = (int32_t*)malloc((size_t)M * (size_t)B * sizeof(int32_t));
    int64_t* w_sum = (int64_t*)calloc((size_t)K, sizeof(int64_t));
    int64_t* w_lin = (int64_t*)calloc((size_t)K, sizeof(int64_t));
    uint64_t* r1 = (uint64_t*)malloc((size_t)M * sizeof(uint64_t));
    uint64_t* r2 = (uint64_t*)malloc((size_t)M * sizeof(uint64_t));
    uint64_t* rw1 = (uint64_t*)malloc((size_t)K * sizeof(uint64_t));
    uint64_t* rw2 = (uint64_t*)malloc((size_t)K * sizeof(uint64_t));
    uint64_t* lhs1 = (uint64_t*)malloc((size_t)B * sizeof(uint64_t));
    uint64_t* lhs2 = (uint64_t*)malloc((size_t)B * sizeof(uint64_t));
    uint64_t* rhs1 = (uint64_t*)malloc((size_t)B * sizeof(uint64_t));
    uint64_t* rhs2 = (uint64_t*)malloc((size_t)B * sizeof(uint64_t));
    int64_t* sp_sum_x = (int64_t*)malloc((size_t)B * sizeof(int64_t));
    int64_t* sp_lin_x = (int64_t*)malloc((size_t)B * sizeof(int64_t));
    int64_t* col_sum = (int64_t*)malloc((size_t)B * sizeof(int64_t));
    int64_t* col_lin = (int64_t*)malloc((size_t)B * sizeof(int64_t));

    if (!W || !X || !Y_ref || !Y_work || !w_sum || !w_lin ||
        !r1 || !r2 || !rw1 || !rw2 || !lhs1 || !lhs2 || !rhs1 || !rhs2 ||
        !sp_sum_x || !sp_lin_x || !col_sum || !col_lin) {
        free(W); free(X); free(Y_ref); free(Y_work); free(w_sum); free(w_lin);
        free(r1); free(r2); free(rw1); free(rw2); free(lhs1); free(lhs2); free(rhs1); free(rhs2);
        free(sp_sum_x); free(sp_lin_x); free(col_sum); free(col_lin);
        return -1;
    }

    uint64_t rng = seed;
    for (int i = 0; i < M * K; ++i) {
        W[i] = (int8_t)((int)(splitmix64_next(&rng) % 255u) - 127);
    }
    for (int i = 0; i < K * B; ++i) {
        int8_t xv = (int8_t)((int)(splitmix64_next(&rng) % 255u) - 127);
        X[i] = (xv == 0) ? 1 : xv;
    }

    for (int r = 0; r < M; ++r) {
        const int8_t* wr = W + (size_t)r * (size_t)K;
        int64_t row_wt = (int64_t)(r + 1);
        for (int k = 0; k < K; ++k) {
            int64_t wv = (int64_t)wr[k];
            w_sum[k] += wv;
            w_lin[k] += row_wt * wv;
        }
    }

    double t0 = now_ms();
    for (int r = 0; r < M; ++r) {
        const int8_t* wr = W + (size_t)r * (size_t)K;
        int32_t* yr = Y_ref + (size_t)r * (size_t)B;
        memset(yr, 0, (size_t)B * sizeof(int32_t));
        for (int k = 0; k < K; ++k) {
            int32_t wv = (int32_t)wr[k];
            const int8_t* xk = X + (size_t)k * (size_t)B;
            for (int b = 0; b < B; ++b) {
                yr[b] += wv * (int32_t)xk[b];
            }
        }
    }
    out->prover_ms = now_ms() - t0;

    double ts0 = now_ms();
    for (int b = 0; b < B; ++b) {
        sp_sum_x[b] = 0;
        sp_lin_x[b] = 0;
    }
    for (int k = 0; k < K; ++k) {
        int64_t ws = w_sum[k];
        int64_t wl = w_lin[k];
        const int8_t* xk = X + (size_t)k * (size_t)B;
        for (int b = 0; b < B; ++b) {
            int64_t xv = (int64_t)xk[b];
            sp_sum_x[b] += ws * xv;
            sp_lin_x[b] += wl * xv;
        }
    }
    out->spare_row_check_ms = now_ms() - ts0;

    double tf0 = now_ms();
    for (int r = 0; r < M; ++r) {
        r1[r] = (splitmix64_next(&rng) % (GF_P - 1ULL)) + 1ULL;
        r2[r] = (splitmix64_next(&rng) % (GF_P - 1ULL)) + 1ULL;
    }
    for (int k = 0; k < K; ++k) {
        rw1[k] = 0ULL;
        rw2[k] = 0ULL;
    }
    for (int r = 0; r < M; ++r) {
        const int8_t* wr = W + (size_t)r * (size_t)K;
        uint64_t c1 = r1[r];
        uint64_t c2 = r2[r];
        for (int k = 0; k < K; ++k) {
            int64_t wv = (int64_t)wr[k];
            uint64_t wm = (wv >= 0) ? (uint64_t)wv : (GF_P - (uint64_t)(-wv));
            rw1[k] = gf_add(rw1[k], gf_mul(c1, wm));
            rw2[k] = gf_add(rw2[k], gf_mul(c2, wm));
        }
    }
    for (int b = 0; b < B; ++b) {
        lhs1[b] = 0ULL; lhs2[b] = 0ULL;
        rhs1[b] = 0ULL; rhs2[b] = 0ULL;
    }
    for (int r = 0; r < M; ++r) {
        const int32_t* yr = Y_ref + (size_t)r * (size_t)B;
        uint64_t c1 = r1[r];
        uint64_t c2 = r2[r];
        for (int b = 0; b < B; ++b) {
            int64_t yv = (int64_t)yr[b];
            uint64_t ym = (yv >= 0) ? (uint64_t)yv : (GF_P - (uint64_t)(-yv));
            lhs1[b] = gf_add(lhs1[b], gf_mul(c1, ym));
            lhs2[b] = gf_add(lhs2[b], gf_mul(c2, ym));
        }
    }
    for (int k = 0; k < K; ++k) {
        const int8_t* xk = X + (size_t)k * (size_t)B;
        uint64_t w1 = rw1[k];
        uint64_t w2 = rw2[k];
        for (int b = 0; b < B; ++b) {
            int64_t xv = (int64_t)xk[b];
            uint64_t xm = (xv >= 0) ? (uint64_t)xv : (GF_P - (uint64_t)(-xv));
            rhs1[b] = gf_add(rhs1[b], gf_mul(w1, xm));
            rhs2[b] = gf_add(rhs2[b], gf_mul(w2, xm));
        }
    }
    out->freivalds_2r_ms = now_ms() - tf0;

    for (int b = 0; b < B; ++b) {
        if (lhs1[b] != rhs1[b] || lhs2[b] != rhs2[b]) {
            free(W); free(X); free(Y_ref); free(Y_work); free(w_sum); free(w_lin);
            free(r1); free(r2); free(rw1); free(rw2); free(lhs1); free(lhs2); free(rhs1); free(rhs2);
            free(sp_sum_x); free(sp_lin_x); free(col_sum); free(col_lin);
            return -2;
        }
    }

    /* Full non-incremental M x B fault injection & localized recovery across all n_injections */
    memcpy(Y_work, Y_ref, (size_t)M * (size_t)B * sizeof(int32_t));
    for (int inj = 0; inj < n_injections; ++inj) {
        int r_fault = (int)(splitmix64_next(&rng) % (uint64_t)M);
        int is_burst = (inj & 1);
        int is_weight = ((inj >> 1) & 1);
        if (is_burst) ++out->burst_bit_injections; else ++out->single_bit_injections;

        int32_t* row_work = Y_work + (size_t)r_fault * (size_t)B;
        const int32_t* row_ref = Y_ref + (size_t)r_fault * (size_t)B;

        if (!is_weight) {
            int b_fault = (int)(splitmix64_next(&rng) % (uint64_t)B);
            uint32_t mask = is_burst
                ? ((uint32_t)(splitmix64_next(&rng) & 0xFFFFu) | 0x3u)
                : (1u << (splitmix64_next(&rng) % 31u));
            int32_t orig_y = row_ref[b_fault];
            int32_t fault_y = (int32_t)((uint32_t)orig_y ^ mask);
            if (fault_y == orig_y) fault_y ^= 1;
            row_work[b_fault] = fault_y;
        } else {
            int k_fault = (int)(splitmix64_next(&rng) % (uint64_t)K);
            int8_t wold = W[(size_t)r_fault * (size_t)K + (size_t)k_fault];
            int8_t wnew = is_burst ? (int8_t)(wold ^ 0x5A) : (int8_t)(wold ^ (1 << (splitmix64_next(&rng) % 7u)));
            if (wnew == wold) wnew ^= 1;
            int32_t dw = (int32_t)wnew - (int32_t)wold;
            const int8_t* xk = X + (size_t)k_fault * (size_t)B;
            for (int b = 0; b < B; ++b) {
                row_work[b] = row_ref[b] + dw * (int32_t)xk[b];
            }
        }

        /* Full M x B scan for Freivalds r1^T Y_work, r2^T Y_work AND spare-row sums */
        for (int b = 0; b < B; ++b) {
            lhs1[b] = 0ULL;
            lhs2[b] = 0ULL;
            col_sum[b] = 0;
            col_lin[b] = 0;
        }
        for (int r = 0; r < M; ++r) {
            const int32_t* yr = Y_work + (size_t)r * (size_t)B;
            uint64_t c1 = r1[r];
            uint64_t c2 = r2[r];
            int64_t rw = (int64_t)(r + 1);
            for (int b = 0; b < B; ++b) {
                int64_t yv = (int64_t)yr[b];
                uint64_t ym = (yv >= 0) ? (uint64_t)yv : (GF_P - (uint64_t)(-yv));
                lhs1[b] = gf_add(lhs1[b], gf_mul(c1, ym));
                lhs2[b] = gf_add(lhs2[b], gf_mul(c2, ym));
                col_sum[b] += yv;
                col_lin[b] += rw * yv;
            }
        }

        int hit1 = 0, hit2 = 0;
        for (int b = 0; b < B; ++b) {
            if (lhs1[b] != rhs1[b]) hit1 = 1;
            if (lhs1[b] != rhs1[b] || lhs2[b] != rhs2[b]) hit2 = 1;
        }
        if (hit1) ++out->detected_1r;
        if (hit2) ++out->detected_2r;

        /* Spare-row localization & zero-recompute exact recovery across all B columns */
        int loc_row = -1;
        int loc_ok = 1;
        for (int b = 0; b < B; ++b) {
            int64_t s0 = col_sum[b] - sp_sum_x[b];
            int64_t s1 = col_lin[b] - sp_lin_x[b];
            if (s0 != 0) {
                uint64_t u_s0 = (s0 >= 0) ? (uint64_t)s0 : (GF_P - (uint64_t)(-s0));
                uint64_t u_s1 = (s1 >= 0) ? (uint64_t)s1 : (GF_P - (uint64_t)(-s1));
                int r_est = (int)gf_mul(u_s1, gf_inv(u_s0)) - 1;
                if (loc_row == -1) loc_row = r_est;
                if (r_est != r_fault || r_est != loc_row) loc_ok = 0;
            } else if (s1 != 0) {
                loc_ok = 0;
            }
        }
        if (loc_row == r_fault && loc_ok) {
            ++out->spare_row_localized;
            for (int b = 0; b < B; ++b) {
                int64_t s0 = col_sum[b] - sp_sum_x[b];
                if (s0 != 0) {
                    Y_work[(size_t)loc_row * (size_t)B + (size_t)b] =
                        (int32_t)((int64_t)Y_work[(size_t)loc_row * (size_t)B + (size_t)b] - s0);
                }
            }
            if (memcmp(row_work, row_ref, (size_t)B * sizeof(int32_t)) == 0) {
                ++out->spare_row_healed;
            }
        }
        memcpy(row_work, row_ref, (size_t)B * sizeof(int32_t));
    }

    free(W); free(X); free(Y_ref); free(Y_work); free(w_sum); free(w_lin);
    free(r1); free(r2); free(rw1); free(rw2); free(lhs1); free(lhs2); free(rhs1); free(rhs2);
    free(sp_sum_x); free(sp_lin_x); free(col_sum); free(col_lin);
    return 0;
}

/* ---------------- Part C: SECDED(72,64) Extended Hamming vs Hsiao ---------------- */

static uint8_t sq_secded72_encode(uint64_t w64) {
    static const uint32_t kLo[7] = {
        0x56aaad5bu, 0x9b33366du, 0xe3c3c78eu, 0x03fc07f0u, 0x03fff800u, 0xfc000000u, 0x00000000u
    };
    static const uint32_t kHi[7] = {
        0xab555555u, 0xcd999999u, 0xf1e1e1e1u, 0x01fe01feu, 0x01fffe00u, 0x01ffffffu, 0xfe000000u
    };
    uint32_t w0 = (uint32_t)w64;
    uint32_t w1 = (uint32_t)(w64 >> 32);
    uint32_t p7 = 0u;
    for (int k = 0; k < 7; ++k) {
        uint32_t pk = (uint32_t)(__builtin_popcount(w0 & kLo[k]) + __builtin_popcount(w1 & kHi[k])) & 1u;
        p7 |= (pk << k);
    }
    uint32_t pall = (uint32_t)(__builtin_popcount(w0) + __builtin_popcount(w1) + __builtin_popcount(p7)) & 1u;
    return (uint8_t)(p7 | (pall << 7));
}

static int sq_secded72_decode(uint64_t* w64, uint8_t ecc8) {
    static const uint32_t kLo[7] = {
        0x56aaad5bu, 0x9b33366du, 0xe3c3c78eu, 0x03fc07f0u, 0x03fff800u, 0xfc000000u, 0x00000000u
    };
    static const uint32_t kHi[7] = {
        0xab555555u, 0xcd999999u, 0xf1e1e1e1u, 0x01fe01feu, 0x01fffe00u, 0x01ffffffu, 0xfe000000u
    };
    uint32_t w0 = (uint32_t)(*w64);
    uint32_t w1 = (uint32_t)((*w64) >> 32);
    uint32_t syn = (uint32_t)(ecc8 & 0x7Fu);
    for (int k = 0; k < 7; ++k) {
        uint32_t pk = (uint32_t)(__builtin_popcount(w0 & kLo[k]) + __builtin_popcount(w1 & kHi[k])) & 1u;
        syn ^= (pk << k);
    }
    uint32_t perr = (uint32_t)(__builtin_popcount(w0) + __builtin_popcount(w1) + __builtin_popcount(ecc8)) & 1u;
    if (syn == 0u && perr == 0u) return 0;
    if (perr == 1u) {
        if (syn == 0u || (syn & (syn - 1u)) == 0u) return 1;
        if (syn > 71u) return 2;
        uint32_t p2_le = 32u - (uint32_t)__builtin_clz(syn);
        uint32_t bit = syn - 1u - p2_le;
        *w64 ^= (1ULL << bit);
        return 1;
    }
    return 2;
}

static void build_hsiao_tables(uint64_t row_masks[8], uint8_t col_syn[72]) {
    int idx = 0;
    for (int a = 0; a < 8; ++a) {
        for (int b = a + 1; b < 8; ++b) {
            for (int c = b + 1; c < 8; ++c) {
                col_syn[idx++] = (uint8_t)((1u << a) | (1u << b) | (1u << c));
            }
        }
    }
    for (int r = 0; r < 8; ++r) {
        uint8_t v = 0u;
        for (int j = 0; j < 5; ++j) {
            v |= (uint8_t)(1u << ((r + j) % 8));
        }
        col_syn[idx++] = v;
    }
    for (int r = 0; r < 8; ++r) {
        col_syn[idx++] = (uint8_t)(1u << r);
    }
    for (int r = 0; r < 8; ++r) {
        uint64_t m = 0ULL;
        for (int j = 0; j < 64; ++j) {
            if ((col_syn[j] >> r) & 1u) m |= (1ULL << j);
        }
        row_masks[r] = m;
    }
}

static uint8_t hsiao_encode(const uint64_t row_masks[8], uint64_t w64) {
    uint8_t ecc = 0u;
    for (int r = 0; r < 8; ++r) {
        uint8_t p = (uint8_t)(__builtin_popcountll(w64 & row_masks[r]) & 1);
        ecc |= (uint8_t)(p << r);
    }
    return ecc;
}

static int hsiao_decode(const uint64_t row_masks[8], const uint8_t col_syn[72], uint64_t* w64, uint8_t ecc8) {
    uint8_t syn = (uint8_t)(hsiao_encode(row_masks, *w64) ^ ecc8);
    if (syn == 0u) return 0;
    int wt = __builtin_popcount((unsigned)syn);
    if ((wt & 1) == 0) return 2;
    for (int j = 0; j < 72; ++j) {
        if (col_syn[j] == syn) {
            if (j < 64) *w64 ^= (1ULL << j);
            return 1;
        }
    }
    return 2;
}

typedef struct {
    int n_words;
    int sq_clean_ok;
    int sq_sec_ok;
    int sq_ded_ok;
    int hsiao_clean_ok;
    int hsiao_sec_ok;
    int hsiao_ded_ok;
} PartCResult;

static void run_part_c(PartCResult* out) {
    memset(out, 0, sizeof(*out));
    uint64_t row_masks[8];
    uint8_t  col_syn[72];
    build_hsiao_tables(row_masks, col_syn);

    const int NW = 64;
    out->n_words = NW;
    uint64_t rng = 0x5202C7264ULL;

    for (int w = 0; w < NW; ++w) {
        uint64_t orig = (w == 0) ? 0ULL : (w == 1 ? ~0ULL : splitmix64_next(&rng));

        {
            uint8_t ecc = sq_secded72_encode(orig);
            uint64_t d = orig;
            if (sq_secded72_decode(&d, ecc) == 0 && d == orig) ++out->sq_clean_ok;

            int sec_pass = 0;
            for (int b = 0; b < 72; ++b) {
                uint64_t dw = (b < 64) ? (orig ^ (1ULL << b)) : orig;
                uint8_t  de = (b < 64) ? ecc : (uint8_t)(ecc ^ (1u << (b - 64)));
                if (sq_secded72_decode(&dw, de) == 1 && dw == orig) ++sec_pass;
            }
            if (sec_pass == 72) ++out->sq_sec_ok;

            int ded_pass = 0;
            for (int b1 = 0; b1 < 72; ++b1) {
                for (int b2 = b1 + 1; b2 < 72; ++b2) {
                    uint64_t dw = orig;
                    uint8_t  de = ecc;
                    if (b1 < 64) dw ^= (1ULL << b1); else de ^= (uint8_t)(1u << (b1 - 64));
                    if (b2 < 64) dw ^= (1ULL << b2); else de ^= (uint8_t)(1u << (b2 - 64));
                    if (sq_secded72_decode(&dw, de) == 2) ++ded_pass;
                }
            }
            if (ded_pass == 2556) ++out->sq_ded_ok;
        }

        {
            uint8_t ecc = hsiao_encode(row_masks, orig);
            uint64_t d = orig;
            if (hsiao_decode(row_masks, col_syn, &d, ecc) == 0 && d == orig) ++out->hsiao_clean_ok;

            int sec_pass = 0;
            for (int b = 0; b < 72; ++b) {
                uint64_t dw = (b < 64) ? (orig ^ (1ULL << b)) : orig;
                uint8_t  de = (b < 64) ? ecc : (uint8_t)(ecc ^ (1u << (b - 64)));
                if (hsiao_decode(row_masks, col_syn, &dw, de) == 1 && dw == orig) ++sec_pass;
            }
            if (sec_pass == 72) ++out->hsiao_sec_ok;

            int ded_pass = 0;
            for (int b1 = 0; b1 < 72; ++b1) {
                for (int b2 = b1 + 1; b2 < 72; ++b2) {
                    uint64_t dw = orig;
                    uint8_t  de = ecc;
                    if (b1 < 64) dw ^= (1ULL << b1); else de ^= (uint8_t)(1u << (b1 - 64));
                    if (b2 < 64) dw ^= (1ULL << b2); else de ^= (uint8_t)(1u << (b2 - 64));
                    if (hsiao_decode(row_masks, col_syn, &dw, de) == 2) ++ded_pass;
                }
            }
            if (ded_pass == 2556) ++out->hsiao_ded_ok;
        }
    }
}

int main(int argc, char** argv) {
    int include_timing = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--timing") == 0) include_timing = 1;
    }

    PartAResult pa;
    PartBShapeResult pb_sqw, pb_slq;
    PartCResult pc;

    if (run_part_a(&pa) != 0) return 1;
    if (run_part_b_shape(1536, 8960, 64, 1200, 0x5202B1ULL, &pb_sqw) != 0) return 2;
    if (run_part_b_shape(2048, 6144, 64, 1200, 0x5202B2ULL, &pb_slq) != 0) return 3;
    run_part_c(&pc);

    int has_avx2 = 0, has_avx512bw = 0, has_avx512vnni = 0;
#ifdef __AVX2__
    has_avx2 = 1;
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
    has_avx512bw = 1;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    has_avx512vnni = 1;
#endif

    printf("{\n");
    printf("  \"isa\": {\"avx2\": %d, \"avx512bw\": %d, \"avx512vnni\": %d},\n",
           has_avx2, has_avx512bw, has_avx512vnni);
    printf("  \"part_a\": {\n");
    printf("    \"u8u8_33025_i32\": %" PRId64 ",\n", pa.u8u8_33025_i32);
    printf("    \"u8u8_33025_i64\": %" PRId64 ",\n", pa.u8u8_33025_i64);
    printf("    \"u8u8_33026_i32_wrapped\": %" PRId64 ",\n", pa.u8u8_33026_i32_wrapped);
    printf("    \"u8u8_33026_u32\": %" PRId64 ",\n", pa.u8u8_33026_u32);
    printf("    \"worst_neg_exact\": %" PRId64 ",\n", pa.worst_neg_exact);
    printf("    \"worst_neg_maddubs\": %" PRId64 ",\n", pa.worst_neg_maddubs);
    printf("    \"worst_neg_vnni\": %" PRId64 ",\n", pa.worst_neg_vnni);
    printf("    \"worst_pos_exact\": %" PRId64 ",\n", pa.worst_pos_exact);
    printf("    \"worst_pos_maddubs\": %" PRId64 ",\n", pa.worst_pos_maddubs);
    printf("    \"worst_pos_vnni\": %" PRId64 ",\n", pa.worst_pos_vnni);
    printf("    \"full_u8s8_vecs\": %d,\n", pa.full_u8s8_vecs);
    printf("    \"full_u8s8_u8u8_offset_match_vecs\": %d,\n", pa.full_u8s8_u8u8_offset_match_vecs);
    printf("    \"full_u8s8_avx2_drift_vecs\": %d,\n", pa.full_u8s8_avx2_drift_vecs);
    printf("    \"full_u8s8_avx512bw_drift_vecs\": %d,\n", pa.full_u8s8_avx512bw_drift_vecs);
    printf("    \"full_u8s8_avx512vnni_drift_vecs\": %d,\n", pa.full_u8s8_avx512vnni_drift_vecs);
    printf("    \"full_u8s8_max_abs_drift\": %" PRId64 ",\n", pa.full_u8s8_max_abs_drift);
    printf("    \"sk_4bit_drift_vecs\": %d,\n", pa.sk_4bit_drift_vecs);
    printf("    \"sk_3bit_drift_vecs\": %d,\n", pa.sk_3bit_drift_vecs);
    printf("    \"sk_hf_100_156_maddubs_drift_vecs\": %d,\n", pa.sk_hf_100_156_maddubs_drift_vecs);
    printf("    \"sk_hf_100_156_vnni_drift_vecs\": %d\n", pa.sk_hf_100_156_vnni_drift_vecs);
    printf("  },\n");
    printf("  \"part_b\": {\n");
    printf("    \"siliqwen_1536x8960_b64\": {\n");
    printf("      \"prover_macs\": %" PRIu64 ", \"freivalds_2r_macs\": %" PRIu64 ",\n", pb_sqw.prover_macs, pb_sqw.freivalds_2r_macs);
    printf("      \"n_injections\": %d, \"single_bit\": %d, \"burst_bit\": %d, \"detected_1r\": %d, \"detected_2r\": %d, \"spare_row_localized\": %d, \"spare_row_healed\": %d",
           pb_sqw.n_injections, pb_sqw.single_bit_injections, pb_sqw.burst_bit_injections,
           pb_sqw.detected_1r, pb_sqw.detected_2r, pb_sqw.spare_row_localized, pb_sqw.spare_row_healed);
    if (include_timing) {
        printf(",\n      \"uncontrolled_timing_ms\": {\"prover\": %.3f, \"freivalds_2r\": %.3f, \"spare_row\": %.3f}\n",
               pb_sqw.prover_ms, pb_sqw.freivalds_2r_ms, pb_sqw.spare_row_check_ms);
    } else {
        printf("\n");
    }
    printf("    },\n");
    printf("    \"silqing_2048x6144_b64\": {\n");
    printf("      \"prover_macs\": %" PRIu64 ", \"freivalds_2r_macs\": %" PRIu64 ",\n", pb_slq.prover_macs, pb_slq.freivalds_2r_macs);
    printf("      \"n_injections\": %d, \"single_bit\": %d, \"burst_bit\": %d, \"detected_1r\": %d, \"detected_2r\": %d, \"spare_row_localized\": %d, \"spare_row_healed\": %d",
           pb_slq.n_injections, pb_slq.single_bit_injections, pb_slq.burst_bit_injections,
           pb_slq.detected_1r, pb_slq.detected_2r, pb_slq.spare_row_localized, pb_slq.spare_row_healed);
    if (include_timing) {
        printf(",\n      \"uncontrolled_timing_ms\": {\"prover\": %.3f, \"freivalds_2r\": %.3f, \"spare_row\": %.3f}\n",
               pb_slq.prover_ms, pb_slq.freivalds_2r_ms, pb_slq.spare_row_check_ms);
    } else {
        printf("\n");
    }
    printf("    }\n");
    printf("  },\n");
    printf("  \"part_c\": {\n");
    printf("    \"n_words\": %d,\n", pc.n_words);
    printf("    \"sq_clean_ok\": %d, \"sq_sec_ok\": %d, \"sq_ded_ok\": %d,\n", pc.sq_clean_ok, pc.sq_sec_ok, pc.sq_ded_ok);
    printf("    \"hsiao_clean_ok\": %d, \"hsiao_sec_ok\": %d, \"hsiao_ded_ok\": %d\n", pc.hsiao_clean_ok, pc.hsiao_sec_ok, pc.hsiao_ded_ok);
    printf("  }\n");
    printf("}\n");
    return 0;
}

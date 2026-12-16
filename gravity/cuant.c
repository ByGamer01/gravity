/* Matrix multiply with int8 / int4 weights without converting them to float, as in llama.cpp.
 *
 * Format (that of GGUF Q8_0 and Q4_0): each column of W is stored in blocks
 * of 32 values with one float scale per block.
 *   Q8_0: 32 int8 per block                          -> 1.125 bytes/weight
 *   Q4_0: 32 4-bit values in 16 bytes (+8)           -> 0.625 bytes/weight
 * The input x is also quantized to int8 in blocks of 32, and each block is an
 * integer dot product: on ARM with dotprod (Pi 5, Apple) it is two `vdotq_s32`.
 *
 * y[m, n] = sum_b  dx[m, b] * dw[n, b] * <qx[m, b], qw[n, b]>
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define QK 32

static void cuantiza_fila(const float *x, int K, int8_t *q, float *d) {
    for (int b = 0; b < K / QK; b++) {
        const float *v = x + b * QK;
        float amax = 0.f;
        for (int i = 0; i < QK; i++) amax = fmaxf(amax, fabsf(v[i]));
        float s = amax / 127.f, inv = s > 0.f ? 1.f / s : 0.f;
        d[b] = s;
        for (int i = 0; i < QK; i++) q[b * QK + i] = (int8_t)lrintf(v[i] * inv);
    }
}

#if defined(__ARM_NEON) && defined(__aarch64__)
/* <a, b> of 32 int8 as 4 partial sums; converted to float outside, no horizontal sum per block */
static inline int32x4_t punto_v(int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), a0, b0), a1, b1);
#else  /* Pi 4: no dotprod. Two int8 products fit in int16 (2·127² < 32767) */
    int16x8_t p = vmlal_s8(vmull_s8(vget_low_s8(a0), vget_low_s8(b0)), vget_high_s8(a0), vget_high_s8(b0));
    int16x8_t r = vmlal_s8(vmull_s8(vget_low_s8(a1), vget_low_s8(b1)), vget_high_s8(a1), vget_high_s8(b1));
    return vaddq_s32(vpaddlq_s16(p), vpaddlq_s16(r));
#endif
}

static float columna(const int8_t *qx, const float *dx, const uint8_t *qw, const float *dw, int nb, int q4) {
    float32x4_t acc = vdupq_n_f32(0.f);
    for (int b = 0; b < nb; b++) {
        int8x16_t a0 = vld1q_s8(qx + b * QK), a1 = vld1q_s8(qx + b * QK + 16), w0, w1;
        if (q4) {  /* byte i holds value i (low nibble) and value i+16 (high), offset by +8 */
            uint8x16_t v = vld1q_u8(qw + b * (QK / 2));
            w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
            w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), vdupq_n_s8(8));
        } else {
            w0 = vld1q_s8((const int8_t *)qw + b * QK);
            w1 = vld1q_s8((const int8_t *)qw + b * QK + 16);
        }
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(punto_v(a0, a1, w0, w1)), dx[b] * dw[b]);
    }
    return vaddvq_f32(acc);
}

static inline void pesos_bloque(const uint8_t *qw, int b, int q4, int8x16_t *w0, int8x16_t *w1) {
    if (q4) {
        uint8x16_t v = vld1q_u8(qw + b * (QK / 2));
        *w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
        *w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), vdupq_n_s8(8));
    } else {
        *w0 = vld1q_s8((const int8_t *)qw + b * QK);
        *w1 = vld1q_s8((const int8_t *)qw + b * QK + 16);
    }
}

/* 4 columns at once: 4 independent accumulators, input loaded once */
static void columnas4(const int8_t *qx, const float *dx, const uint8_t *qw, const float *dw,
                      int nb, int q4, size_t paso_col, float *y) {
    float32x4_t acc[4] = {vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f)};
    for (int b = 0; b < nb; b++) {
        int8x16_t a0 = vld1q_s8(qx + b * QK), a1 = vld1q_s8(qx + b * QK + 16), w0, w1;
        for (int c = 0; c < 4; c++) {
            pesos_bloque(qw + c * paso_col, b, q4, &w0, &w1);
            acc[c] = vmlaq_n_f32(acc[c], vcvtq_f32_s32(punto_v(a0, a1, w0, w1)), dx[b] * dw[c * nb + b]);
        }
    }
    for (int c = 0; c < 4; c++) y[c] = vaddvq_f32(acc[c]);
}
#define HAY_COLUMNAS4 1
#else
static float columna(const int8_t *qx, const float *dx, const uint8_t *qw, const float *dw, int nb, int q4) {
    float s = 0.f;
    for (int b = 0; b < nb; b++) {
        const int8_t *a = qx + b * QK;
        int32_t p = 0;
        if (q4) {
            const uint8_t *w = qw + b * (QK / 2);
            for (int i = 0; i < 16; i++)
                p += a[i] * ((w[i] & 0x0F) - 8) + a[i + 16] * ((w[i] >> 4) - 8);
        } else {
            const int8_t *w = (const int8_t *)qw + b * QK;
            for (int i = 0; i < QK; i++) p += a[i] * w[i];
        }
        s += (float)p * dx[b] * dw[b];
    }
    return s;
}
#endif

typedef struct {
    const int8_t *qx; const float *dx; const void *qw; const float *dw;
    float *y; int M, K, N, n0, n1, q4;
} Trabajo;

static void *trozo(void *arg) {
    const Trabajo *t = (const Trabajo *)arg;
    const int nb = t->K / QK, paso = t->q4 ? QK / 2 : QK;
    for (int m = 0; m < t->M; m++) {
        const int8_t *qx = t->qx + (size_t)m * t->K;
        const float *dx = t->dx + (size_t)m * nb;
        int n = t->n0;
#ifdef HAY_COLUMNAS4
        for (; n + 4 <= t->n1; n += 4)
            columnas4(qx, dx, (const uint8_t *)t->qw + (size_t)n * nb * paso, t->dw + (size_t)n * nb,
                      nb, t->q4, (size_t)nb * paso, t->y + (size_t)m * t->N + n);
#endif
        for (; n < t->n1; n++) {
            const uint8_t *qw = (const uint8_t *)t->qw + (size_t)n * nb * paso;
            const float *dw = t->dw + (size_t)n * nb;
            t->y[(size_t)m * t->N + n] = columna(qx, dx, qw, dw, nb, t->q4);
        }
    }
    return NULL;
}

/* y (M, N) = x (M, K) @ W (K, N); qw is (N, K/32 blocks). Returns 0 on success. */
int gv_matmul(const float *x, int M, int K, const void *qw, const float *dw, int N,
              int q4, int hilos, float *y) {
    if (K % QK) return 1;
    const int nb = K / QK;
    int8_t *qx = malloc((size_t)M * K);
    float *dx = malloc((size_t)M * nb * sizeof(float));
    if (!qx || !dx) { free(qx); free(dx); return 2; }
    for (int m = 0; m < M; m++) cuantiza_fila(x + (size_t)m * K, K, qx + (size_t)m * K, dx + (size_t)m * nb);

    /* spawning threads costs tens of µs: only for large matrices.
       shortcut: new threads on every call; switch to a fixed pool, as in ggml, if profiling calls for it */
    if ((long)M * K * N < (1L << 20) || hilos < 2) hilos = 1;
    if (hilos > N) hilos = N;
    if (hilos > 16) hilos = 16;
    Trabajo t[16];
    pthread_t id[16];
    int vivo[16] = {0};
    for (int h = 0; h < hilos; h++) {
        t[h] = (Trabajo){qx, dx, qw, dw, y, M, K, N, N * h / hilos, N * (h + 1) / hilos, q4};
        if (h) vivo[h] = pthread_create(&id[h], NULL, trozo, &t[h]) == 0;
    }
    trozo(&t[0]);
    for (int h = 1; h < hilos; h++) {
        if (vivo[h]) pthread_join(id[h], NULL);
        else trozo(&t[h]);  /* thread creation failed: the main thread runs this chunk */
    }
    free(qx);
    free(dx);
    return 0;
}

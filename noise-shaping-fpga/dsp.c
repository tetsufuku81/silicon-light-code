/*
 * DSP3 speed-comparison baseline (C) -- noise shaping + CIC decimation.
 * Same integer kernels as the Python/numpy golden and the PL (VHDL), so the three
 * targets (PC x64 / Zynq PS ARM / Zynq PL) compute bit-identical results.
 *
 *   NS : w = x - e ; v = floor(w, 2^SHIFT) ; e = v - w        (no dither, no clip)
 *   CIC: NSTG integrators (uint32 wrap) -> decimate by R -> NSTG combs (M = 1)
 *
 * Build:  gcc -O2 -o dsp dsp.c -lm
 * Modes:
 *   ./dsp verify            read "N" then N ints on stdin; print NS out, "---CIC---", CIC out
 *   ./dsp bench N REPEAT     time sine/NS/CIC on an internal N-sample tone; print Msamples/s
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define IN_BITS 16
#define AMP     (1 << 14)   /* sine amplitude (headroom for the modulator) */
#define CYC1K   7           /* 7 cycles per 1000 samples */
#define SHIFT   12          /* NS quantizer step = 2^SHIFT */
#define R       16          /* CIC decimation ratio */
#define NSTG    3           /* CIC stages (M = 1) */

/* 1st-order noise shaping. out[] length n. */
static void ns_kernel(const int32_t *x, int32_t *out, size_t n)
{
    int64_t e = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t w = (int64_t)x[i] - e;
        int64_t v = (w >> SHIFT) << SHIFT;   /* arithmetic shift -> floor toward -inf */
        e = v - w;
        out[i] = (int32_t)v;
    }
}

/* CIC decimator. out[] length n/R. Integrators wrap at 32 bits like registers. */
static size_t cic_kernel(const int32_t *x, int32_t *out, size_t n)
{
    uint32_t acc[NSTG] = {0};
    uint32_t prev[NSTG] = {0};
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)x[i];
        for (int k = 0; k < NSTG; k++) { acc[k] += v; v = acc[k]; }
        if (i % R == (size_t)(R - 1)) {
            for (int k = 0; k < NSTG; k++) { uint32_t t = v - prev[k]; prev[k] = v; v = t; }
            out[m++] = (int32_t)v;           /* reinterpret uint32 as signed */
        }
    }
    return m;
}

static void sine_gen(int32_t *x, size_t n)
{
    double w = 2.0 * M_PI * CYC1K / 1000.0;
    for (size_t i = 0; i < n; i++)
        x[i] = (int32_t)llround(AMP * sin(w * (double)i));
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int do_verify(void)
{
    size_t n;
    if (scanf("%zu", &n) != 1) { fprintf(stderr, "bad N\n"); return 2; }
    int32_t *x  = malloc(n * sizeof(int32_t));
    int32_t *yn = malloc(n * sizeof(int32_t));
    int32_t *yc = malloc((n / R + 1) * sizeof(int32_t));
    if (!x || !yn || !yc) { fprintf(stderr, "oom\n"); return 2; }
    for (size_t i = 0; i < n; i++)
        if (scanf("%d", &x[i]) != 1) { fprintf(stderr, "short input\n"); return 2; }

    ns_kernel(x, yn, n);
    size_t m = cic_kernel(x, yc, n);

    for (size_t i = 0; i < n; i++) printf("%d\n", yn[i]);
    printf("---CIC---\n");
    for (size_t i = 0; i < m; i++) printf("%d\n", yc[i]);

    free(x); free(yn); free(yc);
    return 0;
}

static int do_bench(size_t n, int repeat)
{
    int32_t *x  = malloc(n * sizeof(int32_t));
    int32_t *yn = malloc(n * sizeof(int32_t));
    int32_t *yc = malloc((n / R + 1) * sizeof(int32_t));
    if (!x || !yn || !yc) { fprintf(stderr, "oom\n"); return 2; }

    double t_sine = 1e30, t_ns = 1e30, t_cic = 1e30, t0;
    volatile int32_t sink = 0;
    for (int r = 0; r < repeat; r++) {
        t0 = now_s(); sine_gen(x, n);          if (now_s() - t0 < t_sine) t_sine = now_s() - t0;
        t0 = now_s(); ns_kernel(x, yn, n);     if (now_s() - t0 < t_ns)   t_ns   = now_s() - t0;
        t0 = now_s(); cic_kernel(x, yc, n);    if (now_s() - t0 < t_cic)  t_cic  = now_s() - t0;
        sink += yn[n - 1] + yc[n / R - 1];     /* keep the optimizer honest */
    }

    printf("C (gcc), N=%zu, best of %d\n", n, repeat);
    printf("  %-20s %10.2f Msamples/s\n", "sine generation", n / t_sine / 1e6);
    printf("  %-20s %10.2f Msamples/s\n", "noise shaping",    n / t_ns   / 1e6);
    printf("  %-20s %10.2f Msamples/s\n", "CIC decimator",    n / t_cic  / 1e6);
    (void)sink;
    free(x); free(yn); free(yc);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "verify") == 0)
        return do_verify();
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        size_t n = (argc >= 3) ? strtoull(argv[2], NULL, 10) : 1000000;
        int repeat = (argc >= 4) ? atoi(argv[3]) : 7;
        return do_bench(n, repeat);
    }
    fprintf(stderr, "usage: %s verify | bench [N] [REPEAT]\n", argv[0]);
    return 1;
}

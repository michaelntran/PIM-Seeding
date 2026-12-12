/* Random-access (latency) roof of the CPU: T threads, each walking K independent pointer chains through one
 * large array (one Sattolo cycle, so every load is a dependent random DRAM access).
 *   K = 1:  pure latency, one miss in flight per thread (the shape of a hash probe -> list fetch chain)
 *   K > 1:  memory-level parallelism per thread; the K at which throughput stops rising is the core's miss limit
 * Prints CSV: threads,chains,accesses,seconds,ns_per_access,Maccess_per_s,GBps_64B  (GB/s counts 64 B per access,
 * the same unit as the roofline's DRAM bytes = DRAM-sourced L1D fills x 64 B).
 * Build: gcc -O2 -pthread mlp_chase.c -o mlp_chase
 * Run:   numactl --interleave=all ./mlp_chase <log2 elems> <threads,...> <chains,...> [accesses per thread]   */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

#define MAXK 32
static uint64_t *a, n;
static long steps;
static int K;
static pthread_barrier_t bar;

static uint64_t rng(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void *worker(void *arg)
{
	uint64_t s = 0x9E3779B97F4A7C15ULL * ((uint64_t)(long)arg + 1), x[MAXK], sink = 0;
	int c;
	for (c = 0; c < K; ++c) x[c] = rng(&s) % n;
	pthread_barrier_wait(&bar);
	for (long i = 0; i < steps / K; ++i)
		for (c = 0; c < K; ++c) x[c] = a[x[c]];
	for (c = 0; c < K; ++c) sink += x[c];
	return (void*)(uintptr_t)sink;
}

static int parse(const char *s, int *v) { int m = 0; char *d = strdup(s), *t = strtok(d, ","); while (t && m < 64) v[m++] = atoi(t), t = strtok(0, ","); free(d); return m; }

int main(int argc, char *argv[])
{
	if (argc < 4) { fprintf(stderr, "usage: mlp_chase <log2 elems> <threads,...> <chains,...> [accesses per thread]\n"); return 1; }
	int lg = atoi(argv[1]), T[64], C[64], nt = parse(argv[2], T), nc = parse(argv[3], C);
	steps = argc > 4 ? atol(argv[4]) : 20000000L;
	n = 1ULL << lg;
	a = (uint64_t*)malloc(n * sizeof(uint64_t));
	uint64_t i, j, s = 88172645463325252ULL;
	for (i = 0; i < n; ++i) a[i] = i;
	for (i = n - 1; i > 0; --i) { j = rng(&s) % i; uint64_t t = a[i]; a[i] = a[j]; a[j] = t; } /* Sattolo: one cycle */
	printf("threads,chains,accesses,seconds,ns_per_access,Maccess_per_s,GBps_64B\n");
	for (int ti = 0; ti < nt; ++ti) for (int ci = 0; ci < nc; ++ci) {
		int nth = T[ti]; K = C[ci] > MAXK ? MAXK : C[ci];
		pthread_t th[256];
		pthread_barrier_init(&bar, 0, nth + 1);
		for (long t = 0; t < nth; ++t) pthread_create(&th[t], 0, worker, (void*)t);
		pthread_barrier_wait(&bar);
		double t0 = now();
		for (int t = 0; t < nth; ++t) pthread_join(th[t], 0);
		double dt = now() - t0, acc = (double)nth * (steps / K) * K;
		pthread_barrier_destroy(&bar);
		printf("%d,%d,%.0f,%.4f,%.2f,%.1f,%.3f\n", nth, K, acc, dt, dt * 1e9 * nth / acc, acc / dt / 1e6, acc * 64 / dt / 1e9);
		fflush(stdout);
	}
	return 0;
}

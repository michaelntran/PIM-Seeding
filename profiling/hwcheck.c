/* Validate mm_prof HW counters on this CPU:
 *   stage 0: random pointer chase over a large array -> expect ~1 DRAM fill per load (latency-bound)
 *   stage 1: sequential read of the same array       -> expect ~1/8 L1D miss per 8B load, high BW
 * Build: gcc -O2 -I<minimap2 dir> hwcheck.c <minimap2 dir>/mm_prof.c -o hwcheck
 * Run:   MM_PROF=1 MM_PROF_HW=1 ./hwcheck [log2 n_elems]   */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "mm_prof.h"

int main(int argc, char *argv[])
{
	int lg = argc > 1? atoi(argv[1]) : 27; /* 2^27 * 8B = 1 GiB */
	uint64_t n = 1ULL << lg, i, j, x = 0, steps = 20000000, sum = 0;
	uint64_t *a = (uint64_t*)malloc(n * sizeof(uint64_t));
	mmp_ts_t s;
	for (i = 0; i < n; ++i) a[i] = i;
	for (i = n - 1; i > 0; --i) { /* Sattolo shuffle -> one big cycle */
		j = (uint64_t)((((unsigned __int128)rand() << 31 | rand()) % i));
		uint64_t t = a[i]; a[i] = a[j]; a[j] = t;
	}
	mmp_begin(&s);
	for (i = 0; i < steps; ++i) x = a[x];
	mmp_lap(MMP_LOOKUP, &s);               /* reported as seed_lookup */
	for (i = 0; i < n; ++i) sum += a[i];
	mmp_lap(MMP_CHAIN, &s);                /* reported as chain */
	mmp_lap(MMP_FRAG_TOTAL, &s);
	fprintf(stderr, "pointer-chase loads=%llu  seq loads=%llu (bytes=%llu)  [x=%llu sum=%llu]\n",
			(unsigned long long)steps, (unsigned long long)n, (unsigned long long)(n * 8), (unsigned long long)x, (unsigned long long)sum);
	return 0;
}

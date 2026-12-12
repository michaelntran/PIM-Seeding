// CMSC818J: export one or more DPUs' share of a minimap2 index plus the real-read minimizers routed to
// them, as input for the uPIMulator SEED benchmark (third_party/uPIMulator/.../benchmark/SEED).
//
// Partition (same as model/pim_model.py): index bucket i (low b=14 bits of the minimizer) -> DPU i % n_dpus.
// For each selected DPU, writes <outdir>/dpu<d>/:
//   meta.txt   "n_queries n_slots n_pos max_occ"
//   table.bin  n_slots x {u64 key, u64 val}; key = minimizer<<1 | singleton (empty = ~0), slot = ((u32)(minimizer>>14) * 0x9E3779B1) >> (32 - log2 slots),
//              linear probing, load factor <= 0.7; val = position (singleton) or (offset<<32 | count)
//   pos.bin    position lists of the DPU's multi-occurrence minimizers (u64, minimap2 format)
//   qry.bin    minimizers (mm128_t.x >> 8) of every read whose bucket the DPU owns, in read order
//   stats.txt  counts for cross-checking against minimap2-bkt (results/buckets_*) and the model
// Occurrence cutoff = minimap2's mid_occ for the preset (mm_mapopt_update), as in mm_seed_select's main filter.
//
// Build (cluster): gcc -O2 -I$MM -o export_dpu pim/export_dpu.c $MM/libminimap2.a -lz -lm -lpthread
// Usage: export_dpu <preset> <index.mmi> <outdir> <n_dpus> <dpu,dpu,...> <reads.fq> [reads2.fq]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/stat.h>
#include "minimap.h"
#include "mmpriv.h"
#include "bseq.h"
#include "khash.h"

// private to minimap2's index.c; must match it exactly (v2.28)
#define idx_hash(a) ((a)>>1)
#define idx_eq(a, b) ((a)>>1 == (b)>>1)
KHASH_INIT(idx, uint64_t, uint64_t, 1, idx_hash, idx_eq)
typedef khash_t(idx) idxhash_t;
typedef struct mm_idx_bucket_s {
	mm128_v a;
	int32_t n;
	uint64_t *p;
	void *h;
} mm_idx_bucket_t;

typedef struct { uint64_t *a; size_t n, m; } u64v;
static void push(u64v *v, uint64_t x) {
	if (v->n == v->m) { v->m = v->m ? v->m << 1 : 1024; v->a = (uint64_t*)realloc(v->a, v->m * 8); }
	v->a[v->n++] = x;
}

typedef struct {
	int d;
	u64v qry;
	uint64_t n_buckets, n_entries, n_single;
} dpu_t;

static void write_bin(const char *dir, const char *name, const void *p, size_t n) {
	char fn[4096]; snprintf(fn, sizeof fn, "%s/%s", dir, name);
	FILE *f = fopen(fn, "wb"); if (!f) { perror(fn); exit(1); }
	if (n && fwrite(p, 1, n, f) != n) { perror(fn); exit(1); }
	fclose(f);
}

int main(int argc, char *argv[]) {
	if (argc < 7) {
		fprintf(stderr, "Usage: export_dpu <preset> <index.mmi> <outdir> <n_dpus> <dpu,dpu,...> <reads.fq> [reads2.fq]\n");
		return 1;
	}
	const char *preset = argv[1], *fn_idx = argv[2], *outdir = argv[3];
	int n_dpus = atoi(argv[4]);
	mm_idxopt_t io; mm_mapopt_t mo;
	mm_set_opt(0, &io, &mo);
	if (mm_set_opt(preset, &io, &mo) < 0) { fprintf(stderr, "unknown preset %s\n", preset); return 1; }

	mm_idx_reader_t *r = mm_idx_reader_open(fn_idx, &io, 0);
	if (!r) { fprintf(stderr, "cannot open %s\n", fn_idx); return 1; }
	mm_idx_t *mi = mm_idx_reader_read(r, 8);
	mm_idx_reader_close(r);
	mm_mapopt_update(&mo, mi);
	if (mi->b != 14) { fprintf(stderr, "expected b=14 (DPU kernel hashes x>>14), got %d\n", mi->b); return 1; }
	uint32_t n_bkt = 1U << mi->b, mask = n_bkt - 1;
	fprintf(stderr, "[export] preset=%s k=%d w=%d b=%d mid_occ=%d max_max_occ=%d n_seq=%u\n",
	        preset, mi->k, mi->w, mi->b, mo.mid_occ, mo.max_max_occ, mi->n_seq);

	// selected DPUs
	int n_sel = 0; dpu_t *sel = (dpu_t*)calloc(64, sizeof(dpu_t));
	int *which = (int*)malloc(n_dpus * sizeof(int));
	for (int i = 0; i < n_dpus; i++) which[i] = -1;
	for (char *s = strtok(argv[5], ","); s && n_sel < 64; s = strtok(0, ",")) {
		int d = atoi(s);
		if (d < 0 || d >= n_dpus) { fprintf(stderr, "bad dpu %d\n", d); return 1; }
		sel[n_sel].d = d; which[d] = n_sel++;
	}

	// queries: sketch every read exactly as minimap2 does (mm_map_frag -> mm_sketch per segment)
	uint64_t total_lookups = 0, n_reads = 0;
	mm128_v mv = {0, 0, 0};
	for (int fi = 6; fi < argc; fi++) {
		mm_bseq_file_t *fp = mm_bseq_open(argv[fi]);
		if (!fp) { fprintf(stderr, "cannot open %s\n", argv[fi]); return 1; }
		int n;
		mm_bseq1_t *seqs;
		while ((seqs = mm_bseq_read(fp, 500000000, 0, &n)) != 0 && n > 0) {
			for (int i = 0; i < n; i++) {
				mv.n = 0;
				mm_sketch(0, seqs[i].seq, seqs[i].l_seq, mi->w, mi->k, 0, mi->flag & MM_I_HPC, &mv);
				total_lookups += mv.n; n_reads++;
				for (size_t j = 0; j < mv.n; j++) {
					uint64_t x = mv.a[j].x >> 8;
					int s = which[(x & mask) % n_dpus];
					if (s >= 0) push(&sel[s].qry, x);
				}
				free(seqs[i].seq); free(seqs[i].name); free(seqs[i].qual); free(seqs[i].comment);
			}
			free(seqs);
		}
		mm_bseq_close(fp);
	}
	fprintf(stderr, "[export] %lu reads, %lu minimizers total\n", (unsigned long)n_reads, (unsigned long)total_lookups);

	mkdir(outdir, 0755);
	for (int si = 0; si < n_sel; si++) {
		dpu_t *D = &sel[si];
		u64v pos = {0, 0, 0};
		// count entries to size the table
		uint64_t n_ent = 0;
		for (uint32_t bi = D->d; bi < n_bkt; bi += n_dpus) {
			idxhash_t *h = (idxhash_t*)mi->B[bi].h;
			D->n_buckets++;
			if (h) n_ent += kh_size(h);
		}
		uint64_t n_slots = 16;
		while (n_slots * 7 < n_ent * 10) n_slots <<= 1;
		int shift = 32 - __builtin_ctzll(n_slots);
#define SLOT(x) ((uint32_t)((uint32_t)((x) >> 14) * 0x9E3779B1u) >> shift)
		uint64_t *tbl = (uint64_t*)malloc(n_slots * 16);
		for (uint64_t i = 0; i < 2 * n_slots; i += 2) tbl[i] = ~0ULL, tbl[i + 1] = 0;
		for (uint32_t bi = D->d; bi < n_bkt; bi += n_dpus) {
			mm_idx_bucket_t *b = &mi->B[bi];
			idxhash_t *h = (idxhash_t*)b->h;
			if (!h) continue;
			for (khint_t k = 0; k < kh_end(h); k++) {
				if (!kh_exist(h, k)) continue;
				uint64_t key = kh_key(h, k), val = kh_val(h, k);
				uint64_t x = (key >> 1) << mi->b | bi;
				int single = key & 1;
				if (!single) {
					uint32_t cnt = (uint32_t)val; uint64_t off = val >> 32, noff = pos.n;
					for (uint32_t c = 0; c < cnt; c++) push(&pos, b->p[off + c]);
					val = noff << 32 | cnt;
				} else D->n_single++;
				uint64_t s = SLOT(x);
				while (tbl[2 * s] != ~0ULL) s = (s + 1) & (n_slots - 1);
				tbl[2 * s] = x << 1 | single; tbl[2 * s + 1] = val;
				D->n_entries++;
			}
		}
		// reference counts (same rule as the kernel)
		uint64_t found = 0, kept = 0, hits = 0, probes = 0;
		for (size_t q = 0; q < D->qry.n; q++) {
			uint64_t x = D->qry.a[q], s = SLOT(x), cnt = 0;
			for (;;) {
				probes++;
				if (tbl[2 * s] == ~0ULL) break;
				if ((tbl[2 * s] >> 1) == x) { cnt = (tbl[2 * s] & 1) ? 1 : (uint32_t)tbl[2 * s + 1]; break; }
				s = (s + 1) & (n_slots - 1);
			}
			if (cnt) found++;
			if (cnt && cnt <= (uint64_t)mo.mid_occ) kept++, hits += cnt;
		}
		char dir[4096]; snprintf(dir, sizeof dir, "%s/dpu%d", outdir, D->d);
		mkdir(dir, 0755);
		write_bin(dir, "table.bin", tbl, n_slots * 16);
		write_bin(dir, "pos.bin", pos.a, pos.n * 8);
		write_bin(dir, "qry.bin", D->qry.a, D->qry.n * 8);
		char fn[4096]; FILE *f;
		snprintf(fn, sizeof fn, "%s/meta.txt", dir); f = fopen(fn, "w");
		fprintf(f, "%lu %lu %lu %d\n", (unsigned long)D->qry.n, (unsigned long)n_slots, (unsigned long)pos.n, mo.mid_occ); fclose(f);
		uint64_t mram = n_slots * 16 + pos.n * 8 + D->qry.n * 8 + D->qry.n * 8 + hits * 8;
		snprintf(fn, sizeof fn, "%s/stats.txt", dir); f = fopen(fn, "w");
		fprintf(f, "preset\tdpu\tn_dpus\tbuckets\tentries\tsingletons\tslots\tload\tpositions\tqueries\tfound\tkept\thits\tprobes_per_lookup\tmid_occ\tmram_bytes\n");
		fprintf(f, "%s\t%d\t%d\t%lu\t%lu\t%lu\t%lu\t%.3f\t%lu\t%lu\t%lu\t%lu\t%lu\t%.3f\t%d\t%lu\n", preset, D->d, n_dpus,
		        (unsigned long)D->n_buckets, (unsigned long)D->n_entries, (unsigned long)D->n_single, (unsigned long)n_slots,
		        (double)D->n_entries / n_slots, (unsigned long)pos.n, (unsigned long)D->qry.n, (unsigned long)found,
		        (unsigned long)kept, (unsigned long)hits, D->qry.n ? (double)probes / D->qry.n : 0.0, mo.mid_occ, (unsigned long)mram);
		fclose(f);
		fprintf(stderr, "[export] dpu %d: %lu buckets, %lu entries, %lu positions, %lu queries, kept %lu, hits %lu, %.2f probes/lookup, MRAM %.1f MB\n",
		        D->d, (unsigned long)D->n_buckets, (unsigned long)D->n_entries, (unsigned long)pos.n, (unsigned long)D->qry.n,
		        (unsigned long)kept, (unsigned long)hits, D->qry.n ? (double)probes / D->qry.n : 0.0, mram / 1e6);
		free(tbl); free(pos.a);
	}
	return 0;
}

/*
 * c_driver.c — confidence-audit subprocess rows (bench-only).
 *
 * Drives ONE rival codec per binary, one-shot, in-process timing over
 * `iters` iterations, one TSV row per iteration. Used ONLY for the
 * zlib-container section, where gzippy's route is CLI-only: every arm in
 * that section — ours (the gzippy binary, driven per-iter by the suite
 * script) and every competitor (these drivers) — sits behind the same
 * fork/exec constant, so all rows there are comparable. Every other
 * section measures inside the shared-process harness
 * (examples/confidence_grid.rs) with no fork at all.
 *
 * Usage: c_driver <rival> <dec-zlib|enc-zlib> <level> <in> <iters> <out-cap>
 * Row:    rival\titer\tnanos\tin_len\tout_len
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static unsigned char *read_file(const char *path, size_t *len) {
	FILE *f = fopen(path, "rb");
	if (!f) { perror(path); exit(1); }
	fseek(f, 0, SEEK_END);
	long n = ftell(f);
	fseek(f, 0, SEEK_SET);
	unsigned char *buf = malloc((size_t)n);
	if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { perror("read"); exit(1); }
	fclose(f);
	*len = (size_t)n;
	return buf;
}

static void die(const char *m, long rc) { fprintf(stderr, "%s rc=%ld\n", m, rc); exit(1); }

#if defined(RIVAL_LIBDEFLATE)
#include "libdeflate.h"
static size_t run(const char *sec, int level, const unsigned char *in, size_t in_n,
                  unsigned char *out, size_t cap) {
	if (!strcmp(sec, "dec-zlib")) {
		struct libdeflate_decompressor *d = libdeflate_alloc_decompressor();
		size_t on = 0;
		enum libdeflate_result r = libdeflate_zlib_decompress(d, in, in_n, out, cap, &on);
		libdeflate_free_decompressor(d);
		if (r != LIBDEFLATE_SUCCESS) die("libdeflate_zlib_decompress", (long)r);
		return on;
	}
	struct libdeflate_compressor *c = libdeflate_alloc_compressor(level);
	size_t n = libdeflate_zlib_compress(c, in, in_n, out, cap);
	libdeflate_free_compressor(c);
	if (n == 0) die("libdeflate_zlib_compress", 0);
	return n;
}
#endif /* RIVAL_LIBDEFLATE */

#if defined(RIVAL_ZLIB)
#include "zlib.h"
/* zlib 1.3.1 from external/zlib (cc-built into libffi_anchor.a). */
static size_t run(const char *sec, int level, const unsigned char *in, size_t in_n,
                  unsigned char *out, size_t cap) {
	if (!strcmp(sec, "dec-zlib")) {
		unsigned long dlen = cap;
		int rc = uncompress2(out, &dlen, in, (unsigned long *)&in_n);
		if (rc != Z_OK) die("zlib uncompress2", rc);
		return dlen;
	}
	unsigned long dlen = cap;
	int rc = compress2(out, &dlen, in, in_n, level);
	if (rc != Z_OK) die("zlib compress2", rc);
	return dlen;
}
#endif /* RIVAL_ZLIB */

#if defined(RIVAL_ZLIBNG)
#include "zlib-ng.h"
/* zlib-ng, cc-built by libz-ng-sys (the same lib flate2 links production). */
static size_t run(const char *sec, int level, const unsigned char *in, size_t in_n,
                  unsigned char *out, size_t cap) {
	if (!strcmp(sec, "dec-zlib")) {
		size_t dlen = cap, slen = in_n;
		int rc = zng_uncompress2(out, &dlen, in, &slen);
		if (rc != Z_OK) die("zng_uncompress2", rc);
		return dlen;
	}
	size_t dlen = cap;
	int rc = zng_compress2(out, &dlen, in, in_n, level);
	if (rc != Z_OK) die("zng_compress2", rc);
	return dlen;
}
#endif /* RIVAL_ZLIBNG */

#if defined(RIVAL_MINIZ)
#define MINIZ_NO_ZLIB_COMPATIBLE_NAMES 1
#include "miniz.h"
static size_t run(const char *sec, int level, const unsigned char *in, size_t in_n,
                  unsigned char *out, size_t cap) {
	if (!strcmp(sec, "dec-zlib")) {
		size_t n = tinfl_decompress_mem_to_mem(out, cap, in, in_n,
		                                      TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_COMPUTE_ADLER32);
		if (n == (size_t)-1) die("tinfl zlib", (long)n);
		return n;
	}
	unsigned long dlen = cap;
	int rc = mz_compress2(out, &dlen, in, in_n, level);
	if (rc != 0) die("mz_compress2", rc);
	return (size_t)dlen;
}
#endif /* RIVAL_MINIZ */

#if defined(RIVAL_ISAL)
#include "igzip_lib.h"
static size_t run(const char *sec, int level, const unsigned char *in, size_t in_n,
                  unsigned char *out, size_t cap) {
	if (!strcmp(sec, "dec-zlib")) {
		struct inflate_state st;
		memset(&st, 0, sizeof(st));
		st.next_in = (unsigned char *)in;
		st.avail_in = (uint32_t)in_n;
		st.next_out = out;
		st.avail_out = (uint32_t)cap;
		st.crc_flag = ISAL_ZLIB;
		int rc = isal_inflate_stateless(&st);
		if (rc != ISAL_DECOMP_OK) die("isal_inflate_stateless", rc);
		return st.total_out;
	}
	struct isal_zstream st;
	memset(&st, 0, sizeof(st));
	isal_deflate_stateless_init(&st);
	st.level = (level > 3 ? 3 : level);
	st.gzip_flag = IGZIP_ZLIB;
	st.end_of_stream = 1;
	st.flush = NO_FLUSH;
	st.next_in = (unsigned char *)in;
	st.avail_in = (uint32_t)in_n;
	st.next_out = out;
	st.avail_out = (uint32_t)cap;
	st.level_buf = malloc(524288);
	st.level_buf_size = 524288;   /* ≥ isal's ISAL_DEF_LVL3_DEFAULT (348160): the
	                                 level-3 hash-map working set the public header
	                                 sizes via ISAL_DEF_LVL3_REQ; isal-rs allocates
	                                 the 348160 constant for its own wrapper. */
	int rc = isal_deflate_stateless(&st);
	if (rc != COMP_OK) die("isal_deflate_stateless", rc);
	return st.total_out;
}
#endif /* RIVAL_ISAL */

int main(int argc, char **argv) {
	if (argc != 6) {
		fprintf(stderr, "usage: c_driver(-<rival>) <dec-zlib|enc-zlib> <level> <in> <iters> <out-cap>\n");
		return 2;
	}
	/* rival = the binary basename's last hyphen suffix (kept for the
	   stderr line; the suite script's awk supplies the TSV prefix). */
	const char *self = argv[0];
	const char *rival = strrchr(self, '-');
	rival = rival ? rival + 1 : argv[0];
	const char *sec = argv[1];
	int level = atoi(argv[2]);
	int iters = atoi(argv[4]);
	size_t cap = (size_t)strtoull(argv[5], NULL, 10), in_n = 0;
	unsigned char *in = read_file(argv[3], &in_n);
	unsigned char *out = malloc(cap);
	for (int i = 0; i <= iters; i++) {
		double t0 = now_ns();
		size_t n = run(sec, level, in, in_n, out, cap);
		double dt = now_ns() - t0;
		if (i > 0)
			/* 4 fields; the suite script's awk prefixes rival/section/level */
			printf("%d\t%.0f\t%zu\t%zu\n", i, dt, in_n, n);
	}
	return 0;
}

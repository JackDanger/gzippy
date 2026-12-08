/*
 * ffi_anchor.c — per-SECTION C anchors for the `ffi-anchor` criterion grid.
 *
 * NOT production code: compiled only when the `ffi-anchor` cargo feature is on
 * (build.rs), linked only into benches/examples/tests that opt in.
 *
 * libdeflate's encoder sections (the hash-chain matchfinder, the ht
 * matchfinder, the per-block Huffman build + flush) are `static forceinline`
 * inside the library, so the public API can only time them all at once. This
 * translation unit `#include`s the vendored deflate_compress.c VERBATIM
 * (vendor/libdeflate, submodule pinned at v1.25) so those statics are callable,
 * and wraps each one in a driver whose loop shape is mirrored 1:1 by the Rust
 * driver in `anchor/mod.rs`. Both sides make the SAME calls with the SAME
 * arguments on the SAME buffers; the drivers return a decision checksum that
 * the gate tests require to be equal, so a timing row can never compare two
 * different amounts of work.
 *
 * Symbol hygiene: the exported libdeflate_* functions defined by the included
 * file are renamed with -D flags (build.rs) so they cannot collide with the
 * libdeflate-sys static library that the rest of the crate links.
 */
#include <stdlib.h>
#include <string.h>

#include "deflate_compress.c"

/* ---- utils.c replacements (renamed; utils.c is not compiled here) ------- */
malloc_func_t libdeflate_default_malloc_func = malloc;
free_func_t libdeflate_default_free_func = free;

void *
libdeflate_aligned_malloc(malloc_func_t malloc_func, size_t alignment,
			  size_t size)
{
	void *ptr = (*malloc_func)(sizeof(void *) + alignment - 1 + size);

	if (ptr) {
		void *orig_ptr = ptr;

		ptr = (void *)ALIGN((uintptr_t)ptr + sizeof(void *), alignment);
		((void **)ptr)[-1] = orig_ptr;
	}
	return ptr;
}

void
libdeflate_aligned_free(free_func_t free_func, void *ptr)
{
	(*free_func)(((void **)ptr)[-1]);
}

/* ---- section 1: hash-chain matchfinder walk ------------------------------ */
/*
 * The greedy shape of deflate_compress_greedy() with the block bookkeeping
 * (sequence store, split stats, flush) removed: longest_match at every
 * position, skip_bytes over an accepted match. min_len is fixed at 3 (the
 * DEFLATE floor) so both sides need no content heuristic.
 */
uint64_t
anchor_c_hc_walk(const u8 *in, size_t n, u32 depth, u32 nice)
{
	struct hc_matchfinder *mf = aligned_alloc(64, ALIGN(sizeof(*mf), 64));
	const u8 *in_next = in, *in_end = in + n, *in_cur_base = in;
	u32 max_len = DEFLATE_MAX_MATCH_LEN, nice_len = MIN(nice, max_len);
	u32 next_hashes[2] = {0, 0};
	uint64_t sum = 0;

	hc_matchfinder_init(mf);
	while (in_next < in_end) {
		u32 offset = 0, length;

		adjust_max_and_nice_len(&max_len, &nice_len, in_end - in_next);
		length = hc_matchfinder_longest_match(mf, &in_cur_base, in_next,
						      2, max_len, nice_len,
						      depth, next_hashes,
						      &offset);
		if (length >= 3) {
			sum += ((uint64_t)length << 32) + offset;
			hc_matchfinder_skip_bytes(mf, &in_cur_base, in_next + 1,
						  in_end, length - 1,
						  next_hashes);
			in_next += length;
		} else {
			sum += 1;
			in_next++;
		}
	}
	free(mf);
	return sum;
}

/* ---- section 2: hash-chain TABLE FILL (insert-only) ---------------------- */
/*
 * hc_matchfinder_skip_bytes over the whole buffer in DEFLATE_MAX_MATCH_LEN
 * steps: pure hash3/hash4/next_tab insertion with no chain walk. Returns a
 * checksum of the final table state (hash3|hash4|next, same layout in Rust).
 */
uint64_t
anchor_c_hc_fill(const u8 *in, size_t n)
{
	struct hc_matchfinder *mf = aligned_alloc(64, ALIGN(sizeof(*mf), 64));
	const u8 *in_next = in, *in_end = in + n, *in_cur_base = in;
	u32 next_hashes[2] = {0, 0};
	const mf_pos_t *t = (const mf_pos_t *)mf;
	uint64_t sum = 0;
	size_t i;

	hc_matchfinder_init(mf);
	while ((size_t)(in_end - in_next) > DEFLATE_MAX_MATCH_LEN + 5) {
		hc_matchfinder_skip_bytes(mf, &in_cur_base, in_next, in_end,
					  DEFLATE_MAX_MATCH_LEN, next_hashes);
		in_next += DEFLATE_MAX_MATCH_LEN;
	}
	for (i = 0; i < sizeof(*mf) / sizeof(mf_pos_t); i++)
		sum = sum * 31 + (u16)t[i];
	free(mf);
	return sum;
}

/* ---- section 3: ht matchfinder walk (the L1 "fastest" table) ------------- */
/* deflate_compress_fastest()'s loop with the block bookkeeping removed. */
uint64_t
anchor_c_ht_walk(const u8 *in, size_t n, u32 nice)
{
	struct ht_matchfinder *mf = aligned_alloc(64, ALIGN(sizeof(*mf), 64));
	const u8 *in_next = in, *in_end = in + n, *in_cur_base = in;
	u32 max_len = DEFLATE_MAX_MATCH_LEN, nice_len = MIN(nice, max_len);
	u32 next_hash = 0;
	uint64_t sum = 0;

	ht_matchfinder_init(mf);
	while (in_next < in_end) {
		u32 offset = 0, length;
		size_t remaining = in_end - in_next;

		if (remaining < DEFLATE_MAX_MATCH_LEN) {
			max_len = remaining;
			if (max_len < HT_MATCHFINDER_REQUIRED_NBYTES) {
				sum += max_len;
				break;
			}
			nice_len = MIN(nice_len, max_len);
		}
		length = ht_matchfinder_longest_match(mf, &in_cur_base, in_next,
						      max_len, nice_len,
						      &next_hash, &offset);
		if (length) {
			sum += ((uint64_t)length << 32) + offset;
			ht_matchfinder_skip_bytes(mf, &in_cur_base, in_next + 1,
						  in_end, length - 1,
						  &next_hash);
			in_next += length;
		} else {
			sum += 1;
			in_next++;
		}
	}
	free(mf);
	return sum;
}

/* ---- section 4: the EMIT loop (Huffman build + deflate_flush_block) ------ */
/*
 * Replays a fixed block plan (built ONCE by the Rust side's parse, identical
 * for both arms) through deflate_finish_block(): EOB count, Huffman code
 * construction, block-type choice, precode/header and the sequence-writing
 * loop. No parsing happens inside the timed region.
 */
struct anchor_block {
	u32 begin;
	u32 len;
	const struct deflate_sequence *seqs; /* terminated by a length-0 seq */
	const u32 *litlen_freqs;             /* DEFLATE_NUM_LITLEN_SYMS, no EOB */
	const u32 *offset_freqs;             /* DEFLATE_NUM_OFFSET_SYMS */
	u32 is_final;
};

void *
anchor_c_compressor_new(int level)
{
	return libdeflate_alloc_compressor(level);
}

void
anchor_c_compressor_free(void *c)
{
	libdeflate_free_compressor(c);
}

size_t
anchor_c_emit_replay(void *cp, const u8 *in, const struct anchor_block *blocks,
		     size_t nblocks, u8 *out, size_t cap)
{
	struct libdeflate_compressor *c = cp;
	struct deflate_output_bitstream os;
	size_t i;

	os.bitbuf = 0;
	os.bitcount = 0;
	os.next = out;
	os.end = out + cap;
	os.overflow = false;
	for (i = 0; i < nblocks; i++) {
		const struct anchor_block *b = &blocks[i];

		memcpy(c->freqs.litlen, b->litlen_freqs,
		       sizeof(c->freqs.litlen));
		memcpy(c->freqs.offset, b->offset_freqs,
		       sizeof(c->freqs.offset));
		deflate_finish_block(c, &os, in + b->begin, b->len, b->seqs,
				     b->is_final);
	}
	if (os.overflow)
		return 0;
	if (os.bitcount != 0) /* same tail as libdeflate_deflate_compress */
		*os.next++ = (u8)os.bitbuf;
	return os.next - out;
}

uint32_t anchor_c_sizeof_sequence(void) { return sizeof(struct deflate_sequence); }

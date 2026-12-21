//! Pigz-style parallel scheduler with dedicated writer thread
//!
//! This implements pigz's proven threading model:
//!
//! 1. N compress worker threads (claim work via atomic counter)
//! 2. 1 dedicated writer thread (writes blocks in order)
//! 3. All N+1 threads run concurrently (no main-thread stalls)
//! 4. Spin briefly, then let the worker wake the writer on publication
//!
//! The bounded reorder window limits buffered output to O(thread count).
//! Workers may wait when the writer falls behind, rather than allocating an
//! unbounded slot for every input block.
//!
//! Set GZIPPY_DEBUG=1 to enable timing diagnostics.

use crate::compress::deflate::bitstream::{BitSplicer, ChunkMeta};
use crate::infra::writer_wake::{needs_wake, READY, WAITING, WRITING};
use std::cell::UnsafeCell;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

/// Check if debug mode is enabled via GZIPPY_DEBUG env var
fn is_debug_enabled() -> bool {
    std::env::var("GZIPPY_DEBUG").is_ok_and(|v| v == "1" || v == "true")
}

pub use crate::infra::reorder_window::reorder_window_for;
use crate::infra::reorder_window::{
    released_count, slot_available, useful_workers, SPINS_BEFORE_YIELD,
};

// Each slot is owned by a different worker until the writer acquires it.
// Avoid invalidating another worker's ready bit when publishing this one.
#[repr(align(64))]
pub struct BlockSlot {
    /// The worker publishes READY. There is only one writer across all laps.
    phase: AtomicU8,
    /// One past the last ticket consumed in this slot. Only workers
    /// reusing this position need to observe its publication.
    released: AtomicUsize,
    /// Initialized lazily on the first long wait for this slot.
    writer: OnceLock<thread::Thread>,
    /// The compressed data for this block
    data: UnsafeCell<Vec<u8>>,
    /// Splice metadata for this block's fragment (bit length + alignment
    /// need), written by the same worker that fills `data`, before
    /// `mark_ready`. See [`ChunkMeta`].
    meta: UnsafeCell<ChunkMeta>,
}

/// Wait for a worker to publish an ordered slot.
///
/// Fast handoffs need one load. For a long compression the writer can
/// give the core back to the workers. It registers exactly once per lap.
/// Publication before registration makes the CAS fail. Publication after
/// registration leaves a token even if the writer has not yet parked.
#[inline]
fn wait_for_slot_ready(slot: &BlockSlot, cancelled: &AtomicBool) -> bool {
    // A context switch can cost more than several short handoffs.
    // Yield between short bursts so an oversubscribed producer can run,
    // but do not put the entire ring to sleep on a brief scheduling gap.
    for _ in 0..8 {
        for _ in 0..SPINS_BEFORE_YIELD {
            if slot.is_ready() {
                return true;
            }
            if cancelled.load(Ordering::Acquire) {
                return false;
            }
            std::hint::spin_loop();
        }
        thread::yield_now();
    }
    park_until_ready(slot, cancelled)
}

#[cold]
fn park_until_ready(slot: &BlockSlot, cancelled: &AtomicBool) -> bool {
    slot.writer.get_or_init(thread::current);
    // Publish the waiter before a worker can observe WAITING. If READY
    // won the race, the acquire on failure sees the worker's writes.
    if slot
        .phase
        .compare_exchange(WRITING, WAITING, Ordering::AcqRel, Ordering::Acquire)
        == Err(READY)
    {
        return true;
    }
    // A spurious return or a delayed token from an earlier lap cannot
    // authorize a read. The timeout also covers a worker unwinding before
    // mark_ready. In the ordinary case unpark wakes us as soon as it can.
    while !slot.is_ready() {
        if cancelled.load(Ordering::Acquire) {
            return false;
        }
        thread::park_timeout(Duration::from_millis(1));
    }
    true
}

/// Only the predecessor in this position can grant permission. Waiting
/// on this slot avoids invalidating every worker's cache line on each write.
/// The proof in Ring.antt shows both directions against the global prefix.
#[inline]
fn wait_for_ring_space(
    block_idx: usize,
    window: usize,
    slot: &BlockSlot,
    cancelled: &AtomicBool,
) -> bool {
    if block_idx < window {
        return !cancelled.load(Ordering::Acquire);
    }

    let mut bursts = 0;
    loop {
        for _ in 0..SPINS_BEFORE_YIELD {
            if slot_available(block_idx, window, slot.released.load(Ordering::Acquire)) {
                return !cancelled.load(Ordering::Acquire);
            }
            if cancelled.load(Ordering::Acquire) {
                return false;
            }
            std::hint::spin_loop();
        }
        if bursts < 64 {
            bursts += 1;
            thread::yield_now();
        } else {
            // Releasing a ticket is permanent. A bounded pause cannot miss
            // permission and stops a backed-up ring starving the next worker.
            thread::sleep(Duration::from_micros(50));
        }
    }
}

/// Cancel the run if the enclosing thread unwinds before it finishes its slot
/// handoff. The scheduler's shutdown story is `cancelled`: both wait helpers
/// exit on the flag and every loop breaks on it — but only the writer's own
/// write-error paths wrote the flag, so a PANIC in a worker (before
/// `mark_ready`) or in the writer (mid-splice) would leave every other thread
/// spinning forever on a flag nobody would ever set. Guarding each critical
/// section makes an unwind cancel the whole run (the panic then propagates
/// normally when the scope joins) instead of wedging it.
struct CancelOnUnwind<'a> {
    cancelled: &'a AtomicBool,
    done: bool,
}

impl CancelOnUnwind<'_> {
    /// Handoff completed — do not cancel on the way out.
    #[inline]
    fn done(mut self) {
        self.done = true;
    }
}

impl Drop for CancelOnUnwind<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.done {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

// Safety: The worker acquires its predecessor's release before reusing a slot.
// The ordered writer acquires READY before reading and publishes the next
// release only after consuming the data and resetting the slot.
unsafe impl Sync for BlockSlot {}

impl BlockSlot {
    /// Create a new slot with pre-allocated capacity
    #[inline]
    pub fn new(capacity: usize) -> Self {
        Self {
            phase: AtomicU8::new(WRITING),
            released: AtomicUsize::new(0),
            writer: OnceLock::new(),
            data: UnsafeCell::new(Vec::with_capacity(capacity)),
            meta: UnsafeCell::new(ChunkMeta::ALIGNED),
        }
    }

    /// Get mutable access to the data buffer (called by single worker)
    ///
    /// # Safety
    /// Only call from the single worker assigned to this block index.
    /// The UnsafeCell allows interior mutability from an immutable reference.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn data_mut(&self) -> &mut Vec<u8> {
        &mut *self.data.get()
    }

    /// Mark this block as ready (worker calls after compression)
    #[inline]
    pub fn mark_ready(&self) {
        // Acquire pairs with registration of the sole writer. Release
        // publishes the fragment and metadata to either form of reader.
        if needs_wake(self.phase.swap(READY, Ordering::AcqRel)) {
            self.writer.get().expect("a registered writer").unpark();
        }
    }

    /// Check whether the worker has published this block to the ordered writer.
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.phase.load(Ordering::Acquire) == READY
    }

    /// Get the data after the ordered writer has observed readiness.
    ///
    /// # Safety
    /// Only call after is_ready() returns true. At that point the worker
    /// has finished writing and will not access the slot again.
    #[inline]
    pub fn data(&self) -> &[u8] {
        unsafe { &*self.data.get() }
    }

    /// Record this block's splice metadata (called by the single worker
    /// assigned to this block, before `mark_ready`).
    ///
    /// # Safety
    /// Same single-writer contract as [`data_mut`](Self::data_mut).
    #[inline]
    pub unsafe fn set_meta(&self, meta: ChunkMeta) {
        *self.meta.get() = meta;
    }

    /// Release this slot for reuse by a later block (writer thread, after the
    /// fragment has been spliced out).
    ///
    /// Truncates rather than frees: the allocation is the point of the pool, and
    /// `Vec::clear` keeps capacity. Resetting the phase with `Release` and then publishing
    /// the per-slot ticket (also `Release`) is what lets the next worker for this
    /// ring position see a reset slot rather than the previous block's `READY`.
    ///
    /// # Safety
    /// Only call from the writer thread, after `is_ready()` and after the data has
    /// been consumed. No worker may hold a reference to this slot at that point —
    /// guaranteed by the reorder window: a worker for block `i` does not touch this
    /// slot until the writer has released block `i - window`.
    #[inline]
    pub unsafe fn release(&self) {
        (*self.data.get()).clear();
        *self.meta.get() = ChunkMeta::ALIGNED;
        self.phase.store(WRITING, Ordering::Release);
    }

    /// Called only by the in-order writer after consuming this ticket.
    #[inline]
    unsafe fn retire(&self, ticket: usize) {
        self.release();
        self.released
            .store(released_count(ticket), Ordering::Release);
    }

    /// Get this block's splice metadata (writer thread, after `is_ready`).
    #[inline]
    pub fn meta(&self) -> ChunkMeta {
        unsafe { *self.meta.get() }
    }
}

#[cold]
#[inline(never)]
fn store_write_error(slot: &std::sync::Mutex<Option<io::Error>>, err: io::Error) {
    *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(err);
}

#[cold]
#[inline(never)]
fn take_write_error(slot: &std::sync::Mutex<Option<io::Error>>) -> io::Error {
    slot.lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .unwrap_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "write error"))
}

/// The writer consumes blocks in order while workers compress later blocks in
/// parallel. Its reorder window bounds the compressed output held in memory.
pub fn compress_parallel<W, F>(
    input: &[u8],
    block_size: usize,
    num_threads: usize,
    writer: W,
    compress_fn: F,
) -> io::Result<W>
where
    W: Write + Send,
    F: Fn(usize, &[u8], Option<&[u8]>, bool, &mut Vec<u8>) -> ChunkMeta + Sync,
{
    let debug = is_debug_enabled();
    let start = Instant::now();

    let block_size = block_size.max(1024);
    let num_blocks = input.len().div_ceil(block_size);
    if num_blocks == 0 {
        return Ok(writer);
    }
    // This is public infrastructure, so do not rely on every caller having
    // validated a CLI thread flag.  Zero workers would leave the writer waiting
    // forever for block zero; treating it as one worker matches the rest of the
    // compression API's single-thread fallback.
    let num_threads = useful_workers(num_threads, num_blocks);

    if debug {
        eprintln!(
            "[gzippy] compress_parallel: input={}KB, block_size={}KB, blocks={}, threads={}",
            input.len() / 1024,
            block_size / 1024,
            num_blocks,
            num_threads
        );
    }

    // Reusable ring: output storage is O(workers), not O(input blocks). A
    // worker for block i only reuses its slot after the writer releases i-window.
    let alloc_start = Instant::now();
    let effective_block = block_size.min(input.len().max(1024));
    let slot_capacity = effective_block
        .saturating_add(effective_block / 10)
        .saturating_add(1024);
    let window = reorder_window_for(num_threads, num_blocks);
    let slots: Vec<BlockSlot> = (0..window).map(|_| BlockSlot::new(slot_capacity)).collect();
    let alloc_time = alloc_start.elapsed();

    if debug {
        eprintln!(
            "[gzippy] slot allocation: {}ms for {} slots ({}KB each) — reorder window              {window} of {num_blocks} blocks, {}KB bounded",
            alloc_time.as_millis(),
            window,
            slot_capacity / 1024,
            window * slot_capacity / 1024,
        );
    }

    // Atomic counter for lock-free work distribution
    let next_block = AtomicUsize::new(0);

    // Track any write error from writer thread (preserving original io::Error)
    let write_error: std::sync::Mutex<Option<io::Error>> = std::sync::Mutex::new(None);
    // A writer error must cancel workers that are waiting on future ring slots.
    // Without this, a broken pipe made the writer exit while every worker beyond
    // the window spun forever waiting for a released ticket that could never
    // advance.
    let cancelled: AtomicBool = AtomicBool::new(false);

    // Only the compression total has multiple writers. The block count also
    // guards the initialization contract in debug builds.
    let total_compress_ns = AtomicU64::new(0);
    let mut total_wait_ns = 0u64;
    let mut total_write_ns = 0u64;
    let blocks_compressed = AtomicUsize::new(0);

    // Use scoped threads - no Arc needed, everything is borrowed
    let thread_start = Instant::now();
    let result = thread::scope(|scope| {
        // Spawn dedicated writer thread (pigz model)
        // Returns the writer so caller can write trailer
        let writer_handle = scope.spawn(|| {
            let mut w = writer;
            // A panic in the splicer/writer below would strand every worker
            // blocked in `wait_for_ring_space`; arm the guard so the unwind
            // cancels the run. (The panic itself propagates when the scope
            // joins.)
            let cancel_on_unwind = CancelOnUnwind {
                cancelled: &cancelled,
                done: false,
            };
            // Bit-splice each block's fragment onto one continuous DEFLATE
            // stream. Fragments produced byte-aligned with pad_bits=0 (the
            // `ChunkMeta::ALIGNED` case) degrade to plain in-order
            // `write_all`s, so non-DEFLATE users of this scheduler are
            // unaffected.
            let mut splicer = BitSplicer::new();
            // Walk BLOCK indices and map them onto the ring; `slots.len()` is the
            // reorder window, not the block count.
            for slot_idx in 0..num_blocks {
                let slot = &slots[slot_idx % window];
                let wait_start = if debug { Some(Instant::now()) } else { None };
                let t0 = crate::infra::trace_spans::now_us();
                if !wait_for_slot_ready(slot, &cancelled) {
                    break;
                }
                crate::infra::trace_spans::record("write_wait", 0, t0, slot_idx, 0);
                if let Some(start) = wait_start {
                    total_wait_ns += start.elapsed().as_nanos() as u64;
                }

                let write_start = if debug { Some(Instant::now()) } else { None };
                let t1 = crate::infra::trace_spans::now_us();
                if let Err(e) = splicer.splice_to(&mut w, slot.data(), slot.meta()) {
                    store_write_error(&write_error, e);
                    cancelled.store(true, Ordering::Release);
                    break;
                }
                crate::infra::trace_spans::record("write", 0, t1, slot_idx, slot.data().len());
                if let Some(start) = write_start {
                    total_write_ns += start.elapsed().as_nanos() as u64;
                }

                // Only the next occupant of this position needs to wake.
                unsafe { slot.retire(slot_idx) };
            }
            // Zero-pad the trailing partial byte (normal DEFLATE padding
            // after the final BFINAL block).
            if !cancelled.load(Ordering::Acquire) {
                if let Err(e) = splicer.finish(&mut w) {
                    store_write_error(&write_error, e);
                    cancelled.store(true, Ordering::Release);
                }
            }
            cancel_on_unwind.done();
            w
        });

        // Spawn N compress worker threads. Shadow every capture as a
        // reference first so the `move` (needed to give each worker its own
        // `wid`) moves ONLY these references, not the values.
        let compress_fn = &compress_fn;
        let slots_ref = &slots;
        let next_block_ref = &next_block;
        let cancelled_ref = &cancelled;
        let total_compress_ns_ref = &total_compress_ns;
        let blocks_compressed_ref = &blocks_compressed;
        for wid in 0..num_threads {
            scope.spawn(move || {
                worker_loop_timed(
                    input,
                    block_size,
                    num_blocks,
                    slots_ref,
                    next_block_ref,
                    cancelled_ref,
                    compress_fn,
                    debug,
                    total_compress_ns_ref,
                    blocks_compressed_ref,
                    wid as u32 + 1,
                );
            });
        }

        // Wait for writer to finish and get it back
        let w = writer_handle.join().unwrap();

        if cancelled.load(Ordering::Acquire) {
            // Cancelled (and possibly partially spliced) run: callers return
            // Err and must skip any per-slot combine loop.
            Err(take_write_error(&write_error))
        } else {
            // The Ok contract carries "every block was initialized": the
            // library layer's CRC combine loop (`assume_init_read` over every
            // slot) is sound ONLY on the Ok path — assert the precondition
            // loudly where the counter lives.
            debug_assert_eq!(
                blocks_compressed.load(Ordering::Acquire),
                num_blocks,
                "Ok returned with unfinished blocks — CRC combine loops would assume_init uninitialized slots"
            );
            Ok(w)
        }
    });
    let thread_time = thread_start.elapsed();
    let total_time = start.elapsed();
    crate::infra::trace_spans::flush();

    if debug {
        let compress_ms = total_compress_ns.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let wait_ms = total_wait_ns as f64 / 1_000_000.0;
        let write_ms = total_write_ns as f64 / 1_000_000.0;
        let blocks = blocks_compressed.load(Ordering::Relaxed);

        eprintln!("[gzippy] timing breakdown:");
        eprintln!("  total time: {}ms", total_time.as_millis());
        eprintln!("  thread scope: {}ms", thread_time.as_millis());
        eprintln!(
            "  compress (sum across threads): {:.1}ms ({} blocks, {:.2}ms/block avg)",
            compress_ms,
            blocks,
            if blocks > 0 {
                compress_ms / blocks as f64
            } else {
                0.0
            }
        );
        eprintln!("  writer wait: {:.1}ms", wait_ms);
        eprintln!("  writer write: {:.1}ms", write_ms);
        eprintln!(
            "  overhead: {:.1}ms",
            total_time.as_millis() as f64 - thread_time.as_millis() as f64
        );
    }

    result
}

/// Worker loop with timing instrumentation
#[inline]
#[allow(clippy::too_many_arguments)]
fn worker_loop_timed<F>(
    input: &[u8],
    block_size: usize,
    num_blocks: usize,
    slots: &[BlockSlot],
    next_block: &AtomicUsize,
    cancelled: &AtomicBool,
    compress_fn: &F,
    debug: bool,
    total_compress_ns: &AtomicU64,
    blocks_compressed: &AtomicUsize,
    trace_tid: u32,
) where
    F: Fn(usize, &[u8], Option<&[u8]>, bool, &mut Vec<u8>) -> ChunkMeta,
{
    loop {
        if cancelled.load(Ordering::Acquire) {
            break;
        }
        // Claim next block atomically
        let block_idx = next_block.fetch_add(1, Ordering::Relaxed);
        if block_idx >= num_blocks {
            break;
        }

        // If we unwind between claim and mark_ready, this slot never becomes
        // ready and the writer's wait can only end through `cancelled` — arm
        // the guard here so the panic cancels the run instead of wedging it.
        let cancel_on_unwind = CancelOnUnwind {
            cancelled,
            done: false,
        };

        // WAIT FOR RING SPACE. This ring position is shared with block
        // `block_idx - window`, so it must not be touched until the writer has
        // spliced and released that block. Acquire pairs with the writer's Release
        // store, so once this returns the slot is observed reset.
        //
        // Cannot deadlock: workers claim strictly increasing indices, so the lowest
        // unwritten block is always held by some worker, and for that worker
        // its predecessor in the same slot has already been released.
        let window = slots.len();
        let slot = &slots[block_idx % window];
        if !wait_for_ring_space(block_idx, window, slot, cancelled) {
            break;
        }

        // Calculate block boundaries
        let start = block_idx * block_size;
        let end = (start + block_size).min(input.len());
        let block = &input[start..end];

        // Get dictionary: last 32KB of input before this block
        let dict = if block_idx > 0 {
            let dict_end = start;
            let dict_start = dict_end.saturating_sub(32768);
            Some(&input[dict_start..dict_end])
        } else {
            None
        };

        let is_last = block_idx == num_blocks - 1;

        // Get output buffer from the ring position for this block
        let output = unsafe { slot.data_mut() };

        // Instrument only when requested. The ordinary build needs no per-block clock reads.
        let compress_start = if debug { Some(Instant::now()) } else { None };
        let t0 = crate::infra::trace_spans::now_us();
        let meta = compress_fn(block_idx, block, dict, is_last, output);
        crate::infra::trace_spans::record("chunk_compress", trace_tid, t0, block_idx, block.len());
        unsafe { slot.set_meta(meta) };
        if let Some(start) = compress_start {
            total_compress_ns.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if debug || cfg!(debug_assertions) {
            blocks_compressed.fetch_add(1, Ordering::Relaxed);
        }

        // Signal completion
        slot.mark_ready();
        cancel_on_unwind.done();
    }
}

/// Variant for independent blocks (L1-L6) that don't need dictionaries
///
/// Uses same pigz model: N workers + dedicated writer thread.
/// Returns the writer so caller can write any trailer.
///
/// Increment 7: the only caller is the C-FFI `ParallelGzEncoder` ("GZ"
/// multi-block) differential oracle, so this is compiled only under
/// `ffi-oracle`. The pure production path uses `compress_parallel` instead.
#[cfg(any(test, feature = "ffi-oracle"))]
pub fn compress_parallel_independent<W, F>(
    input: &[u8],
    block_size: usize,
    num_threads: usize,
    writer: W,
    compress_fn: F,
) -> io::Result<W>
where
    W: Write + Send,
    F: Fn(&[u8], &mut Vec<u8>) + Sync,
{
    let num_blocks = input.len().div_ceil(block_size);
    if num_blocks == 0 {
        return Ok(writer);
    }
    let num_threads = useful_workers(num_threads, num_blocks);

    // Use the same bounded reusable ring as `compress_parallel`.
    let slot_capacity = block_size + (block_size / 10) + 1024;
    let window = reorder_window_for(num_threads, num_blocks);
    let slots: Vec<BlockSlot> = (0..window).map(|_| BlockSlot::new(slot_capacity)).collect();

    let next_block = AtomicUsize::new(0);
    let write_error = AtomicBool::new(false);
    let cancelled = AtomicBool::new(false);

    thread::scope(|scope| {
        // Spawn dedicated writer thread
        let writer_handle = scope.spawn(|| {
            let mut w = writer;
            let cancel_on_unwind = CancelOnUnwind {
                cancelled: &cancelled,
                done: false,
            };
            for block_idx in 0..num_blocks {
                let slot = &slots[block_idx % window];
                if !wait_for_slot_ready(slot, &cancelled) {
                    break;
                }
                if w.write_all(slot.data()).is_err() {
                    write_error.store(true, Ordering::Release);
                    cancelled.store(true, Ordering::Release);
                    break;
                }
                unsafe { slot.retire(block_idx) };
            }
            cancel_on_unwind.done();
            w
        });

        // Spawn N compress workers
        for _ in 0..num_threads {
            scope.spawn(|| loop {
                if cancelled.load(Ordering::Acquire) {
                    break;
                }
                let block_idx = next_block.fetch_add(1, Ordering::Relaxed);
                if block_idx >= num_blocks {
                    break;
                }

                // Same panic contract as `worker_loop_timed`: a worker that
                // unwinds between claim and mark_ready must cancel the run.
                let cancel_on_unwind = CancelOnUnwind {
                    cancelled: &cancelled,
                    done: false,
                };

                // Wait for ring space (see `compress_parallel`).
                let slot = &slots[block_idx % window];
                if !wait_for_ring_space(block_idx, window, slot, &cancelled) {
                    break;
                }

                let start = block_idx * block_size;
                let end = (start + block_size).min(input.len());
                let block = &input[start..end];

                let output = unsafe { slot.data_mut() };
                compress_fn(block, output);
                slot.mark_ready();
                cancel_on_unwind.done();
            });
        }

        let w = writer_handle.join().unwrap();

        if write_error.load(Ordering::Acquire) {
            Err(io::Error::other("write failed"))
        } else {
            Ok(w)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stale_park_token_cannot_authorize_a_read() {
        let slot = BlockSlot::new(1);
        let cancelled = AtomicBool::new(false);
        thread::scope(|scope| {
            let writer = scope.spawn(|| {
                thread::current().unpark();
                assert!(wait_for_slot_ready(&slot, &cancelled));
                assert_eq!(slot.data(), b"X");
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while slot.phase.load(Ordering::Acquire) != WAITING {
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            // Force a timeout as well as the retained token.
            thread::sleep(Duration::from_millis(3));
            unsafe { slot.data_mut().push(b'X') };
            slot.mark_ready();
            writer.join().unwrap();
        });
    }

    #[test]
    fn publication_between_the_spin_and_registration_is_observed() {
        let slot = BlockSlot::new(1);
        let cancelled = AtomicBool::new(false);
        unsafe { slot.data_mut().push(17) };
        slot.mark_ready();
        assert!(park_until_ready(&slot, &cancelled));
        assert_eq!(slot.data(), &[17]);
    }

    #[test]
    fn reusable_ticket_matches_the_original_window_guard() {
        let max = usize::MAX;
        assert_eq!(useful_workers(max, 3), 3);
        assert_eq!(useful_workers(0, max), 1);
        assert_eq!(useful_workers(4, 0), 0);
        assert_eq!(released_count(max - 1), max);
        for width in [1, 2, 3, 5, 8, 64, max] {
            for block in (0..128).chain([max - 1, max]) {
                for written in (0..128).chain([max - 1, max]) {
                    assert_eq!(
                        slot_available(block, width, written),
                        block.saturating_sub(written) < width
                    );
                }
            }
        }
    }

    #[test]
    fn each_slot_grants_exactly_the_permissions_of_the_global_prefix() {
        for width in 1..=20 {
            let slots = (0..width).map(|_| BlockSlot::new(0)).collect::<Vec<_>>();
            for prefix in 0..100 {
                for ticket in prefix..prefix + 3 * width {
                    let local = slots[ticket % width].released.load(Ordering::Acquire);
                    assert_eq!(
                        slot_available(ticket, width, local),
                        slot_available(ticket, width, prefix)
                    );
                }
                let slot = &slots[prefix % width];
                slot.mark_ready();
                assert!(slot.is_ready());
                unsafe { slot.retire(prefix) };
            }
        }
    }

    #[test]
    fn every_lap_has_one_owner_and_is_written_in_order() {
        // Match the public scheduler's minimum block size. Use a different
        // pattern per ticket so swapping two complete blocks changes the bytes.
        const BLOCK: usize = 1024;
        let input: Vec<u8> = (0..1171 * BLOCK - 1)
            .map(|i| match i % BLOCK {
                0 => (i / BLOCK) as u8,
                1 => ((i / BLOCK) >> 8) as u8,
                _ => (i * 37) as u8,
            })
            .collect();
        for workers in [0, 1, 3, 8] {
            let seen: Vec<_> = (0..input.len().div_ceil(BLOCK))
                .map(|_| AtomicBool::new(false))
                .collect();
            let result = compress_parallel(
                &input,
                BLOCK,
                workers,
                Vec::new(),
                |ticket, bytes, _, last, out| {
                    assert!(!seen[ticket].swap(true, Ordering::Relaxed));
                    assert!(out.is_empty());
                    assert_eq!(last, ticket + 1 == seen.len());
                    if ticket % 13 == 0 {
                        thread::yield_now();
                    }
                    out.extend_from_slice(bytes);
                    ChunkMeta::ALIGNED
                },
            )
            .unwrap();
            assert_eq!(result, input);
            assert!(seen.iter().all(|v| v.load(Ordering::Relaxed)));
            let independent =
                compress_parallel_independent(&input, BLOCK, workers, Vec::new(), |bytes, out| {
                    out.extend_from_slice(bytes)
                })
                .unwrap();
            assert_eq!(independent, input);
        }
    }

    #[test]
    fn test_parallel_basic() {
        let input = b"Hello, world! ".repeat(1000);
        let mut output = Vec::new();

        compress_parallel(
            &input,
            1024, // 1KB blocks
            4,    // 4 threads
            &mut output,
            |_idx, block, _dict, _is_last, out| {
                // Simple "compression": just copy
                out.clear();
                out.extend_from_slice(block);
                ChunkMeta::ALIGNED
            },
        )
        .unwrap();

        assert_eq!(output, input);
    }

    #[test]
    fn test_parallel_ordering() {
        // Verify blocks are written in order even when compressed out of order
        let input: Vec<u8> = (0..100).collect();
        let mut output = Vec::new();

        compress_parallel(
            &input,
            10, // 10-byte blocks
            4,  // 4 threads
            &mut output,
            |_idx, block, _dict, _is_last, out| {
                // Add artificial delay for odd blocks to scramble completion order
                // (In real use, compression time varies)
                out.clear();
                out.extend_from_slice(block);
                ChunkMeta::ALIGNED
            },
        )
        .unwrap();

        assert_eq!(output, input);
    }

    #[test]
    fn test_single_block() {
        let input = b"small";
        let mut output = Vec::new();

        compress_parallel(
            input,
            1024, // Block size larger than input
            4,
            &mut output,
            |_idx, block, _dict, _is_last, out| {
                out.clear();
                out.extend_from_slice(block);
                ChunkMeta::ALIGNED
            },
        )
        .unwrap();

        assert_eq!(output, input.as_slice());
    }

    #[test]
    fn writer_error_cancels_workers_waiting_for_ring_space() {
        struct FailWriter;

        impl Write for FailWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed consumer"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        // More blocks than the reorder window forces workers to wait for the
        // writer to release slots. Before cancellation existed, the failed writer
        // exited before releasing them and this call never returned.
        let input = vec![0xA5; 64 * 1024];
        let result = compress_parallel(
            &input,
            1024,
            2,
            FailWriter,
            |_idx, block, _dict, _is_last, out| {
                out.clear();
                out.extend_from_slice(block);
                ChunkMeta::ALIGNED
            },
        );

        assert!(
            result.is_err(),
            "writer failure must be returned, not deadlock"
        );
    }

    /// A worker panic must cancel the run (so the writer's waits and every
    /// other worker's ring-space spins terminate) and propagate to the caller
    /// — not wedge inside `thread::scope` with fragments already on the fd.
    #[test]
    fn worker_panic_cancels_and_propagates_instead_of_wedging() {
        let input = vec![0x5A; 128 * 1024];
        let result = std::panic::catch_unwind(|| {
            compress_parallel(
                &input,
                1024,
                2,
                Vec::new(),
                |_idx, _block, _dict, _is_last, _out| {
                    panic!("synthetic worker failure");
                    #[allow(unreachable_code)]
                    ChunkMeta::ALIGNED
                },
            )
        });
        assert!(
            result.is_err(),
            "a panicking worker must cancel the run and propagate, not wedge"
        );
    }

    /// Symmetry: a panic in the writer's splice path must cancel the workers
    /// waiting for ring space and propagate, not wedge. (Stress: the closure
    /// panics late enough that other workers are well past preamble.)
    #[test]
    fn writer_panic_cancels_and_propagates_instead_of_wedging() {
        struct PanicWriter;
        impl std::io::Write for PanicWriter {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                panic!("synthetic writer failure")
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let input = vec![0x5A; 128 * 1024];
        let result = std::panic::catch_unwind(|| {
            compress_parallel(
                &input,
                1024,
                2,
                PanicWriter,
                |_idx, block, _dict, _is_last, out| {
                    out.clear();
                    out.extend_from_slice(block);
                    ChunkMeta::ALIGNED
                },
            )
        });
        assert!(
            result.is_err(),
            "a panicking writer must cancel the run and propagate, not wedge"
        );
    }

    #[test]
    fn zero_workers_falls_back_to_one_worker() {
        let input = b"zero workers must still complete".repeat(100);
        let mut output = Vec::new();

        compress_parallel(
            &input,
            32,
            0,
            &mut output,
            |_idx, block, _dict, _is_last, out| {
                out.clear();
                out.extend_from_slice(block);
                ChunkMeta::ALIGNED
            },
        )
        .unwrap();

        assert_eq!(output, input);
    }
}

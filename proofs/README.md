# Checking gzippy’s scheduling decisions

A worker needs to know when it can reuse **its own slot**. In an ordered
ring, the writer’s release of the previous ticket in that slot is enough.
Workers can stop polling one shared progress counter. The same rule works
after any number of laps, even if the writer stalls.

## Replay the schedules

Cargo compiles the shared Rust helpers through `#[path]`. Only the
[Danger CLI](https://github.com/JackDanger/danger) reads the five models.
From gzippy’s root, run

```sh
danger test --explorer local
```

The 39 expected results include variants with deliberately removed checks.
To see why the decoder rechecks a generation while holding the mutex, run

```sh
danger check --explorer local --module completion --variant skip_recheck
```

This command exits with status 1 and prints a schedule. A worker can
publish its result just before the consumer registers. With the recheck
removed, the consumer sleeps through that completion. The model omits
the timeout so a missed notification is visible as a deadlock.

## Check the proofs

With [Danger](https://github.com/JackDanger/danger) checked out beside
gzippy, run `proofs/check.sh`. It finds `danger/rattle/antt`, uses its
release binary if present, and otherwise builds the matching checker with
Cargo. The checker verifies 57 declarations in a temporary project with
the proof cache disabled. Building gzippy itself needs no proof tools.

For a checkout elsewhere, set `ANTT_HOME` to the absolute path of its
`rattle/antt` directory. Set `ANTT` to select a specific checker executable.

## What the proofs cover

* [Ring](src/Ring.antt) proves for an arbitrary positive window that
  distinct tickets mapping to the same slot are at least one window apart.
  The guard in [ring.dg](../src/infra/ring.dg) admits a ticket only after
  all older occupants are in the published prefix. Induction on the
  writer's steps shows the same progress observations for a release store
  of `ticket + 1` as for incrementing the prefix, including cancellation.
  A second induction follows one slot. Updating it only on releases to
  that slot grants exactly the same reuse permissions as the global prefix,
  including after any number of laps. Stalls and cancellation leave the
  already released prefix unchanged. The proof also checks the worker cap
  and the bound on the increment.
* [Parking](src/Parking.antt) proves that a slot becomes readable exactly
  when its publisher finishes, for arbitrary registration attempts, delayed
  notifications, spurious wakeups and timeouts before reset. The atomic
  exchange either wakes the registered writer or precedes a registration
  that sees an already ready slot. The [wake model](../src/infra/writer_wake.dg)
  removes the timeout so that a missed notification cannot go unnoticed.
* [Queue](src/Queue.antt) proves that a pop from a sequence of priority
  buckets gives the same wait decision as a separate nonempty scan. It
  preserves FIFO order within priorities and the full suffix of pending jobs
  after arbitrarily many pops. The queue mutex serializes these operations.
* [Completion](src/Completion.antt) considers both orders of registering a
  wait and publishing a new generation under one mutex. An earlier
  publication prevents registration against a stale snapshot. If registration
  wins, a publisher sees a positive sleeper count. Skipping a notification
  when the count is zero cannot strand a registered consumer.
* [Handoff](src/Handoff.antt) proves that a presence test at the decode
  start agrees with cloning a lookup there and discarding the handle.
  The partition seed may differ from the decode start.

## Connecting the arguments to running code

The [compressor](../src/infra/scheduler.rs) and [decoder](../src/decompress/parallel/thread_pool.rs)
use the same scheduling helpers as the bounded models. Run `cargo test --lib`
for the native tests.

The proofs assume unique block claims, a single in-order writer, ordered
priority buckets, atomic unlock-and-park, retained unpark tokens, and fewer
than a full counter cycle of completions between a snapshot and a recheck.
Workers publish readiness after writing a slot. The writer acquires
readiness before reading the payload and resets the slot before publishing
its completed ticket. The next worker acquires that ticket before reuse.

The models explore bounded, sequentially consistent schedules. Compiler
lowering, weak memory, I/O and codec correctness are outside these proofs.

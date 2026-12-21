# Scheduling arguments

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

The ordinary Cargo build and the five .dg models import the same decision
functions. Run `danger test` to exercise the bounded schedules, including
injected failures, and `cargo test --lib` for the native tests. Changing a
helper changes what both the checker and the production build execute.

The proofs formalize the listed transitions. They assume unique block
claims, a single in-order writer, ordered priority buckets, atomic
unlock-and-park, retained thread unpark tokens, and fewer than a full counter cycle of completions between
an observation and a recheck. The release store of a ready slot follows the
worker's last write. The writer acquires readiness before reading the
payload and resets it before publishing the slot’s completed ticket.
Reusing workers acquire that ticket. The bounded models use sequential consistency. These
arguments do not verify compiler lowering, weak memory, I/O or the codec.

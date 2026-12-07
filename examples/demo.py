"""Fast offline demonstration for sender-lifecycle-guard.

Proves four guarantees with zero network calls and zero external dependencies:
1. Lock-at-approval pin-first routing prevents UI-vs-dispatch sender drift across domain aliases.
2. Atomic departed-sender freeze halts active enrollments, approvals, pre-generation jobs, and
   scheduled dispatches under a deterministic 64-bit blake2b bounded advisory lock.
3. Mid-flight inventory mutation rejects stale transition previews via closed SHA-256 hashes.
4. Capacity-checked reassignment executes atomically, deducts target capacity, and rearms jobs.
"""

from __future__ import annotations

from sender_lifecycle_guard.cli import main


def run() -> int:
    return main(["demo"])


if __name__ == "__main__":
    raise SystemExit(run())

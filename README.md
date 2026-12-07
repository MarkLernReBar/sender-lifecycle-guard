# sender-lifecycle-guard

**Multi-rep outbound systems drift between the sender shown in approvals and the sender used at dispatch, misclassify PostgreSQL lock contention as permanent rep departure, and commit stale reassignments after inventory mutates.**
`sender-lifecycle-guard` locks proposal senders at approval under one shared routing contract, serializes departed-sender freezes on deterministic 64-bit `blake2b` PostgreSQL advisory locks with two-statement `lock_timeout` save and restore, and revalidates closed SHA-256 inventory hashes before committing atomic stops or capacity-checked reassignments using only the Python 3.11+ standard library.

[![CI](https://github.com/MarkLernReBar/sender-lifecycle-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/sender-lifecycle-guard/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests: 64 passed](https://img.shields.io/badge/tests-64%20passed-brightgreen)
![Deps: stdlib only](https://img.shields.io/badge/deps-stdlib%20only-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Why standard approaches break

Separate display, filter, and dispatch lookups drift after approval, naive lock timeouts leak across outer transactions, and unhashed reassignment plans overwrite work that changed mid-flight.

| Failure mode | What naive setups do | What sender-lifecycle-guard guarantees mechanically |
| --- | --- | --- |
| UI shows Rep A while dispatch sends as Rep B | Read the live enrollment override during dispatch and use a separate serializer cascade for approval filters, so post-approval enrollment changes or alias domains silently switch senders. | `resolve_display_sender`, `resolve_dispatch_sender`, `filter_by_effective_sender`, and `build_effective_sender_sql_predicate` share one precedence contract (`reviewer_pick > frozen resolved pin > enrollment cascade > optional sequence owner`) with bidirectional `DomainAliasMap` equivalence. |
| Lock contention misreported as permanent departure or leaking timeouts | Catch broad database errors alongside departure errors, or combine `current_setting('lock_timeout')` and `set_config` in one `SELECT` whose target-list evaluation order PostgreSQL does not guarantee. | `acquire_postgres_advisory_lock` emits two separate SQL statements to save and set `lock_timeout`, restores it only on the success path, translates strictly SQLSTATE `55P03` to retryable `SenderLockUnavailableError` (not a subclass of `SenderDepartedFreezeError`), and leaves `57014` statement timeouts untouched. |
| In-flight sends race against rep offboarding | Flip a status flag without serializing against active dispatch or approval writes, so pending jobs and scheduled sends still fire after the rep leaves. | `freeze_departed_sender` and `sender_effect_guard` rendezvous on the same `blake2b(digest_size=8, person=b"sender-v1")` keys, atomically freeze active enrollments, pending approvals, pre-generation jobs, and scheduled dispatches, and seal four closed SHA-256 hashes. |
| Stale reassignment previews and rep capacity overflow | Preview affected records in one request and mutate whatever exists minutes later without checking inventory drift or remaining rep capacity. | `preview_transition` seals `request_hash`, `inventory_hash`, `policy_hash`, `lane_hash`, and `cleanup_hash` read-only, and `execute_transition` recomputes live inventory, enrollment snapshots, and `Decimal` target capacities inside an atomic transaction and rolls back on any drift or overflow. |

## Verify in 30 seconds

Install the package, run all 64 behavioral tests, and run the offline demo with zero API keys and zero network calls.

```bash
pip install -e ".[dev]"
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 examples/demo.py
```

Output captured from running `PYTHONPATH=src python3 examples/demo.py`:

```text
== 1. Pin-first routing prevents UI-vs-dispatch drift ==
   ui=rep-a@mail.acme.example dispatch=rep-a@mail.acme.example source=resolved parity=True

== 2. Atomic departed-sender freeze under bounded advisory lock ==
   lock_keys=(897450887, -1487444405) frozen(enrollments=2, approvals=2, pregen=2, dispatches=2)
   inventory_hash=7ace38c56b47aa01... policy_hash=44b774f7bb5bd15b... lane_hash=2319f76edee61263... cleanup_hash=c52f601023bbb429...

== 3. Stale-preview rejection on mid-flight inventory mutation ==
   rejected reason_code=stale_transition_inventory

== 4. Hash-revalidated capacity-checked reassignment execution ==
   status=confirmed reassigned=3 rearmed_jobs=3 remaining_target_capacity=0.50

ALL CHECKS PASSED in 1.44 ms (zero network, stdlib only).
```

## Architecture and core mechanics

Every sender identity lookup, departure freeze, and reassignment crosses four decoupled modules.

```mermaid
flowchart LR
  P["Proposal + Enrollment"] --> R["routing.py (pin-first + DomainAliasMap + SQL parity)"]
  R --> L["advisory_lock.py (blake2b sender-v1 + 2-stmt lock_timeout)"]
  L --> F["freeze.py (atomic freeze + 4 SHA-256 hashes)"]
  F --> T1["transition.py preview_transition (read-only + capacity check)"]
  T1 --> T2["transition.py execute_transition (hash revalidate + atomic commit)"]
```

### 1. Pin-first routing and SQL parity (`routing.py`)

Locking the resolved sender onto a proposal at approval prevents later enrollment updates from changing who sends the message.

```python
from dataclasses import replace
from sender_lifecycle_guard import (
	DomainAliasMap,
	EnrollmentRecord,
	ProposalRecord,
	ProposalStatus,
	SenderMode,
	approve_and_pin_proposal,
	resolve_dispatch_sender,
	resolve_display_sender,
)

aliases = DomainAliasMap({"acme.example": "mail.acme.example"})
enrollment = EnrollmentRecord(
	enrollment_id="enr-001",
	organization_id="org-acme",
	sender_mode=SenderMode.PIN_FIRST,
	sender_email_override="rep-a@acme.example",
	sender_name_override="Rep A",
)
approved = approve_and_pin_proposal(
	ProposalRecord(proposal_id="prop-001", enrollment_id="enr-001", status=ProposalStatus.PENDING),
	enrollment,
	alias_map=aliases,
)

drifted = replace(enrollment, sender_email_override="rep-b@acme.example")
assert resolve_display_sender(approved, drifted, alias_map=aliases) == resolve_dispatch_sender(
	approved, drifted, alias_map=aliases
)
```

`pin_sender_if_unset` fills only blank fields and never overwrites an existing `reviewer_pick` pin. `build_effective_sender_sql_predicate` emits parameterized SQL for PostgreSQL (`%s`) or SQLite (`?`) that matches `filter_by_effective_sender` row for row.

### 2. Bounded PostgreSQL advisory locking (`advisory_lock.py`)

`derive_advisory_lock_keys` hashes `"{organization_id}:{normalized_sender_email}"` with `hashlib.blake2b(..., digest_size=8, person=b"sender-v1")` and splits the digest into two signed 32-bit integers for `pg_advisory_xact_lock(int4, int4)`.

`acquire_postgres_advisory_lock` requires an open transaction and executes four ordered steps when `bounded=True`:

1. Read the caller's existing `lock_timeout` with `SELECT current_setting('lock_timeout')`.
2. Install the clamped budget (100 ms floor, 25,000 ms ceiling, 5,000 ms default) with `SELECT set_config('lock_timeout', %s, true)` in a second statement.
3. Acquire `SELECT pg_advisory_xact_lock(%s, %s)` and translate only SQLSTATE `55P03` into retryable `SenderLockUnavailableError`.
4. Restore the saved `lock_timeout` on the success path only so outer savepoints do not inherit the short wait budget and aborted transactions never receive a follow-up query.

`SenderLockUnavailableError` inherits from `RuntimeError` and never from `SenderDepartedFreezeError`. Callers catching `SenderDepartedFreezeError` never absorb transient lock contention as a permanent departure, and SQLSTATE `57014` (`statement_timeout`) keeps its own exception class.

`InMemoryAdvisoryLock` implements `AdvisoryLockPort` over the same `blake2b` key space with same-thread re-entrancy and real cross-thread bounded contention for offline tests.

### 3. Atomic departed-sender freeze (`freeze.py`)

`freeze_departed_sender` acquires the per-sender advisory lock and atomically halts four work classes inside one transaction:

- Active enrollments move to `paused` with `frozen_reason="sender_departed"`.
- Pending approvals move to `frozen`.
- Queued and running pre-generation jobs move to `frozen`.
- Scheduled dispatches move to `frozen`.

External provider tasks stay read-only as evidence. The freeze seals a closed 9-field inventory schema (`CLOSED_INVENTORY_FIELDS`) and emits four deterministic SHA-256 digests (`inventory_hash`, `policy_hash`, `lane_hash`, `cleanup_hash`). `cleanup_fingerprint` excludes ephemeral `digest` and `roster_observed_at` timestamps so read timestamps never trigger false drift.

Live effects wrap mutations in `sender_effect_guard` (or `lock_and_ensure_sender_not_frozen` inside an open transaction), which takes the same advisory lock and raises `SenderDepartedFreezeError` if a freeze exists.

### 4. Two-phase transition preview and execution (`transition.py`)

`preview_transition` is operationally read-only. It verifies a durable freeze exists, requires a `dry_run` cleanup receipt, validates closed `ALLOCATION_FIELDS` through `normalize_allocations`, checks `Decimal` target capacities, and seals `request_hash`, `inventory_hash`, `policy_hash`, `lane_hash`, and `cleanup_hash` under `(organization_id, idempotency_key)`.

`execute_transition` acquires the advisory lock and rechecks every invariant inside one atomic transaction:

1. Matches `expected_request_hash` against the stored preview and returns `replayed=True` if already confirmed.
2. Recomputes the live work inventory hash and checks every enrollment's status, effective sender, `current_step_id`, and `refill_lane_id`, and rejects any mid-flight change with `stale_transition_inventory`.
3. Re-verifies replacement sender freeze status, live `Decimal` capacity limits, and optional `role_recheck`, `inventory_recheck`, `policy_recheck`, `lane_recheck`, and `cleanup_recheck` callbacks.
4. Rejects superseded future proposals, withdraws approvals, cancels pre-generation jobs and scheduled dispatches, and either stops enrollments (`stop`) or reassigns them, deducts capacity, and rearms replacement pre-generation jobs (`reassign` or `distribute`).

Any validation or callback failure rolls back every store mutation atomically.

### 5. CLI usage (`cli.py`)

The `sender-lifecycle-guard` command exposes three subcommands:

```bash
sender-lifecycle-guard route \
	--enrollment-sender rep-b@acme.example \
	--pinned-email rep-a@acme.example \
	--pinned-source reviewer_pick \
	--status pending \
	--alias acme.example=mail.acme.example \
	--filter-sender rep-a@mail.acme.example \
	--json

sender-lifecycle-guard preview-freeze --strategy reassign --capacity 5.00 --json
sender-lifecycle-guard demo
```

## Repository layout

```text
src/sender_lifecycle_guard/
  routing.py        pin-first sender routing, DomainAliasMap, and SQL filter predicate builder
  advisory_lock.py  blake2b(person=b"sender-v1") keys, 2-stmt lock_timeout protocol, and lock ports
  freeze.py         atomic departed-sender freeze, closed inventory schema, and effect guards
  transition.py     normalize_allocations, preview_transition, and hash-revalidated execute_transition
  cli.py            sender-lifecycle-guard CLI (route, preview-freeze, demo)
examples/
  demo.py           offline end-to-end demo running in under 5 ms
tests/              64 behavioral tests including live SQLite SQL parity and threaded lock contention
```

## Development

Run lint, strict type checking, tests, the offline demo, and a wheel build locally.

```bash
ruff check src tests examples
mypy src --ignore-missing-imports
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 examples/demo.py
pip wheel --no-deps --no-build-isolation -w dist .
```

The package ships `py.typed` (PEP 561) with zero runtime dependencies.

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

This repository belongs to **Layer 6. Fleet operations, durable kernels, billing, and economics** in Mark Lerner's open-source [Proof-Carrying Agents portfolio](https://github.com/MarkLernReBar). Every repository replaces prompt guesswork with a mechanical check you can verify offline.

| Repository | Mechanical guarantee |
| --- | --- |
| [deepfleet](https://github.com/MarkLernReBar/deepfleet) | Self-hostable mission control for LangChain Deep Agents with Python worker and code eject |
| [antigravity-plugin-openrouter](https://github.com/MarkLernReBar/antigravity-plugin-openrouter) | Native multi-model OpenRouter subagents and live CoT/cost MCP App telemetry |
| **sender-lifecycle-guard** (this repo) | Pin-first multi-rep sender identity routing and advisory-locked departed-sender freeze and atomic reassignment engine |
| [pg-stripe-credit-guard](https://github.com/MarkLernReBar/pg-stripe-credit-guard) | Monotonic Stripe webhook watermarks, subscription tombstones, and atomic PostgreSQL credit deduction guards in TypeScript and SQL |
| [agent-motion-runtime](https://github.com/MarkLernReBar/agent-motion-runtime) | Motion-routed LangGraph middleware, prose-first gate, and algebraic capability gates |
| [durable-agent-kernel](https://github.com/MarkLernReBar/durable-agent-kernel) | Crash-resumable batch kernel with fencing tokens, canary circuit breakers, and redaction |
| [agent-bandit-policy](https://github.com/MarkLernReBar/agent-bandit-policy) | Stdlib contextual-bandit step selection, early-stop guardrails, and SQLite audit logs |
| [bb-change-gate](https://github.com/MarkLernReBar/bb-change-gate) | Zero-LLM flock SHA-256 cron change gate skipping idle wakes at $0 |
| [survive-cap](https://github.com/MarkLernReBar/survive-cap) | Pure-Python Kaplan-Meier survival curves preventing 2.4x multi-step queue overbooking |

Explore all 6 layers and the complete 50-repository architecture map on the [MarkLernReBar profile](https://github.com/MarkLernReBar).
<!-- PORTFOLIO_STACK_END -->

## License

MIT License. Copyright (c) 2026 Mark Lerner. See [LICENSE](LICENSE).

"""Deterministic 64-bit blake2b advisory locking with bounded Postgres wait.

Key invariants:
- Lock keys derive from ``blake2b(digest_size=8, person=b"sender-v1")`` over
  ``"{organization_id}:{normalized_sender_email}"``, split into two signed
  32-bit integers for ``pg_advisory_xact_lock(int4, int4)``.
- Bounded waits execute TWO separate SQL statements to capture and override
  ``lock_timeout`` because PostgreSQL does not guarantee evaluation order
  within a single ``SELECT`` target list.
- Restoring ``lock_timeout`` runs ONLY on the success path (never in a
  ``finally`` after ``55P03`` aborts the transaction).
- ``SenderLockUnavailableError`` (retryable SQLSTATE ``55P03``) is deliberately
  NOT a subclass of ``SenderDepartedFreezeError`` (permanent refusal), and
  SQLSTATE ``57014`` (``query_canceled`` / ``statement_timeout``) is never
  folded into lock contention.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from sender_lifecycle_guard.routing import normalize_email

ADVISORY_LOCK_PERSON: bytes = b"sender-v1"
LOCK_NOT_AVAILABLE_SQLSTATE: str = "55P03"
QUERY_CANCELED_SQLSTATE: str = "57014"

DEFAULT_LOCK_TIMEOUT_MS: int = 5_000
MIN_LOCK_TIMEOUT_MS: int = 100
MAX_LOCK_TIMEOUT_MS: int = 25_000

SENDER_DEPARTED_REASON: str = "sender_departed"
SENDER_LOCK_UNAVAILABLE_REASON: str = "sender_lock_unavailable"


class SenderDepartedFreezeError(RuntimeError):
    """Permanent refusal raised when work targets a frozen departed sender."""

    reason_code: str = SENDER_DEPARTED_REASON
    retryable: bool = False


class SenderLockUnavailableError(RuntimeError):
    """Retryable contention raised when ``lock_timeout`` (``55P03``) expires.

    Deliberately NOT a subclass of :class:`SenderDepartedFreezeError` so
    callers catching permanent departed-sender refusals never absorb transient
    lock contention and misreport it as a permanent departure.
    """

    reason_code: str = SENDER_LOCK_UNAVAILABLE_REASON
    retryable: bool = True
    sqlstate: str = LOCK_NOT_AVAILABLE_SQLSTATE


@dataclass(frozen=True)
class SqlStatement:
    """Single parameterized SQL statement issued to a database cursor."""

    sql: str
    params: tuple[Any, ...] = ()


class PostgresCursorProtocol(Protocol):
    """Minimal DB-API cursor interface required for Postgres advisory locking."""

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> Any: ...

    def fetchone(self) -> Sequence[Any] | None: ...


class AdvisoryLockPort(Protocol):
    """Port for per-(organization, sender) transaction-scoped advisory locks."""

    def acquire(
        self,
        *,
        organization_id: str,
        sender_email: str,
        bounded: bool = True,
        timeout_ms: int | None = None,
    ) -> AbstractContextManager[tuple[int, int]]: ...


def clamp_lock_timeout_ms(
    configured: int | str | None,
    *,
    default_ms: int = DEFAULT_LOCK_TIMEOUT_MS,
) -> int:
    """Clamp a configured lock timeout in milliseconds to ``[100, 25000]``."""

    if configured is None:
        raw = default_ms
    else:
        try:
            raw = int(configured)
        except (TypeError, ValueError):
            raw = default_ms
    return max(MIN_LOCK_TIMEOUT_MS, min(raw, MAX_LOCK_TIMEOUT_MS))


def derive_advisory_lock_keys(
    *,
    organization_id: str,
    sender_email: str,
) -> tuple[int, int]:
    """Derive deterministic signed 32-bit PostgreSQL advisory lock keys."""

    org = str(organization_id or "").strip()
    normalized = normalize_email(sender_email)
    if not org or not normalized:
        raise ValueError("organization_id and valid sender_email are required")
    digest = hashlib.blake2b(
        f"{org}:{normalized}".encode(),
        digest_size=8,
        person=ADVISORY_LOCK_PERSON,
    ).digest()
    return (
        int.from_bytes(digest[:4], byteorder="big", signed=True),
        int.from_bytes(digest[4:], byteorder="big", signed=True),
    )


def extract_sqlstate(exc: BaseException) -> str | None:
    """Walk an exception chain to extract PostgreSQL SQLSTATE if present."""

    seen: set[int] = set()
    candidate: BaseException | None = exc
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        for attribute in ("sqlstate", "pgcode"):
            code = getattr(candidate, attribute, None)
            if code:
                return str(code)
        candidate = getattr(candidate, "__cause__", None)
    return None


def is_lock_not_available_error(exc: BaseException) -> bool:
    """Return True strictly for SQLSTATE ``55P03`` (never ``57014``)."""

    seen: set[int] = set()
    candidate: BaseException | None = exc
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        for attribute in ("sqlstate", "pgcode"):
            code = getattr(candidate, attribute, None)
            if code and str(code) == LOCK_NOT_AVAILABLE_SQLSTATE:
                return True
        candidate = getattr(candidate, "__cause__", None)
    return False


def build_begin_bounded_wait_statements(timeout_ms: int) -> tuple[SqlStatement, SqlStatement]:
    """Return the two ordered statements that save and set ``lock_timeout``.

    Two statements are mandatory: PostgreSQL does not guarantee evaluation
    order inside a single target list, so reading ``current_setting`` and
    calling ``set_config`` in one ``SELECT`` can observe the new budget and
    leak it into the remainder of the outer transaction.
    """

    clamped = clamp_lock_timeout_ms(timeout_ms)
    return (
        SqlStatement("SELECT current_setting('lock_timeout')", ()),
        SqlStatement("SELECT set_config('lock_timeout', %s, true)", (str(clamped),)),
    )


def build_advisory_xact_lock_statement(key_one: int, key_two: int) -> SqlStatement:
    """Return the transaction-scoped PostgreSQL advisory lock statement."""

    return SqlStatement("SELECT pg_advisory_xact_lock(%s, %s)", (key_one, key_two))


def build_restore_lock_timeout_statement(previous: str) -> SqlStatement | None:
    """Return the restore statement for a previously saved ``lock_timeout``."""

    if not previous:
        return None
    return SqlStatement("SELECT set_config('lock_timeout', %s, true)", (previous,))


def acquire_postgres_advisory_lock(
    cursor: PostgresCursorProtocol,
    *,
    organization_id: str,
    sender_email: str,
    in_transaction: bool,
    bounded: bool = True,
    timeout_ms: int = DEFAULT_LOCK_TIMEOUT_MS,
) -> tuple[int, int]:
    """Acquire ``pg_advisory_xact_lock`` on an open PostgreSQL transaction.

    Raises ``RuntimeError`` when called outside an explicit transaction,
    raises :class:`SenderLockUnavailableError` on SQLSTATE ``55P03``, and
    re-raises all other errors (including ``57014`` statement timeout)
    unchanged without attempting to issue a restore query on an aborted
    connection.
    """

    if not in_transaction:
        raise RuntimeError("sender freeze lock requires an atomic transaction")

    key_one, key_two = derive_advisory_lock_keys(
        organization_id=organization_id,
        sender_email=sender_email,
    )
    lock_stmt = build_advisory_xact_lock_statement(key_one, key_two)

    if not bounded:
        cursor.execute(lock_stmt.sql, lock_stmt.params)
        return (key_one, key_two)

    read_stmt, set_stmt = build_begin_bounded_wait_statements(timeout_ms)
    cursor.execute(read_stmt.sql)
    row = cursor.fetchone()
    previous_timeout = str(row[0]) if row else ""
    cursor.execute(set_stmt.sql, set_stmt.params)

    try:
        cursor.execute(lock_stmt.sql, lock_stmt.params)
    except Exception as exc:
        if is_lock_not_available_error(exc):
            raise SenderLockUnavailableError(SENDER_LOCK_UNAVAILABLE_REASON) from exc
        raise

    restore_stmt = build_restore_lock_timeout_statement(previous_timeout)
    if restore_stmt is not None:
        cursor.execute(restore_stmt.sql, restore_stmt.params)
    return (key_one, key_two)


class PostgresAdvisoryLockAdapter:
    """``AdvisoryLockPort`` implementation backed by a Postgres transaction factory."""

    def __init__(
        self,
        transaction_factory: Callable[
            [], AbstractContextManager[tuple[PostgresCursorProtocol, bool]]
        ],
        *,
        default_timeout_ms: int = DEFAULT_LOCK_TIMEOUT_MS,
    ) -> None:
        self._transaction_factory = transaction_factory
        self._default_timeout_ms = clamp_lock_timeout_ms(default_timeout_ms)

    @contextmanager
    def acquire(
        self,
        *,
        organization_id: str,
        sender_email: str,
        bounded: bool = True,
        timeout_ms: int | None = None,
    ) -> Iterator[tuple[int, int]]:
        effective_timeout = clamp_lock_timeout_ms(
            timeout_ms if timeout_ms is not None else self._default_timeout_ms
        )
        with self._transaction_factory() as (cursor, in_transaction):
            keys = acquire_postgres_advisory_lock(
                cursor,
                organization_id=organization_id,
                sender_email=sender_email,
                in_transaction=in_transaction,
                bounded=bounded,
                timeout_ms=effective_timeout,
            )
            yield keys


@dataclass
class _LockSlot:
    condition: threading.Condition
    owner_thread_id: int | None = None
    depth: int = 0


class InMemoryAdvisoryLock:
    """Thread-safe re-entrant in-memory advisory lock mirroring Postgres semantics.

    Keys are derived via :func:`derive_advisory_lock_keys`, so contention occurs
    on the exact 64-bit ``blake2b`` key space. Same-thread acquisitions are
    re-entrant; cross-thread acquisitions under ``bounded=True`` raise
    :class:`SenderLockUnavailableError` when ``timeout_ms`` elapses.
    """

    def __init__(self, *, default_timeout_ms: int = DEFAULT_LOCK_TIMEOUT_MS) -> None:
        self._default_timeout_ms = clamp_lock_timeout_ms(default_timeout_ms)
        self._guard = threading.Lock()
        self._slots: dict[tuple[int, int], _LockSlot] = {}

    def _slot_for(self, keys: tuple[int, int]) -> _LockSlot:
        with self._guard:
            slot = self._slots.get(keys)
            if slot is None:
                slot = _LockSlot(condition=threading.Condition(threading.Lock()))
                self._slots[keys] = slot
            return slot

    @contextmanager
    def acquire(
        self,
        *,
        organization_id: str,
        sender_email: str,
        bounded: bool = True,
        timeout_ms: int | None = None,
    ) -> Iterator[tuple[int, int]]:
        keys = derive_advisory_lock_keys(
            organization_id=organization_id,
            sender_email=sender_email,
        )
        slot = self._slot_for(keys)
        current_thread = threading.get_ident()
        effective_timeout_ms = clamp_lock_timeout_ms(
            timeout_ms if timeout_ms is not None else self._default_timeout_ms
        )

        with slot.condition:
            if slot.owner_thread_id == current_thread:
                slot.depth += 1
            elif not bounded:
                while slot.owner_thread_id is not None:
                    slot.condition.wait()
                slot.owner_thread_id = current_thread
                slot.depth = 1
            else:
                deadline = time.monotonic() + (effective_timeout_ms / 1000.0)
                while slot.owner_thread_id is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise SenderLockUnavailableError(SENDER_LOCK_UNAVAILABLE_REASON)
                    slot.condition.wait(timeout=remaining)
                slot.owner_thread_id = current_thread
                slot.depth = 1

        try:
            yield keys
        finally:
            with slot.condition:
                slot.depth -= 1
                if slot.depth == 0:
                    slot.owner_thread_id = None
                    slot.condition.notify()

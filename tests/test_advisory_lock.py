"""Behavioral tests for blake2b advisory locking and Postgres lock_timeout protocol."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import pytest

from sender_lifecycle_guard.advisory_lock import (
    ADVISORY_LOCK_PERSON,
    DEFAULT_LOCK_TIMEOUT_MS,
    LOCK_NOT_AVAILABLE_SQLSTATE,
    MAX_LOCK_TIMEOUT_MS,
    MIN_LOCK_TIMEOUT_MS,
    QUERY_CANCELED_SQLSTATE,
    SENDER_DEPARTED_REASON,
    SENDER_LOCK_UNAVAILABLE_REASON,
    InMemoryAdvisoryLock,
    PostgresAdvisoryLockAdapter,
    SenderDepartedFreezeError,
    SenderLockUnavailableError,
    acquire_postgres_advisory_lock,
    build_begin_bounded_wait_statements,
    build_restore_lock_timeout_statement,
    clamp_lock_timeout_ms,
    derive_advisory_lock_keys,
    extract_sqlstate,
    is_lock_not_available_error,
)


class _DriverError(Exception):
    def __init__(self, message: str, *, sqlstate: str = "", pgcode: str = "") -> None:
        super().__init__(message)
        if sqlstate:
            self.sqlstate = sqlstate
        if pgcode:
            self.pgcode = pgcode


class _FakePostgresCursor:
    def __init__(
        self,
        *,
        current_timeout: str = "15s",
        lock_error: BaseException | None = None,
    ) -> None:
        self.current_timeout = current_timeout
        self.lock_error = lock_error
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        self.executed.append((sql, tuple(params or ())))
        if "pg_advisory_xact_lock" in sql and self.lock_error is not None:
            raise self.lock_error

    def fetchone(self) -> tuple[str]:
        return (self.current_timeout,)


def test_blake2b_lock_keys_are_deterministic_signed_int32_and_match_spec() -> None:
    keys = derive_advisory_lock_keys(
        organization_id="org-42",
        sender_email="  Rep-A@Acme.Example ",
    )
    digest = hashlib.blake2b(
        b"org-42:rep-a@acme.example",
        digest_size=8,
        person=ADVISORY_LOCK_PERSON,
    ).digest()
    expected = (
        int.from_bytes(digest[:4], "big", signed=True),
        int.from_bytes(digest[4:], "big", signed=True),
    )
    assert keys == expected
    assert -(2**31) <= keys[0] < 2**31
    assert -(2**31) <= keys[1] < 2**31

    other_sender = derive_advisory_lock_keys(
        organization_id="org-42", sender_email="rep-b@acme.example"
    )
    other_org = derive_advisory_lock_keys(
        organization_id="org-99", sender_email="rep-a@acme.example"
    )
    assert keys != other_sender
    assert keys != other_org


def test_derive_advisory_lock_keys_rejects_blank_org_or_invalid_email() -> None:
    with pytest.raises(ValueError, match="organization_id"):
        derive_advisory_lock_keys(organization_id="", sender_email="rep@acme.example")
    with pytest.raises(ValueError, match="sender_email"):
        derive_advisory_lock_keys(organization_id="org-1", sender_email="not-an-email")


def test_clamp_lock_timeout_enforces_floor_ceiling_and_default() -> None:
    assert clamp_lock_timeout_ms(None) == DEFAULT_LOCK_TIMEOUT_MS
    assert clamp_lock_timeout_ms("invalid") == DEFAULT_LOCK_TIMEOUT_MS
    assert clamp_lock_timeout_ms(5) == MIN_LOCK_TIMEOUT_MS
    assert clamp_lock_timeout_ms(-100) == MIN_LOCK_TIMEOUT_MS
    assert clamp_lock_timeout_ms(120_000) == MAX_LOCK_TIMEOUT_MS
    assert clamp_lock_timeout_ms("2500") == 2_500


def test_sender_lock_unavailable_is_strictly_not_subclass_of_departed_freeze_error() -> None:
    assert not issubclass(SenderLockUnavailableError, SenderDepartedFreezeError)
    assert not issubclass(SenderDepartedFreezeError, SenderLockUnavailableError)
    assert SenderLockUnavailableError.retryable is True
    assert SenderLockUnavailableError.reason_code == SENDER_LOCK_UNAVAILABLE_REASON
    assert SenderLockUnavailableError.sqlstate == LOCK_NOT_AVAILABLE_SQLSTATE
    assert SenderDepartedFreezeError.retryable is False
    assert SenderDepartedFreezeError.reason_code == SENDER_DEPARTED_REASON


def test_two_statement_begin_bounded_wait_never_combines_read_and_set() -> None:
    stmts = build_begin_bounded_wait_statements(3_500)
    assert len(stmts) == 2
    assert stmts[0].sql == "SELECT current_setting('lock_timeout')"
    assert stmts[0].params == ()
    assert stmts[1].sql == "SELECT set_config('lock_timeout', %s, true)"
    assert stmts[1].params == ("3500",)
    assert build_restore_lock_timeout_statement("") is None
    restore = build_restore_lock_timeout_statement("15s")
    assert restore is not None
    assert restore.sql == "SELECT set_config('lock_timeout', %s, true)"
    assert restore.params == ("15s",)


def test_postgres_bounded_acquire_saves_sets_locks_and_restores_in_order() -> None:
    cursor = _FakePostgresCursor(current_timeout="20s")
    keys = acquire_postgres_advisory_lock(
        cursor,
        organization_id="org-1",
        sender_email="rep-a@acme.example",
        in_transaction=True,
        bounded=True,
        timeout_ms=4_000,
    )
    assert [sql for sql, _ in cursor.executed] == [
        "SELECT current_setting('lock_timeout')",
        "SELECT set_config('lock_timeout', %s, true)",
        "SELECT pg_advisory_xact_lock(%s, %s)",
        "SELECT set_config('lock_timeout', %s, true)",
    ]
    assert cursor.executed[1][1] == ("4000",)
    assert cursor.executed[2][1] == keys
    assert cursor.executed[3][1] == ("20s",)


def test_postgres_unbounded_acquire_skips_lock_timeout_statements() -> None:
    cursor = _FakePostgresCursor(current_timeout="20s")
    keys = acquire_postgres_advisory_lock(
        cursor,
        organization_id="org-1",
        sender_email="rep-a@acme.example",
        in_transaction=True,
        bounded=False,
    )
    assert cursor.executed == [("SELECT pg_advisory_xact_lock(%s, %s)", keys)]


def test_postgres_acquire_rejects_autocommit_outside_transaction() -> None:
    cursor = _FakePostgresCursor()
    with pytest.raises(RuntimeError, match="atomic transaction"):
        acquire_postgres_advisory_lock(
            cursor,
            organization_id="org-1",
            sender_email="rep-a@acme.example",
            in_transaction=False,
        )
    assert cursor.executed == []


def test_postgres_55p03_translates_to_retryable_error_without_aborted_restore_query() -> None:
    inner = _DriverError("canceling statement due to lock timeout", sqlstate="55P03")
    wrapped = RuntimeError("operational error")
    wrapped.__cause__ = inner
    cursor = _FakePostgresCursor(current_timeout="0", lock_error=wrapped)

    with pytest.raises(SenderLockUnavailableError) as exc_info:
        acquire_postgres_advisory_lock(
            cursor,
            organization_id="org-1",
            sender_email="rep-a@acme.example",
            in_transaction=True,
            bounded=True,
            timeout_ms=1_500,
        )

    assert not isinstance(exc_info.value, SenderDepartedFreezeError)
    assert exc_info.value.__cause__ is wrapped
    # Only 3 queries ran: read, set, lock. No restore query after transaction abort!
    assert len(cursor.executed) == 3


def test_postgres_57014_statement_timeout_is_not_mislabeled_as_lock_unavailable() -> None:
    stmt_timeout = _DriverError(
        "canceling statement due to statement timeout", pgcode=QUERY_CANCELED_SQLSTATE
    )
    assert extract_sqlstate(stmt_timeout) == "57014"
    assert is_lock_not_available_error(stmt_timeout) is False

    cursor = _FakePostgresCursor(current_timeout="0", lock_error=stmt_timeout)
    with pytest.raises(_DriverError):
        acquire_postgres_advisory_lock(
            cursor,
            organization_id="org-1",
            sender_email="rep-a@acme.example",
            in_transaction=True,
            bounded=True,
            timeout_ms=2_000,
        )


def test_sqlstate_detection_handles_psycopg2_pgcode_and_wrapped_causes() -> None:
    driver_exc = _DriverError("lock timeout", pgcode=LOCK_NOT_AVAILABLE_SQLSTATE)
    wrapper = RuntimeError("db error")
    wrapper.__cause__ = driver_exc
    assert extract_sqlstate(wrapper) == "55P03"
    assert is_lock_not_available_error(wrapper) is True


def test_postgres_advisory_lock_adapter_acquires_through_port() -> None:
    cursor = _FakePostgresCursor(current_timeout="10s")

    @contextmanager
    def tx_factory() -> Iterator[tuple[_FakePostgresCursor, bool]]:
        yield cursor, True

    adapter = PostgresAdvisoryLockAdapter(tx_factory, default_timeout_ms=3_000)
    with adapter.acquire(organization_id="org-1", sender_email="rep@acme.example") as keys:
        assert len(keys) == 2
    assert len(cursor.executed) == 4


def test_in_memory_advisory_lock_contends_across_threads_and_raises_55p03() -> None:
    lock = InMemoryAdvisoryLock(default_timeout_ms=100)
    entered = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    def holder() -> None:
        with lock.acquire(organization_id="org-1", sender_email="rep-a@acme.example"):
            entered.set()
            release.wait(timeout=2.0)

    def contender() -> None:
        assert entered.wait(timeout=2.0)
        try:
            with lock.acquire(
                organization_id="org-1",
                sender_email="rep-a@acme.example",
                bounded=True,
                timeout_ms=100,
            ):
                pass
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=holder)
    t2 = threading.Thread(target=contender)
    t1.start()
    t2.start()
    t2.join(timeout=2.0)
    release.set()
    t1.join(timeout=2.0)

    assert len(errors) == 1
    assert isinstance(errors[0], SenderLockUnavailableError)
    assert not isinstance(errors[0], SenderDepartedFreezeError)


def test_in_memory_advisory_lock_is_reentrant_within_same_thread() -> None:
    lock = InMemoryAdvisoryLock()
    with lock.acquire(organization_id="org-1", sender_email="rep@acme.example") as outer:
        with lock.acquire(organization_id="org-1", sender_email="rep@acme.example") as inner:
            assert outer == inner


def test_in_memory_advisory_lock_does_not_serialize_distinct_senders_in_same_org() -> None:
    lock = InMemoryAdvisoryLock(default_timeout_ms=100)
    rep_a_entered = threading.Event()
    rep_b_entered = threading.Event()
    both_held = threading.Event()

    def hold_a() -> None:
        with lock.acquire(organization_id="org-1", sender_email="rep-a@acme.example"):
            rep_a_entered.set()
            assert rep_b_entered.wait(timeout=1.0)
            both_held.set()

    def hold_b() -> None:
        assert rep_a_entered.wait(timeout=1.0)
        with lock.acquire(organization_id="org-1", sender_email="rep-b@acme.example"):
            rep_b_entered.set()
            assert both_held.wait(timeout=1.0)

    t1 = threading.Thread(target=hold_a)
    t2 = threading.Thread(target=hold_b)
    t1.start()
    t2.start()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert both_held.is_set()


def test_in_memory_advisory_lock_unbounded_waits_for_release_and_succeeds() -> None:
    lock = InMemoryAdvisoryLock(default_timeout_ms=100)
    entered = threading.Event()
    acquired_second = threading.Event()

    def holder() -> None:
        with lock.acquire(organization_id="org-1", sender_email="rep-a@acme.example"):
            entered.set()
            threading.Event().wait(0.15)

    def waiter() -> None:
        assert entered.wait(timeout=1.0)
        with lock.acquire(
            organization_id="org-1",
            sender_email="rep-a@acme.example",
            bounded=False,
        ):
            acquired_second.set()

    t1 = threading.Thread(target=holder)
    t2 = threading.Thread(target=waiter)
    t1.start()
    t2.start()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert acquired_second.is_set()

"""Behavioral tests for atomic departed-sender freeze and closed-inventory hashes."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest

from sender_lifecycle_guard.advisory_lock import (
    SENDER_DEPARTED_REASON,
    InMemoryAdvisoryLock,
    SenderDepartedFreezeError,
    SenderLockUnavailableError,
)
from sender_lifecycle_guard.freeze import (
    CLOSED_INVENTORY_FIELDS,
    ApprovalRecord,
    ApprovalStatus,
    InMemoryLifecycleStore,
    PreGenerationJobRecord,
    PreGenerationJobStatus,
    ProviderTaskEvidence,
    RefillLaneRecord,
    ScheduledDispatchRecord,
    ScheduledDispatchStatus,
    cleanup_fingerprint,
    ensure_sender_not_frozen,
    freeze_departed_sender,
    is_sender_frozen,
    lock_and_ensure_sender_not_frozen,
    sender_effect_guard,
    validate_closed_inventory,
)
from sender_lifecycle_guard.routing import (
    DomainAliasMap,
    EnrollmentRecord,
    EnrollmentStatus,
    PinSource,
    ProposalRecord,
    ProposalStatus,
    SenderMode,
)


def _seed_store() -> InMemoryLifecycleStore:
    store = InMemoryLifecycleStore()
    store.add_lane(
        RefillLaneRecord(
            lane_id="lane-a",
            organization_id="org-1",
            owner_email="rep-a@acme.example",
        )
    )
    store.add_lane(
        RefillLaneRecord(
            lane_id="lane-b",
            organization_id="org-1",
            owner_email="rep-b@acme.example",
        )
    )
    store.add_enrollment(
        EnrollmentRecord(
            enrollment_id="enr-a1",
            organization_id="org-1",
            status=EnrollmentStatus.ACTIVE,
            sender_mode=SenderMode.PIN_FIRST,
            sender_email_override="rep-a@acme.example",
            assigned_rep_email="rep-a@acme.example",
            refill_lane_id="lane-a",
            refill_lane_owner_email="rep-a@acme.example",
            current_step_id="step-1",
        )
    )
    store.add_enrollment(
        EnrollmentRecord(
            enrollment_id="enr-a2",
            organization_id="org-1",
            status=EnrollmentStatus.PAUSED,
            sender_mode=SenderMode.PIN_FIRST,
            sender_email_override="rep-a@acme.example",
            assigned_rep_email="rep-a@acme.example",
            refill_lane_id="lane-a",
            refill_lane_owner_email="rep-a@acme.example",
            current_step_id="step-2",
        )
    )
    store.add_enrollment(
        EnrollmentRecord(
            enrollment_id="enr-b1",
            organization_id="org-1",
            status=EnrollmentStatus.ACTIVE,
            sender_mode=SenderMode.PIN_FIRST,
            sender_email_override="rep-b@acme.example",
            assigned_rep_email="rep-b@acme.example",
            refill_lane_id="lane-b",
            refill_lane_owner_email="rep-b@acme.example",
            current_step_id="step-1",
        )
    )
    store.add_proposal(
        ProposalRecord(
            proposal_id="prop-a1",
            enrollment_id="enr-a1",
            organization_id="org-1",
            status=ProposalStatus.APPROVED,
            pinned_sender_email="rep-a@acme.example",
            pinned_sender_source=PinSource.RESOLVED,
        )
    )
    store.add_approval(
        ApprovalRecord(
            approval_id="appr-a1",
            organization_id="org-1",
            proposal_id="prop-a1",
            enrollment_id="enr-a1",
            sender_email="rep-a@acme.example",
        )
    )
    store.add_approval(
        ApprovalRecord(
            approval_id="appr-b1",
            organization_id="org-1",
            proposal_id="prop-b1",
            enrollment_id="enr-b1",
            sender_email="rep-b@acme.example",
        )
    )
    store.add_pre_generation_job(
        PreGenerationJobRecord(
            job_id="job-a1",
            organization_id="org-1",
            enrollment_id="enr-a1",
            sender_email="rep-a@acme.example",
            status=PreGenerationJobStatus.QUEUED,
        )
    )
    store.add_pre_generation_job(
        PreGenerationJobRecord(
            job_id="job-a2",
            organization_id="org-1",
            enrollment_id="enr-a2",
            sender_email="rep-a@acme.example",
            status=PreGenerationJobStatus.RUNNING,
        )
    )
    store.add_scheduled_dispatch(
        ScheduledDispatchRecord(
            dispatch_id="disp-a1",
            organization_id="org-1",
            enrollment_id="enr-a1",
            proposal_id="prop-a1",
            sender_email="rep-a@acme.example",
            status=ScheduledDispatchStatus.SCHEDULED,
        )
    )
    store.add_provider_task(
        ProviderTaskEvidence(
            link_id="crm-1",
            organization_id="org-1",
            provider="crm",
            external_task_id="ext-101",
            enrollment_id="enr-a1",
            status="open",
        )
    )
    return store


def test_freeze_atomically_halts_all_four_work_classes_and_preserves_other_reps() -> None:
    store = _seed_store()
    lock = InMemoryAdvisoryLock()

    res = freeze_departed_sender(
        store,
        lock,
        organization_id="org-1",
        sender_email="rep-a@acme.example",
        source_provider="hris",
        source_reference="term-1",
        policy_snapshot={"require_capacity_check": True},
        cleanup_receipt={"mode": "dry_run"},
    )

    assert res.created is True
    assert res.frozen_enrollment_ids == ("enr-a1", "enr-a2")
    assert res.frozen_approval_ids == ("appr-a1",)
    assert res.frozen_pre_generation_job_ids == ("job-a1", "job-a2")
    assert res.frozen_scheduled_dispatch_ids == ("disp-a1",)

    assert store.enrollments["enr-a1"].status is EnrollmentStatus.PAUSED
    assert store.enrollments["enr-a1"].frozen_reason == SENDER_DEPARTED_REASON
    assert store.approvals["appr-a1"].status is ApprovalStatus.FROZEN
    assert store.pre_generation_jobs["job-a1"].status is PreGenerationJobStatus.FROZEN
    assert store.pre_generation_jobs["job-a2"].status is PreGenerationJobStatus.FROZEN
    assert store.scheduled_dispatches["disp-a1"].status is ScheduledDispatchStatus.FROZEN

    # External provider tasks remain untouched read-only evidence.
    assert store.provider_tasks["crm-1"].status == "open"
    assert len(res.inventory["provider_tasks"]) == 1

    # Rep B's work is untouched.
    assert store.enrollments["enr-b1"].status is EnrollmentStatus.ACTIVE
    assert store.approvals["appr-b1"].status is ApprovalStatus.PENDING
    assert is_sender_frozen(store, organization_id="org-1", sender_email="rep-a@acme.example")
    assert not is_sender_frozen(store, organization_id="org-1", sender_email="rep-b@acme.example")


def test_freeze_emits_closed_schema_and_stable_sha256_hashes_across_insertion_order() -> None:
    store_one = _seed_store()
    store_two = InMemoryLifecycleStore()
    # Insert items in reverse order into store_two to verify order-independent hash stability.
    for lane in reversed(list(store_one.lanes.values())):
        store_two.add_lane(lane)
    for enr in reversed(list(store_one.enrollments.values())):
        store_two.add_enrollment(enr)
    for prop in reversed(list(store_one.proposals.values())):
        store_two.add_proposal(prop)
    for appr in reversed(list(store_one.approvals.values())):
        store_two.add_approval(appr)
    for job in reversed(list(store_one.pre_generation_jobs.values())):
        store_two.add_pre_generation_job(job)
    for disp in reversed(list(store_one.scheduled_dispatches.values())):
        store_two.add_scheduled_dispatch(disp)
    for task in reversed(list(store_one.provider_tasks.values())):
        store_two.add_provider_task(task)

    lock = InMemoryAdvisoryLock()
    res_one = freeze_departed_sender(
        store_one,
        lock,
        organization_id="org-1",
        sender_email="rep-a@acme.example",
        policy_snapshot={"b": 2, "a": 1},
        cleanup_receipt={"mode": "dry_run", "roster_observed_at": "2026-01-01T00:00:00Z"},
    )
    res_two = freeze_departed_sender(
        store_two,
        lock,
        organization_id="org-1",
        sender_email="rep-a@acme.example",
        policy_snapshot={"a": 1, "b": 2},
        cleanup_receipt={"mode": "dry_run", "roster_observed_at": "2026-01-02T12:00:00Z"},
    )

    assert set(res_one.inventory.keys()) == CLOSED_INVENTORY_FIELDS
    for h in (
        res_one.inventory_hash,
        res_one.policy_hash,
        res_one.lane_hash,
        res_one.cleanup_hash,
    ):
        assert len(h) == 64
    assert res_one.inventory_hash == res_two.inventory_hash
    assert res_one.policy_hash == res_two.policy_hash
    assert res_one.lane_hash == res_two.lane_hash
    assert res_one.cleanup_hash == res_two.cleanup_hash


def test_cleanup_fingerprint_ignores_ephemeral_metadata_but_detects_real_change() -> None:
    h1 = cleanup_fingerprint(
        {"mode": "dry_run", "tasks": 2, "digest": "abc", "roster_observed_at": "t1"}
    )
    h2 = cleanup_fingerprint(
        {"mode": "dry_run", "tasks": 2, "digest": "xyz", "roster_observed_at": "t2"}
    )
    h3 = cleanup_fingerprint({"mode": "dry_run", "tasks": 3})
    assert h1 == h2
    assert h1 != h3


def test_freeze_is_idempotent_on_repeat_invocation() -> None:
    store = _seed_store()
    lock = InMemoryAdvisoryLock()

    first = freeze_departed_sender(
        store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
    )
    second = freeze_departed_sender(
        store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
    )

    assert first.created is True
    assert second.created is False
    assert first.freeze_id == second.freeze_id
    assert first.inventory_hash == second.inventory_hash
    assert second.frozen_enrollment_ids == ()


def test_freeze_honors_domain_alias_equivalence() -> None:
    aliases = DomainAliasMap({"acme.example": "mail.acme.example"})
    store = _seed_store()
    lock = InMemoryAdvisoryLock()

    res = freeze_departed_sender(
        store,
        lock,
        organization_id="org-1",
        sender_email="rep-a@mail.acme.example",
        alias_map=aliases,
    )
    assert res.sender_email == "rep-a@mail.acme.example"
    assert res.frozen_enrollment_ids == ("enr-a1", "enr-a2")
    assert is_sender_frozen(
        store,
        organization_id="org-1",
        sender_email="rep-a@acme.example",
        alias_map=aliases,
    )


def test_validate_closed_inventory_rejects_extra_or_missing_keys_or_bad_version() -> None:
    valid = {
        "schema_version": "sender_freeze_inventory.v1",
        "sender_email": "rep@acme.example",
        "enrollments": [],
        "lanes": [],
        "proposals": [],
        "approvals": [],
        "pre_generation_jobs": [],
        "scheduled_dispatches": [],
        "provider_tasks": [],
    }
    assert validate_closed_inventory(valid)["sender_email"] == "rep@acme.example"

    with pytest.raises(ValueError, match="not closed"):
        validate_closed_inventory({**valid, "extra": 1})
    with pytest.raises(ValueError, match="unsupported"):
        validate_closed_inventory({**valid, "schema_version": "v99"})
    with pytest.raises(ValueError, match="sender_email"):
        validate_closed_inventory({**valid, "sender_email": "invalid"})


def test_sender_effect_guard_blocks_frozen_sender_and_allows_active_or_blank() -> None:
    store = _seed_store()
    lock = InMemoryAdvisoryLock()

    with sender_effect_guard(
        store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
    ) as keys:
        assert keys is not None

    with sender_effect_guard(store, lock, organization_id="org-1", sender_email="") as keys:
        assert keys is None

    freeze_departed_sender(
        store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
    )

    with pytest.raises(SenderDepartedFreezeError):
        with sender_effect_guard(
            store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
        ):
            pass

    with pytest.raises(SenderDepartedFreezeError):
        ensure_sender_not_frozen(
            store, organization_id="org-1", sender_email="rep-a@acme.example"
        )


def test_sender_effect_guard_raises_retryable_lock_unavailable_under_contention() -> None:
    store = _seed_store()
    lock = InMemoryAdvisoryLock(default_timeout_ms=100)
    entered = threading.Event()
    release = threading.Event()
    raised: list[BaseException] = []

    def hold_freeze_lock() -> None:
        with lock.acquire(organization_id="org-1", sender_email="rep-a@acme.example"):
            entered.set()
            release.wait(timeout=2.0)

    def attempt_effect() -> None:
        assert entered.wait(timeout=2.0)
        try:
            with sender_effect_guard(
                store,
                lock,
                organization_id="org-1",
                sender_email="rep-a@acme.example",
                timeout_ms=100,
            ):
                pass
        except BaseException as exc:
            raised.append(exc)

    t1 = threading.Thread(target=hold_freeze_lock)
    t2 = threading.Thread(target=attempt_effect)
    t1.start()
    t2.start()
    t2.join(timeout=2.0)
    release.set()
    t1.join(timeout=2.0)

    assert len(raised) == 1
    assert isinstance(raised[0], SenderLockUnavailableError)
    assert not isinstance(raised[0], SenderDepartedFreezeError)


def test_lock_and_ensure_sender_not_frozen_requires_atomic_block() -> None:
    store = _seed_store()
    lock = InMemoryAdvisoryLock()

    with pytest.raises(RuntimeError, match="atomic transaction"):
        lock_and_ensure_sender_not_frozen(
            store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
        )

    with store.atomic():
        keys = lock_and_ensure_sender_not_frozen(
            store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
        )
        assert keys is not None


def test_store_atomic_rolls_back_all_mutations_on_exception() -> None:
    store = _seed_store()
    with pytest.raises(RuntimeError, match="boom"):
        with store.atomic():
            store.enrollments["enr-a1"] = replace(
                store.enrollments["enr-a1"], status=EnrollmentStatus.STOPPED
            )
            raise RuntimeError("boom")

    assert store.enrollments["enr-a1"].status is EnrollmentStatus.ACTIVE


def test_freeze_rejects_missing_org_or_invalid_email() -> None:
    store = _seed_store()
    lock = InMemoryAdvisoryLock()
    with pytest.raises(ValueError, match="organization_id"):
        freeze_departed_sender(
            store, lock, organization_id="", sender_email="rep-a@acme.example"
        )
    with pytest.raises(ValueError, match="sender_email"):
        freeze_departed_sender(store, lock, organization_id="org-1", sender_email="bad")


def test_unbounded_freeze_waits_for_inflight_effect_then_blocks_subsequent_effects() -> None:
    store = _seed_store()
    lock = InMemoryAdvisoryLock(default_timeout_ms=100)
    effect_entered = threading.Event()
    freeze_done = threading.Event()
    timeline: list[str] = []

    def inflight_effect() -> None:
        with sender_effect_guard(
            store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
        ):
            timeline.append("effect_start")
            effect_entered.set()
            threading.Event().wait(0.15)
            timeline.append("effect_end")

    def concurrent_freeze() -> None:
        assert effect_entered.wait(timeout=1.0)
        freeze_departed_sender(
            store,
            lock,
            organization_id="org-1",
            sender_email="rep-a@acme.example",
            bounded=False,
        )
        timeline.append("freeze_committed")
        freeze_done.set()

    t1 = threading.Thread(target=inflight_effect)
    t2 = threading.Thread(target=concurrent_freeze)
    t1.start()
    t2.start()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert freeze_done.is_set()
    assert timeline == ["effect_start", "effect_end", "freeze_committed"]

    with pytest.raises(SenderDepartedFreezeError):
        with sender_effect_guard(
            store, lock, organization_id="org-1", sender_email="rep-a@acme.example"
        ):
            pass

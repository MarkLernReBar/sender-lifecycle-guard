"""Behavioral tests for two-phase transition preview, staleness, capacity, and execution."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from sender_lifecycle_guard.advisory_lock import InMemoryAdvisoryLock
from sender_lifecycle_guard.freeze import (
    ApprovalRecord,
    ApprovalStatus,
    InMemoryLifecycleStore,
    PreGenerationJobRecord,
    PreGenerationJobStatus,
    RefillLaneRecord,
    ScheduledDispatchRecord,
    ScheduledDispatchStatus,
    freeze_departed_sender,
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
from sender_lifecycle_guard.transition import (
    STOP_EXIT_REASON,
    SUPERSEDED_PROPOSAL_REASON,
    DepartedSenderTransitionError,
    TransitionCheckResult,
    TransitionItemStatus,
    TransitionStatus,
    TransitionStrategy,
    execute_transition,
    normalize_allocations,
    preview_transition,
)


def _frozen_fixture(
    *, target_capacity: Decimal = Decimal("5.00")
) -> tuple[InMemoryLifecycleStore, InMemoryAdvisoryLock]:
    store = InMemoryLifecycleStore()
    lock = InMemoryAdvisoryLock()
    store.add_lane(
        RefillLaneRecord(
            lane_id="lane-a", organization_id="org-1", owner_email="rep-a@acme.example"
        )
    )
    for idx in (1, 2):
        enr_id = f"enr-{idx}"
        prop_id = f"prop-{idx}"
        store.add_enrollment(
            EnrollmentRecord(
                enrollment_id=enr_id,
                organization_id="org-1",
                sequence_id="seq-1",
                status=EnrollmentStatus.ACTIVE,
                sender_mode=SenderMode.PIN_FIRST,
                sender_name_override="Rep A",
                sender_email_override="rep-a@acme.example",
                assigned_rep_email="rep-a@acme.example",
                assigned_rep_role="ae",
                refill_lane_id="lane-a",
                refill_lane_owner_email="rep-a@acme.example",
                current_step_id=f"step-{idx}",
            )
        )
        store.add_proposal(
            ProposalRecord(
                proposal_id=prop_id,
                enrollment_id=enr_id,
                organization_id="org-1",
                status=ProposalStatus.APPROVED,
                pinned_sender_email="rep-a@acme.example",
                pinned_sender_source=PinSource.RESOLVED,
            )
        )
        store.add_approval(
            ApprovalRecord(
                approval_id=f"appr-{idx}",
                organization_id="org-1",
                proposal_id=prop_id,
                enrollment_id=enr_id,
                sender_email="rep-a@acme.example",
            )
        )
        store.add_pre_generation_job(
            PreGenerationJobRecord(
                job_id=f"job-{idx}",
                organization_id="org-1",
                enrollment_id=enr_id,
                sender_email="rep-a@acme.example",
            )
        )
        store.add_scheduled_dispatch(
            ScheduledDispatchRecord(
                dispatch_id=f"disp-{idx}",
                organization_id="org-1",
                enrollment_id=enr_id,
                proposal_id=prop_id,
                sender_email="rep-a@acme.example",
            )
        )
    store.set_sender_capacity(
        organization_id="org-1",
        sender_email="rep-b@acme.example",
        capacity_units=target_capacity,
    )
    store.set_sender_capacity(
        organization_id="org-1",
        sender_email="rep-c@acme.example",
        capacity_units=Decimal("3.00"),
    )
    freeze_departed_sender(
        store,
        lock,
        organization_id="org-1",
        sender_email="rep-a@acme.example",
        policy_snapshot={"require_capacity": True},
        cleanup_receipt={"mode": "dry_run"},
    )
    return store, lock


def _reassign_allocations(
    target_sender: str = "rep-b@acme.example",
    units: str = "1.50",
) -> list[dict[str, str]]:
    return [
        {
            "enrollment_id": "enr-2",
            "target_sender_email": target_sender,
            "target_sender_role": "ae",
            "target_lane_id": "lane-b",
            "capacity_units": units,
        },
        {
            "enrollment_id": "enr-1",
            "target_sender_email": target_sender,
            "target_sender_role": "ae",
            "target_lane_id": "lane-b",
            "capacity_units": units,
        },
    ]


def test_normalize_allocations_sorts_quantizes_and_rejects_invalid_or_duplicate() -> None:
    normalized = normalize_allocations(_reassign_allocations(units="1.5"))
    assert [row.enrollment_id for row in normalized] == ["enr-1", "enr-2"]
    assert normalized[0].capacity_units == Decimal("1.50")

    with pytest.raises(DepartedSenderTransitionError) as dup_exc:
        normalize_allocations(
            [
                {
                    "enrollment_id": "enr-1",
                    "target_sender_email": "rep-b@acme.example",
                    "target_sender_role": "ae",
                    "target_lane_id": "lane-b",
                    "capacity_units": "1",
                },
                {
                    "enrollment_id": "enr-1",
                    "target_sender_email": "rep-b@acme.example",
                    "target_sender_role": "ae",
                    "target_lane_id": "lane-b",
                    "capacity_units": "1",
                },
            ]
        )
    assert dup_exc.value.reason_code == "invalid_transition_request"

    with pytest.raises(DepartedSenderTransitionError) as unclosed_exc:
        normalize_allocations([{"enrollment_id": "enr-1"}])
    assert unclosed_exc.value.reason_code == "invalid_transition_request"

    with pytest.raises(DepartedSenderTransitionError) as neg_exc:
        normalize_allocations(_reassign_allocations(units="-0.5"))
    assert neg_exc.value.reason_code == "invalid_transition_request"


def test_preview_requires_durable_freeze_and_dry_run_cleanup() -> None:
    store = InMemoryLifecycleStore()
    lock = InMemoryAdvisoryLock()

    with pytest.raises(DepartedSenderTransitionError) as exc_info:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.STOP,
            idempotency_key="k1",
            actor_id="ops-1",
        )
    assert exc_info.value.reason_code == "sender_not_frozen"

    store, lock = _frozen_fixture()
    with pytest.raises(DepartedSenderTransitionError) as mode_exc:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.STOP,
            idempotency_key="k2",
            actor_id="ops-1",
            provider_cleanup_receipt={"mode": "live"},
        )
    assert mode_exc.value.reason_code == "provider_cleanup_not_dry_run"


def test_preview_is_read_only_and_idempotent_with_conflict_detection() -> None:
    store, lock = _frozen_fixture()
    first = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="idem-1",
        actor_id="ops-1",
        target_sender_email="rep-b@acme.example",
        lane_allocations=_reassign_allocations(),
    )
    assert first.replayed is False
    assert first.status is TransitionStatus.PREVIEWED
    # Operationally read-only: enrollments remain paused and owned by Rep A.
    assert store.enrollments["enr-1"].assigned_rep_email == "rep-a@acme.example"
    assert store.enrollments["enr-1"].status is EnrollmentStatus.PAUSED

    replay = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="idem-1",
        actor_id="ops-1",
        target_sender_email="rep-b@acme.example",
        lane_allocations=_reassign_allocations(),
    )
    assert replay.replayed is True
    assert replay.plan_id == first.plan_id
    assert replay.request_hash == first.request_hash

    with pytest.raises(DepartedSenderTransitionError) as conflict:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.STOP,
            idempotency_key="idem-1",
            actor_id="ops-1",
        )
    assert conflict.value.reason_code == "idempotency_conflict"


def test_preview_rejects_capacity_overflow_on_reassignment() -> None:
    store, lock = _frozen_fixture(target_capacity=Decimal("2.00"))
    with pytest.raises(DepartedSenderTransitionError) as exc_info:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.REASSIGN,
            idempotency_key="over-cap-1",
            actor_id="ops-1",
            target_sender_email="rep-b@acme.example",
            lane_allocations=_reassign_allocations(units="1.50"),  # total 3.00 > 2.00
        )
    assert exc_info.value.reason_code == "capacity_exceeded"
    assert exc_info.value.status_code == 409


def test_preview_rejects_reassigning_to_departed_or_frozen_sender() -> None:
    store, lock = _frozen_fixture()
    with pytest.raises(DepartedSenderTransitionError) as self_exc:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.REASSIGN,
            idempotency_key="self-target",
            actor_id="ops-1",
            target_sender_email="rep-a@acme.example",
            lane_allocations=_reassign_allocations(target_sender="rep-a@acme.example"),
        )
    assert self_exc.value.reason_code == "invalid_transition_target"

    freeze_departed_sender(
        store, lock, organization_id="org-1", sender_email="rep-b@acme.example"
    )
    with pytest.raises(DepartedSenderTransitionError) as frozen_target:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.REASSIGN,
            idempotency_key="frozen-target",
            actor_id="ops-1",
            target_sender_email="rep-b@acme.example",
            lane_allocations=_reassign_allocations(),
        )
    assert frozen_target.value.reason_code == "target_sender_frozen"


def test_execute_stop_transition_atomically_cancels_all_work_and_is_idempotent() -> None:
    store, lock = _frozen_fixture()
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.STOP,
        idempotency_key="stop-1",
        actor_id="ops-1",
    )

    result = execute_transition(
        store,
        lock,
        organization_id="org-1",
        plan_id=preview.plan_id,
        expected_request_hash=preview.request_hash,
        actor_id="ops-1",
    )
    assert result.replayed is False
    assert result.status is TransitionStatus.CONFIRMED
    assert result.enrollment_ids == ("enr-1", "enr-2")
    assert result.proposal_ids == ("prop-1", "prop-2")
    assert result.withdrawn_approval_ids == ("appr-1", "appr-2")
    assert result.cancelled_pre_generation_job_ids == ("job-1", "job-2")
    assert result.cancelled_scheduled_dispatch_ids == ("disp-1", "disp-2")
    assert result.rearmed_pre_generation_job_ids == ()
    assert all(item.status is TransitionItemStatus.STOPPED for item in result.items)

    for idx in (1, 2):
        assert store.enrollments[f"enr-{idx}"].status is EnrollmentStatus.STOPPED
        assert store.enrollments[f"enr-{idx}"].exit_reason == STOP_EXIT_REASON
        assert store.proposals[f"prop-{idx}"].status is ProposalStatus.REJECTED
        assert store.proposals[f"prop-{idx}"].rejection_reason == SUPERSEDED_PROPOSAL_REASON
        assert store.approvals[f"appr-{idx}"].status is ApprovalStatus.WITHDRAWN
        assert store.pre_generation_jobs[f"job-{idx}"].status is PreGenerationJobStatus.CANCELLED
        assert store.scheduled_dispatches[f"disp-{idx}"].status is ScheduledDispatchStatus.CANCELLED

    replay = execute_transition(
        store,
        lock,
        organization_id="org-1",
        plan_id=preview.plan_id,
        expected_request_hash=preview.request_hash,
        actor_id="ops-1",
    )
    assert replay.replayed is True
    assert replay.enrollment_ids == result.enrollment_ids


def test_execute_reassign_transition_moves_enrollments_rearms_pregen_and_deducts_capacity() -> None:
    store, lock = _frozen_fixture(target_capacity=Decimal("5.00"))
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="reassign-1",
        actor_id="ops-1",
        target_sender_email="rep-b@acme.example",
        lane_allocations=_reassign_allocations(units="1.50"),
    )

    rearm_calls: list[tuple[dict[str, str], str]] = []

    def on_rearm(mapping: dict[str, str], plan_id: str) -> dict[str, object]:
        rearm_calls.append((mapping, plan_id))
        return {"rearmed": len(mapping)}

    result = execute_transition(
        store,
        lock,
        organization_id="org-1",
        plan_id=preview.plan_id,
        expected_request_hash=preview.request_hash,
        actor_id="ops-1",
        rearm_callback=on_rearm,
    )
    assert result.status is TransitionStatus.CONFIRMED
    assert len(result.rearmed_pre_generation_job_ids) == 2
    assert all(item.status is TransitionItemStatus.APPLIED for item in result.items)
    assert len(rearm_calls) == 1
    assert rearm_calls[0][0] == {
        "enr-1": "rep-b@acme.example",
        "enr-2": "rep-b@acme.example",
    }

    for idx in (1, 2):
        enr = store.enrollments[f"enr-{idx}"]
        assert enr.status is EnrollmentStatus.ACTIVE
        assert enr.sender_name_override == ""
        assert enr.sender_email_override == "rep-b@acme.example"
        assert enr.assigned_rep_email == "rep-b@acme.example"
        assert enr.refill_lane_id == "lane-b"
        assert enr.frozen_reason == ""
        assert store.pre_generation_jobs[f"job-{idx}"].status is PreGenerationJobStatus.CANCELLED

    for job_id in result.rearmed_pre_generation_job_ids:
        job = store.pre_generation_jobs[job_id]
        assert job.status is PreGenerationJobStatus.REARMED
        assert job.sender_email == "rep-b@acme.example"

    assert store.sender_capacities[("org-1", "rep-b@acme.example")] == Decimal("2.00")


def test_execute_distribute_splits_enrollments_across_multiple_reps_and_lanes() -> None:
    store, lock = _frozen_fixture(target_capacity=Decimal("2.00"))
    allocations = [
        {
            "enrollment_id": "enr-1",
            "target_sender_email": "rep-b@acme.example",
            "target_sender_role": "ae",
            "target_lane_id": "lane-b",
            "capacity_units": "2.00",
        },
        {
            "enrollment_id": "enr-2",
            "target_sender_email": "rep-c@acme.example",
            "target_sender_role": "sdr",
            "target_lane_id": "lane-c",
            "capacity_units": "2.50",
        },
    ]
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.DISTRIBUTE,
        idempotency_key="dist-1",
        actor_id="ops-1",
        lane_allocations=allocations,
    )
    result = execute_transition(
        store,
        lock,
        organization_id="org-1",
        plan_id=preview.plan_id,
        expected_request_hash=preview.request_hash,
        actor_id="ops-1",
    )
    assert result.status is TransitionStatus.CONFIRMED
    assert store.enrollments["enr-1"].assigned_rep_email == "rep-b@acme.example"
    assert store.enrollments["enr-2"].assigned_rep_email == "rep-c@acme.example"
    assert store.sender_capacities[("org-1", "rep-b@acme.example")] == Decimal("0.00")
    assert store.sender_capacities[("org-1", "rep-c@acme.example")] == Decimal("0.50")


def test_stale_preview_rejected_when_inventory_mutates_between_preview_and_execute() -> None:
    store, lock = _frozen_fixture()
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="stale-1",
        actor_id="ops-1",
        target_sender_email="rep-b@acme.example",
        lane_allocations=_reassign_allocations(),
    )

    # New enrollment arrives for the departed sender before confirmation.
    store.add_enrollment(
        EnrollmentRecord(
            enrollment_id="enr-3",
            organization_id="org-1",
            status=EnrollmentStatus.PAUSED,
            sender_mode=SenderMode.PIN_FIRST,
            sender_email_override="rep-a@acme.example",
            assigned_rep_email="rep-a@acme.example",
            refill_lane_id="lane-a",
            current_step_id="step-1",
        )
    )

    with pytest.raises(DepartedSenderTransitionError) as exc_info:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
        )
    assert exc_info.value.reason_code == "stale_transition_inventory"
    # Zero partial mutation: original enrollments remain untouched and plan stays PREVIEWED.
    assert store.enrollments["enr-1"].assigned_rep_email == "rep-a@acme.example"
    assert store.transition_plans[preview.plan_id].status is TransitionStatus.PREVIEWED


def test_stale_preview_rejected_when_enrollment_step_or_lane_drifts_mid_flight() -> None:
    store, lock = _frozen_fixture()
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.STOP,
        idempotency_key="stale-step",
        actor_id="ops-1",
    )

    # Advance current_step_id without changing enrollment IDs.
    store.enrollments["enr-1"] = replace(
        store.enrollments["enr-1"], current_step_id="step-99"
    )
    with pytest.raises(DepartedSenderTransitionError) as exc_info:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
        )
    assert exc_info.value.reason_code == "stale_transition_inventory"


def test_execute_rejects_capacity_exhaustion_occurring_between_preview_and_execute() -> None:
    store, lock = _frozen_fixture(target_capacity=Decimal("4.00"))
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="cap-race",
        actor_id="ops-1",
        target_sender_email="rep-b@acme.example",
        lane_allocations=_reassign_allocations(units="1.50"),  # requires 3.00
    )

    # Another transition consumes Rep B's capacity down to 2.00 before execute runs.
    store.set_sender_capacity(
        organization_id="org-1",
        sender_email="rep-b@acme.example",
        capacity_units=Decimal("2.00"),
    )
    with pytest.raises(DepartedSenderTransitionError) as exc_info:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
        )
    assert exc_info.value.reason_code == "capacity_exceeded"
    assert store.enrollments["enr-1"].assigned_rep_email == "rep-a@acme.example"
    assert store.sender_capacities[("org-1", "rep-b@acme.example")] == Decimal("2.00")


def test_external_recheck_callbacks_enforce_fingerprints_and_rollback_on_rearm_failure() -> None:
    store, lock = _frozen_fixture(target_capacity=Decimal("5.00"))
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="recheck-1",
        actor_id="ops-1",
        target_sender_email="rep-b@acme.example",
        lane_allocations=_reassign_allocations(units="1.50"),
    )

    # Stale policy fingerprint from external callback blocks execution.
    with pytest.raises(DepartedSenderTransitionError) as stale_policy:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
            policy_recheck=lambda _p: TransitionCheckResult(
                allowed=True, fingerprint="wrong-hash"
            ),
        )
    assert stale_policy.value.reason_code == "stale_policy"

    # Rearm callback returning False rolls back every mutation atomically.
    with pytest.raises(DepartedSenderTransitionError) as rearm_fail:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
            rearm_callback=lambda _targets, _pid: False,
        )
    assert rearm_fail.value.reason_code == "pre_generation_rearm_blocked"
    # Verify complete rollback: capacity, enrollments, approvals, proposals, and plan untouched.
    assert store.sender_capacities[("org-1", "rep-b@acme.example")] == Decimal("5.00")
    assert store.enrollments["enr-1"].assigned_rep_email == "rep-a@acme.example"
    assert store.approvals["appr-1"].status is ApprovalStatus.FROZEN
    assert store.proposals["prop-1"].status is ProposalStatus.APPROVED
    assert store.transition_plans[preview.plan_id].status is TransitionStatus.PREVIEWED


def test_execute_enforces_request_hash_actor_and_missing_plan_boundaries() -> None:
    store, lock = _frozen_fixture()
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.STOP,
        idempotency_key="bounds-1",
        actor_id="ops-1",
    )

    with pytest.raises(DepartedSenderTransitionError) as not_found:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id="missing-plan",
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
        )
    assert not_found.value.status_code == 404
    assert not_found.value.reason_code == "transition_not_found"

    with pytest.raises(DepartedSenderTransitionError) as bad_actor:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="",
        )
    assert bad_actor.value.status_code == 403
    assert bad_actor.value.reason_code == "actor_mismatch"

    with pytest.raises(DepartedSenderTransitionError) as bad_hash:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash="0" * 64,
            actor_id="ops-1",
        )
    assert bad_hash.value.reason_code == "request_hash_mismatch"


def test_transition_handles_domain_aliases_consistently_across_freeze_preview_execute() -> None:
    aliases = DomainAliasMap({"acme.example": "mail.acme.example"})
    store = InMemoryLifecycleStore()
    lock = InMemoryAdvisoryLock()
    store.add_enrollment(
        EnrollmentRecord(
            enrollment_id="enr-1",
            organization_id="org-1",
            status=EnrollmentStatus.ACTIVE,
            sender_mode=SenderMode.PIN_FIRST,
            sender_email_override="rep-a@acme.example",
            assigned_rep_email="rep-a@acme.example",
            refill_lane_id="lane-a",
            current_step_id="step-1",
        )
    )
    store.set_sender_capacity(
        organization_id="org-1",
        sender_email="rep-b@acme.example",
        capacity_units=Decimal("3.00"),
    )
    freeze_departed_sender(
        store,
        lock,
        organization_id="org-1",
        sender_email="rep-a@mail.acme.example",
        alias_map=aliases,
    )
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="alias-1",
        actor_id="ops-1",
        target_sender_email="rep-b@acme.example",
        lane_allocations=[
            {
                "enrollment_id": "enr-1",
                "target_sender_email": "rep-b@mail.acme.example",
                "target_sender_role": "ae",
                "target_lane_id": "lane-b",
                "capacity_units": "1.25",
            }
        ],
        alias_map=aliases,
    )
    result = execute_transition(
        store,
        lock,
        organization_id="org-1",
        plan_id=preview.plan_id,
        expected_request_hash=preview.request_hash,
        actor_id="ops-1",
        alias_map=aliases,
    )
    assert result.status is TransitionStatus.CONFIRMED
    assert store.enrollments["enr-1"].assigned_rep_email == "rep-b@mail.acme.example"
    assert store.sender_capacities[("org-1", "rep-b@acme.example")] == Decimal("1.75")


def test_preview_rejects_stop_targets_missing_lane_partial_coverage_and_bad_hash() -> None:
    store, lock = _frozen_fixture()

    with pytest.raises(DepartedSenderTransitionError) as stop_exc:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.STOP,
            idempotency_key="bad-stop",
            actor_id="ops-1",
            target_sender_email="rep-b@acme.example",
        )
    assert stop_exc.value.reason_code == "invalid_transition_request"

    with pytest.raises(DepartedSenderTransitionError) as partial_exc:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.REASSIGN,
            idempotency_key="partial-alloc",
            actor_id="ops-1",
            target_sender_email="rep-b@acme.example",
            lane_allocations=[_reassign_allocations()[0]],  # missing enr-1
        )
    assert partial_exc.value.reason_code == "stale_transition_inventory"

    with pytest.raises(DepartedSenderTransitionError) as dist_lane_exc:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.DISTRIBUTE,
            idempotency_key="missing-lane",
            actor_id="ops-1",
            lane_allocations=[
                {
                    "enrollment_id": "enr-1",
                    "target_sender_email": "rep-b@acme.example",
                    "target_sender_role": "ae",
                    "target_lane_id": "",
                    "capacity_units": "1.00",
                },
                {
                    "enrollment_id": "enr-2",
                    "target_sender_email": "rep-c@acme.example",
                    "target_sender_role": "ae",
                    "target_lane_id": "lane-c",
                    "capacity_units": "1.00",
                },
            ],
        )
    assert dist_lane_exc.value.reason_code == "invalid_transition_target"

    with pytest.raises(DepartedSenderTransitionError) as hash_exc:
        preview_transition(
            store,
            lock,
            organization_id="org-1",
            departed_sender_email="rep-a@acme.example",
            strategy=TransitionStrategy.STOP,
            idempotency_key="bad-req-hash",
            actor_id="ops-1",
            request_hash="deadbeef",
        )
    assert hash_exc.value.reason_code == "request_hash_mismatch"


def test_execute_rejects_late_approval_role_denial_and_invalid_check_contract() -> None:
    store, lock = _frozen_fixture()
    preview = preview_transition(
        store,
        lock,
        organization_id="org-1",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.STOP,
        idempotency_key="mid-appr",
        actor_id="ops-1",
    )

    with pytest.raises(DepartedSenderTransitionError) as role_exc:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
            role_recheck=lambda _p: TransitionCheckResult(
                allowed=False, reason_code="role_denied"
            ),
        )
    assert role_exc.value.reason_code == "role_denied"

    with pytest.raises(DepartedSenderTransitionError) as bad_contract_exc:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
            role_recheck=lambda _p: True,  # type: ignore[arg-type,return-value]
        )
    assert bad_contract_exc.value.reason_code == "role_contract_invalid"

    # Mutate approvals mid-flight without changing enrollments -> stale inventory hash!
    store.add_approval(
        ApprovalRecord(
            approval_id="appr-late",
            organization_id="org-1",
            proposal_id="prop-1",
            enrollment_id="enr-1",
            sender_email="rep-a@acme.example",
        )
    )
    with pytest.raises(DepartedSenderTransitionError) as stale_appr:
        execute_transition(
            store,
            lock,
            organization_id="org-1",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-1",
        )
    assert stale_appr.value.reason_code == "stale_transition_inventory"

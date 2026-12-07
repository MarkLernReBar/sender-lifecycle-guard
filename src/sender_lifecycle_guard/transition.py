"""Two-phase departed-sender transition preview and hash-revalidated execution.

Phase 1 (:func:`preview_transition`) is operationally read-only: it validates
allocations and target capacities, seals the closed inventory, policy, lane,
and cleanup hashes, and persists an immutable preview plan keyed by
``(organization_id, idempotency_key)``.

Phase 2 (:func:`execute_transition`) acquires the per-sender advisory lock,
recomputes live inventory and enrollment snapshots inside an atomic transaction,
rejects stale previews if anything mutated mid-flight, re-verifies target
capacity and optional recheck callbacks, and commits every local effect once
or rolls all of them back.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from sender_lifecycle_guard.advisory_lock import SENDER_DEPARTED_REASON, AdvisoryLockPort
from sender_lifecycle_guard.freeze import (
    FUTURE_PROPOSAL_STATUSES,
    INVENTORY_SCHEMA_VERSION,
    TRANSITION_ELIGIBLE_ENROLLMENT_STATUSES,
    ApprovalStatus,
    InMemoryLifecycleStore,
    PreGenerationJobRecord,
    PreGenerationJobStatus,
    ScheduledDispatchStatus,
    build_affected_work_inventory,
    canonical_json_value,
    canonical_sha256,
    cleanup_fingerprint,
    freeze_json,
    is_sender_frozen,
)
from sender_lifecycle_guard.routing import (
    DomainAliasMap,
    EnrollmentStatus,
    ProposalStatus,
    canonicalize_sender_email,
    emails_share_identity,
    enrollment_sender_email,
    normalize_email,
)

TRANSITION_SCHEMA_VERSION: str = "sender_transition.v1"
STOP_EXIT_REASON: str = "sender_departure:stop"
SUPERSEDED_PROPOSAL_REASON: str = (
    "Withdrawn because future work moved away from a departed sender."
)

ALLOCATION_FIELDS: frozenset[str] = frozenset(
    {
        "enrollment_id",
        "target_sender_email",
        "target_sender_role",
        "target_lane_id",
        "capacity_units",
    }
)


class TransitionStrategy(StrEnum):
    """Supported transition strategies for frozen departed-sender work."""

    STOP = "stop"
    REASSIGN = "reassign"
    DISTRIBUTE = "distribute"


class TransitionStatus(StrEnum):
    """Lifecycle states of a departed-sender transition plan."""

    PREVIEWED = "previewed"
    CONFIRMED = "confirmed"


class TransitionItemStatus(StrEnum):
    """Lifecycle states of one enrollment transition item."""

    PLANNED = "planned"
    APPLIED = "applied"
    STOPPED = "stopped"


class DepartedSenderTransitionError(RuntimeError):
    """Typed refusal raised for invalid, stale, or over-capacity transitions."""

    def __init__(self, message: str, *, reason_code: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.message = message
        self.reason_code = reason_code
        self.status_code = status_code


@dataclass(frozen=True)
class TransitionCheckResult:
    """Closed contract returned by external revalidation callbacks."""

    allowed: bool
    fingerprint: str = ""
    reason_code: str = ""


@dataclass(frozen=True)
class NormalizedAllocation:
    """Validated, canonical per-enrollment target allocation."""

    enrollment_id: str
    target_sender_email: str
    target_sender_role: str
    target_lane_id: str
    capacity_units: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "enrollment_id": self.enrollment_id,
            "target_sender_email": self.target_sender_email,
            "target_sender_role": self.target_sender_role,
            "target_lane_id": self.target_lane_id,
            "capacity_units": str(self.capacity_units),
        }


@dataclass(frozen=True)
class TransitionItemRecord:
    """Per-enrollment transition item snapshotting source and target state."""

    item_id: str
    enrollment_id: str
    source_sender_email: str
    source_sender_role: str
    source_lane_id: str
    current_step_id: str
    target_sender_email: str
    target_sender_role: str
    target_lane_id: str
    capacity_units: str
    status: TransitionItemStatus = TransitionItemStatus.PLANNED


@dataclass(frozen=True)
class TransitionPlanRecord:
    """Durable transition plan stored between preview and atomic confirmation."""

    plan_id: str
    organization_id: str
    freeze_id: str
    departed_sender_email: str
    strategy: TransitionStrategy
    status: TransitionStatus
    idempotency_key: str
    request_hash: str
    inventory_hash: str
    policy_hash: str
    lane_hash: str
    cleanup_hash: str
    policy_snapshot: Mapping[str, Any]
    provider_cleanup_receipt: Mapping[str, Any]
    items: tuple[TransitionItemRecord, ...]
    created_by_id: str
    confirmed_by_id: str = ""
    confirmed_at: str = ""
    result_payload: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True)
class TransitionPreview:
    """Immutable operationally read-only preview returned by Phase 1."""

    schema_version: str
    plan_id: str
    organization_id: str
    freeze_id: str
    departed_sender_email: str
    strategy: TransitionStrategy
    status: TransitionStatus
    request_hash: str
    inventory_hash: str
    policy_hash: str
    lane_hash: str
    cleanup_hash: str
    policy_snapshot: Mapping[str, Any]
    provider_cleanup_receipt: Mapping[str, Any]
    items: tuple[TransitionItemRecord, ...]
    replayed: bool


@dataclass(frozen=True)
class TransitionResult:
    """Immutable atomic execution receipt returned by Phase 2."""

    schema_version: str
    plan_id: str
    organization_id: str
    strategy: TransitionStrategy
    status: TransitionStatus
    request_hash: str
    enrollment_ids: tuple[str, ...]
    proposal_ids: tuple[str, ...]
    withdrawn_approval_ids: tuple[str, ...]
    cancelled_pre_generation_job_ids: tuple[str, ...]
    cancelled_scheduled_dispatch_ids: tuple[str, ...]
    rearmed_pre_generation_job_ids: tuple[str, ...]
    items: tuple[TransitionItemRecord, ...]
    result_payload: Mapping[str, Any]
    replayed: bool


RecheckCallback = Callable[[TransitionPreview], TransitionCheckResult]


def _normalize_capacity_units(value: Any) -> Decimal:
    try:
        amount = Decimal(str(value if value is not None else "0"))
    except (InvalidOperation, TypeError, ValueError):
        amount = Decimal("-1")
    if amount < 0:
        raise DepartedSenderTransitionError(
            "capacity_units must be zero or greater.",
            reason_code="invalid_transition_request",
            status_code=400,
        )
    return amount.quantize(Decimal("0.01"))


def normalize_allocations(
    values: Sequence[Mapping[str, Any]],
    *,
    alias_map: DomainAliasMap | None = None,
) -> tuple[NormalizedAllocation, ...]:
    """Validate and canonically sort per-enrollment reassignment allocations."""

    normalized: list[NormalizedAllocation] = []
    seen: set[str] = set()
    for raw in values:
        payload = dict(raw)
        if set(payload) != ALLOCATION_FIELDS:
            raise DepartedSenderTransitionError(
                "lane allocation payload is not closed.",
                reason_code="invalid_transition_request",
                status_code=400,
            )
        enrollment_id = str(payload["enrollment_id"] or "").strip()
        if not enrollment_id:
            raise DepartedSenderTransitionError(
                "enrollment_id is required in every allocation.",
                reason_code="invalid_transition_request",
                status_code=400,
            )
        if enrollment_id in seen:
            raise DepartedSenderTransitionError(
                "Each enrollment may appear only once.",
                reason_code="invalid_transition_request",
                status_code=400,
            )
        seen.add(enrollment_id)
        normalized.append(
            NormalizedAllocation(
                enrollment_id=enrollment_id,
                target_sender_email=canonicalize_sender_email(
                    payload["target_sender_email"], alias_map=alias_map
                ),
                target_sender_role=str(payload["target_sender_role"] or "").strip(),
                target_lane_id=str(payload["target_lane_id"] or "").strip(),
                capacity_units=_normalize_capacity_units(payload["capacity_units"]),
            )
        )
    return tuple(sorted(normalized, key=lambda row: row.enrollment_id))


def _demand_by_target(
    allocations: Sequence[NormalizedAllocation],
) -> dict[str, Decimal]:
    demand: dict[str, Decimal] = {}
    for row in allocations:
        if not row.target_sender_email:
            continue
        demand[row.target_sender_email] = (
            demand.get(row.target_sender_email, Decimal("0.00")) + row.capacity_units
        ).quantize(Decimal("0.01"))
    return demand


def _resolve_capacity_limits(
    store: InMemoryLifecycleStore,
    *,
    organization_id: str,
    explicit_limits: Mapping[str, Decimal | str | int | float] | None,
    alias_map: DomainAliasMap | None,
) -> dict[str, Decimal]:
    limits: dict[str, Decimal] = {}
    for (org_id, sender_email), cap in store.sender_capacities.items():
        if org_id == organization_id:
            canonical = canonicalize_sender_email(sender_email, alias_map=alias_map)
            if canonical:
                limits[canonical] = cap
    if explicit_limits is not None:
        for raw_email, raw_cap in explicit_limits.items():
            canonical = canonicalize_sender_email(raw_email, alias_map=alias_map)
            if not canonical:
                raise DepartedSenderTransitionError(
                    "Capacity limit sender email is not valid.",
                    reason_code="invalid_transition_request",
                    status_code=400,
                )
            limits[canonical] = _normalize_capacity_units(raw_cap)
    return limits


def _check_target_capacities(
    *,
    allocations: Sequence[NormalizedAllocation],
    capacity_limits: Mapping[str, Decimal],
) -> dict[str, Decimal]:
    demand = _demand_by_target(allocations)
    for sender, required in sorted(demand.items()):
        if sender not in capacity_limits:
            continue
        available = capacity_limits[sender]
        if required > available:
            raise DepartedSenderTransitionError(
                f"Target sender {sender} requires {required} capacity units "
                f"but only {available} remain.",
                reason_code="capacity_exceeded",
                status_code=409,
            )
    return demand


def _validate_strategy_allocations(
    *,
    store: InMemoryLifecycleStore,
    organization_id: str,
    strategy: TransitionStrategy,
    departed_sender_email: str,
    target_sender_email: str,
    enrollment_ids: tuple[str, ...],
    allocations: tuple[NormalizedAllocation, ...],
    alias_map: DomainAliasMap | None,
) -> dict[str, NormalizedAllocation]:
    expected = set(enrollment_ids)
    supplied = {row.enrollment_id for row in allocations}

    if strategy is TransitionStrategy.STOP:
        if target_sender_email or allocations:
            raise DepartedSenderTransitionError(
                "Stop does not accept replacement targets.",
                reason_code="invalid_transition_request",
                status_code=400,
            )
        return {
            enrollment_id: NormalizedAllocation(
                enrollment_id=enrollment_id,
                target_sender_email="",
                target_sender_role="",
                target_lane_id="",
                capacity_units=Decimal("0.00"),
            )
            for enrollment_id in enrollment_ids
        }

    if supplied != expected:
        raise DepartedSenderTransitionError(
            "Lane allocations must cover every affected enrollment exactly once.",
            reason_code="stale_transition_inventory",
            status_code=409,
        )

    if strategy is TransitionStrategy.REASSIGN and (
        not target_sender_email
        or emails_share_identity(
            target_sender_email, departed_sender_email, alias_map=alias_map
        )
    ):
        raise DepartedSenderTransitionError(
            "Reassign requires one eligible replacement sender.",
            reason_code="invalid_transition_target",
            status_code=400,
        )

    by_enrollment: dict[str, NormalizedAllocation] = {}
    for row in allocations:
        sender = row.target_sender_email
        if not sender or emails_share_identity(
            sender, departed_sender_email, alias_map=alias_map
        ):
            raise DepartedSenderTransitionError(
                "Every future-work target must be an eligible replacement sender.",
                reason_code="invalid_transition_target",
                status_code=400,
            )
        if is_sender_frozen(
            store,
            organization_id=organization_id,
            sender_email=sender,
            alias_map=alias_map,
        ):
            raise DepartedSenderTransitionError(
                f"Replacement sender {sender} is itself frozen.",
                reason_code="target_sender_frozen",
                status_code=409,
            )
        if strategy is TransitionStrategy.REASSIGN and not emails_share_identity(
            sender, target_sender_email, alias_map=alias_map
        ):
            raise DepartedSenderTransitionError(
                "Reassign requires one replacement sender across all allocations.",
                reason_code="invalid_transition_target",
                status_code=400,
            )
        if strategy is TransitionStrategy.DISTRIBUTE and not row.target_lane_id:
            raise DepartedSenderTransitionError(
                "Distribution requires a target lane per enrollment.",
                reason_code="invalid_transition_target",
                status_code=400,
            )
        by_enrollment[row.enrollment_id] = row

    return by_enrollment


def _preview_dto(plan: TransitionPlanRecord, *, replayed: bool) -> TransitionPreview:
    return TransitionPreview(
        schema_version=TRANSITION_SCHEMA_VERSION,
        plan_id=plan.plan_id,
        organization_id=plan.organization_id,
        freeze_id=plan.freeze_id,
        departed_sender_email=plan.departed_sender_email,
        strategy=plan.strategy,
        status=plan.status,
        request_hash=plan.request_hash,
        inventory_hash=plan.inventory_hash,
        policy_hash=plan.policy_hash,
        lane_hash=plan.lane_hash,
        cleanup_hash=plan.cleanup_hash,
        policy_snapshot=plan.policy_snapshot,
        provider_cleanup_receipt=plan.provider_cleanup_receipt,
        items=plan.items,
        replayed=replayed,
    )


def _result_dto(plan: TransitionPlanRecord, *, replayed: bool) -> TransitionResult:
    payload = dict(plan.result_payload or {})
    return TransitionResult(
        schema_version=TRANSITION_SCHEMA_VERSION,
        plan_id=plan.plan_id,
        organization_id=plan.organization_id,
        strategy=plan.strategy,
        status=plan.status,
        request_hash=plan.request_hash,
        enrollment_ids=tuple(str(v) for v in payload.get("enrollment_ids", ())),
        proposal_ids=tuple(str(v) for v in payload.get("proposal_ids", ())),
        withdrawn_approval_ids=tuple(
            str(v) for v in payload.get("withdrawn_approval_ids", ())
        ),
        cancelled_pre_generation_job_ids=tuple(
            str(v) for v in payload.get("cancelled_pre_generation_job_ids", ())
        ),
        cancelled_scheduled_dispatch_ids=tuple(
            str(v) for v in payload.get("cancelled_scheduled_dispatch_ids", ())
        ),
        rearmed_pre_generation_job_ids=tuple(
            str(v) for v in payload.get("rearmed_pre_generation_job_ids", ())
        ),
        items=plan.items,
        result_payload=plan.result_payload,
        replayed=replayed,
    )


def _parse_strategy(value: TransitionStrategy | str) -> TransitionStrategy:
    raw = str(value or "").strip().lower()
    for strategy in TransitionStrategy:
        if raw == strategy.value:
            return strategy
    raise DepartedSenderTransitionError(
        "Transition strategy must be reassign, distribute, or stop.",
        reason_code="invalid_transition_request",
        status_code=400,
    )


def _require_check(
    name: str,
    callback: RecheckCallback | None,
    preview: TransitionPreview,
    *,
    expected_fingerprint: str = "",
) -> TransitionCheckResult | None:
    if callback is None:
        return None
    result = callback(preview)
    if not isinstance(result, TransitionCheckResult):
        raise DepartedSenderTransitionError(
            f"{name} did not return its closed check contract.",
            reason_code=f"{name}_contract_invalid",
            status_code=409,
        )
    if not result.allowed:
        raise DepartedSenderTransitionError(
            f"{name} blocked this transition.",
            reason_code=result.reason_code or f"{name}_blocked",
            status_code=409,
        )
    if expected_fingerprint and result.fingerprint != expected_fingerprint:
        raise DepartedSenderTransitionError(
            f"{name} changed after preview.",
            reason_code=f"stale_{name}",
            status_code=409,
        )
    return result


def preview_transition(
    store: InMemoryLifecycleStore,
    lock_port: AdvisoryLockPort,
    *,
    organization_id: str,
    departed_sender_email: str,
    strategy: TransitionStrategy | str,
    idempotency_key: str,
    actor_id: str,
    policy_snapshot: Mapping[str, Any] | None = None,
    target_sender_email: str = "",
    lane_allocations: Sequence[Mapping[str, Any]] = (),
    provider_cleanup_receipt: Mapping[str, Any] | None = None,
    capacity_limits: Mapping[str, Decimal | str | int | float] | None = None,
    request_hash: str = "",
    bounded: bool = True,
    timeout_ms: int | None = None,
    alias_map: DomainAliasMap | None = None,
) -> TransitionPreview:
    """Create an immutable, operationally read-only transition preview."""

    org = str(organization_id or "").strip()
    sender = canonicalize_sender_email(departed_sender_email, alias_map=alias_map)
    replacement = canonicalize_sender_email(target_sender_email, alias_map=alias_map)
    parsed_strategy = _parse_strategy(strategy)

    if not org or not sender:
        raise DepartedSenderTransitionError(
            "Organization and departed sender are required.",
            reason_code="invalid_transition_request",
            status_code=400,
        )
    key = str(idempotency_key or "").strip()
    if not key or len(key) > 255:
        raise DepartedSenderTransitionError(
            "A valid idempotency key is required.",
            reason_code="invalid_transition_request",
            status_code=400,
        )
    policy = canonical_json_value(dict(policy_snapshot or {}))
    cleanup = canonical_json_value(
        dict(
            provider_cleanup_receipt
            if provider_cleanup_receipt is not None
            else {"mode": "dry_run"}
        )
    )
    if cleanup.get("mode") != "dry_run":
        raise DepartedSenderTransitionError(
            "Provider cleanup must be dry-run during transition preview.",
            reason_code="provider_cleanup_not_dry_run",
            status_code=400,
        )

    allocations = normalize_allocations(lane_allocations, alias_map=alias_map)
    allocation_dicts = [row.to_dict() for row in allocations]
    request_payload = {
        "schema_version": TRANSITION_SCHEMA_VERSION,
        "departed_sender_email": sender,
        "strategy": parsed_strategy.value,
        "policy_snapshot": policy,
        "target_sender_email": replacement,
        "lane_allocations": allocation_dicts,
        "provider_cleanup_receipt": cleanup,
    }
    computed_request_hash = canonical_sha256(request_payload)
    supplied_hash = str(request_hash or "").strip().lower()
    if supplied_hash and supplied_hash != computed_request_hash:
        raise DepartedSenderTransitionError(
            "The transition request hash does not match its payload.",
            reason_code="request_hash_mismatch",
            status_code=400,
        )

    with lock_port.acquire(
        organization_id=org,
        sender_email=sender,
        bounded=bounded,
        timeout_ms=timeout_ms,
    ):
        with store.atomic():
            existing_id = store.plan_ids_by_key.get((org, key))
            if existing_id is not None:
                existing = store.transition_plans[existing_id]
                if existing.request_hash != computed_request_hash:
                    raise DepartedSenderTransitionError(
                        "This idempotency key was already used for a different transition.",
                        reason_code="idempotency_conflict",
                        status_code=409,
                    )
                return _preview_dto(existing, replayed=True)

            freeze = store.freezes.get((org, sender))
            if freeze is None or freeze.reason_code != SENDER_DEPARTED_REASON:
                raise DepartedSenderTransitionError(
                    "The sender must be durably frozen before transition preview.",
                    reason_code="sender_not_frozen",
                    status_code=409,
                )

            inventory = canonical_json_value(dict(freeze.inventory))
            if (
                inventory.get("schema_version") != INVENTORY_SCHEMA_VERSION
                or normalize_email(inventory.get("sender_email")) != sender
            ):
                raise DepartedSenderTransitionError(
                    "The sender freeze inventory is not current.",
                    reason_code="stale_transition_inventory",
                    status_code=409,
                )

            live_inventory = build_affected_work_inventory(
                store,
                organization_id=org,
                sender_email=sender,
                alias_map=alias_map,
            )
            if canonical_sha256(live_inventory) != canonical_sha256(inventory):
                raise DepartedSenderTransitionError(
                    "The sender freeze inventory changed before preview.",
                    reason_code="stale_transition_inventory",
                    status_code=409,
                )

            inventory_ids = tuple(
                sorted(str(value) for value in inventory.get("enrollments", ()))
            )
            if not inventory_ids:
                raise DepartedSenderTransitionError(
                    "No active departed-sender work remains to transition.",
                    reason_code="no_transition_work",
                    status_code=409,
                )

            enrollments = []
            for enrollment_id in inventory_ids:
                row = store.enrollments.get(enrollment_id)
                if (
                    row is None
                    or row.organization_id != org
                    or row.status not in TRANSITION_ELIGIBLE_ENROLLMENT_STATUSES
                    or not emails_share_identity(
                        enrollment_sender_email(row, alias_map=alias_map),
                        sender,
                        alias_map=alias_map,
                    )
                ):
                    raise DepartedSenderTransitionError(
                        "The sender freeze inventory changed before preview.",
                        reason_code="stale_transition_inventory",
                        status_code=409,
                    )
                enrollments.append(row)

            by_enrollment = _validate_strategy_allocations(
                store=store,
                organization_id=org,
                strategy=parsed_strategy,
                departed_sender_email=sender,
                target_sender_email=replacement,
                enrollment_ids=inventory_ids,
                allocations=allocations,
                alias_map=alias_map,
            )

            if parsed_strategy is not TransitionStrategy.STOP:
                resolved_limits = _resolve_capacity_limits(
                    store,
                    organization_id=org,
                    explicit_limits=capacity_limits,
                    alias_map=alias_map,
                )
                _check_target_capacities(
                    allocations=allocations,
                    capacity_limits=resolved_limits,
                )

            items = tuple(
                TransitionItemRecord(
                    item_id=str(uuid.uuid4()),
                    enrollment_id=enrollment.enrollment_id,
                    source_sender_email=sender,
                    source_sender_role=enrollment.assigned_rep_role,
                    source_lane_id=enrollment.refill_lane_id,
                    current_step_id=enrollment.current_step_id,
                    target_sender_email=by_enrollment[
                        enrollment.enrollment_id
                    ].target_sender_email,
                    target_sender_role=by_enrollment[
                        enrollment.enrollment_id
                    ].target_sender_role,
                    target_lane_id=by_enrollment[
                        enrollment.enrollment_id
                    ].target_lane_id,
                    capacity_units=str(
                        by_enrollment[enrollment.enrollment_id].capacity_units
                    ),
                    status=TransitionItemStatus.PLANNED,
                )
                for enrollment in enrollments
            )

            plan = TransitionPlanRecord(
                plan_id=str(uuid.uuid4()),
                organization_id=org,
                freeze_id=freeze.freeze_id,
                departed_sender_email=sender,
                strategy=parsed_strategy,
                status=TransitionStatus.PREVIEWED,
                idempotency_key=key,
                request_hash=computed_request_hash,
                inventory_hash=canonical_sha256(inventory),
                policy_hash=canonical_sha256(policy),
                lane_hash=canonical_sha256(allocation_dicts),
                cleanup_hash=cleanup_fingerprint(cleanup),
                policy_snapshot=freeze_json(policy),
                provider_cleanup_receipt=freeze_json(cleanup),
                items=items,
                created_by_id=str(actor_id or "").strip(),
            )
            store.transition_plans[plan.plan_id] = plan
            store.plan_ids_by_key[(org, key)] = plan.plan_id
            return _preview_dto(plan, replayed=False)


def execute_transition(
    store: InMemoryLifecycleStore,
    lock_port: AdvisoryLockPort,
    *,
    organization_id: str,
    plan_id: str,
    expected_request_hash: str,
    actor_id: str,
    role_recheck: RecheckCallback | None = None,
    inventory_recheck: RecheckCallback | None = None,
    policy_recheck: RecheckCallback | None = None,
    lane_recheck: RecheckCallback | None = None,
    cleanup_recheck: RecheckCallback | None = None,
    capacity_limits: Mapping[str, Decimal | str | int | float] | None = None,
    rearm_callback: Callable[[dict[str, str], str], Mapping[str, Any] | bool] | None = None,
    bounded: bool = True,
    timeout_ms: int | None = None,
    alias_map: DomainAliasMap | None = None,
) -> TransitionResult:
    """Revalidate all hashes and atomically execute a previewed transition.

    If live inventory, enrollment snapshots, target capacities, or external
    recheck fingerprints drifted between preview and execution, raises
    :class:`DepartedSenderTransitionError` and rolls back every change.
    """

    org = str(organization_id or "").strip()
    initial_plan = store.transition_plans.get(plan_id)
    if initial_plan is None or initial_plan.organization_id != org:
        raise DepartedSenderTransitionError(
            "Transition plan was not found.",
            reason_code="transition_not_found",
            status_code=404,
        )

    with lock_port.acquire(
        organization_id=org,
        sender_email=initial_plan.departed_sender_email,
        bounded=bounded,
        timeout_ms=timeout_ms,
    ):
        with store.atomic():
            plan = store.transition_plans.get(plan_id)
            if plan is None or plan.organization_id != org:
                raise DepartedSenderTransitionError(
                    "Transition plan was not found.",
                    reason_code="transition_not_found",
                    status_code=404,
                )

            preview = _preview_dto(plan, replayed=False)
            normalized_actor = str(actor_id or "").strip()
            if not normalized_actor:
                raise DepartedSenderTransitionError(
                    "An authorized actor_id is required.",
                    reason_code="actor_mismatch",
                    status_code=403,
                )

            _require_check("role", role_recheck, preview)

            if str(expected_request_hash or "").strip().lower() != plan.request_hash:
                raise DepartedSenderTransitionError(
                    "The transition preview hash does not match confirmation.",
                    reason_code="request_hash_mismatch",
                    status_code=409,
                )

            if plan.status is TransitionStatus.CONFIRMED:
                return _result_dto(plan, replayed=True)

            freeze = store.freezes.get((org, plan.departed_sender_email))
            if (
                freeze is None
                or freeze.freeze_id != plan.freeze_id
                or freeze.reason_code != SENDER_DEPARTED_REASON
            ):
                raise DepartedSenderTransitionError(
                    "The permanent sender freeze is missing.",
                    reason_code="sender_not_frozen",
                    status_code=409,
                )

            if canonical_sha256(dict(freeze.inventory)) != plan.inventory_hash:
                raise DepartedSenderTransitionError(
                    "The frozen sender inventory changed after preview.",
                    reason_code="stale_transition_inventory",
                    status_code=409,
                )

            live_inventory = build_affected_work_inventory(
                store,
                organization_id=org,
                sender_email=plan.departed_sender_email,
                alias_map=alias_map,
            )
            if canonical_sha256(live_inventory) != plan.inventory_hash:
                raise DepartedSenderTransitionError(
                    "Live sender work inventory mutated between preview and execution.",
                    reason_code="stale_transition_inventory",
                    status_code=409,
                )

            enrollment_ids = tuple(
                sorted(item.enrollment_id for item in plan.items)
            )
            item_by_enrollment = {item.enrollment_id: item for item in plan.items}
            enrollments = []
            for enrollment_id in enrollment_ids:
                row = store.enrollments.get(enrollment_id)
                item = item_by_enrollment[enrollment_id]
                if (
                    row is None
                    or row.organization_id != org
                    or row.status not in TRANSITION_ELIGIBLE_ENROLLMENT_STATUSES
                    or not emails_share_identity(
                        enrollment_sender_email(row, alias_map=alias_map),
                        plan.departed_sender_email,
                        alias_map=alias_map,
                    )
                    or row.current_step_id != item.current_step_id
                    or row.refill_lane_id != item.source_lane_id
                ):
                    raise DepartedSenderTransitionError(
                        "Affected enrollment state mutated after preview.",
                        reason_code="stale_transition_inventory",
                        status_code=409,
                    )
                enrollments.append(row)

            _require_check(
                "inventory",
                inventory_recheck,
                preview,
                expected_fingerprint=plan.inventory_hash,
            )
            _require_check(
                "policy",
                policy_recheck,
                preview,
                expected_fingerprint=plan.policy_hash,
            )
            _require_check(
                "cleanup",
                cleanup_recheck,
                preview,
                expected_fingerprint=plan.cleanup_hash,
            )
            _require_check(
                "lane",
                lane_recheck,
                preview,
                expected_fingerprint=plan.lane_hash,
            )

            demand_by_target: dict[str, Decimal] = {}
            if plan.strategy is not TransitionStrategy.STOP:
                allocations = tuple(
                    NormalizedAllocation(
                        enrollment_id=item.enrollment_id,
                        target_sender_email=item.target_sender_email,
                        target_sender_role=item.target_sender_role,
                        target_lane_id=item.target_lane_id,
                        capacity_units=Decimal(item.capacity_units),
                    )
                    for item in plan.items
                )
                for alloc in allocations:
                    if is_sender_frozen(
                        store,
                        organization_id=org,
                        sender_email=alloc.target_sender_email,
                        alias_map=alias_map,
                    ):
                        raise DepartedSenderTransitionError(
                            f"Replacement sender {alloc.target_sender_email} is frozen.",
                            reason_code="target_sender_frozen",
                            status_code=409,
                        )
                resolved_limits = _resolve_capacity_limits(
                    store,
                    organization_id=org,
                    explicit_limits=capacity_limits,
                    alias_map=alias_map,
                )
                demand_by_target = _check_target_capacities(
                    allocations=allocations,
                    capacity_limits=resolved_limits,
                )
                for target_email, used_units in demand_by_target.items():
                    for (cap_org, cap_email), current_cap in list(
                        store.sender_capacities.items()
                    ):
                        if cap_org == org and emails_share_identity(
                            cap_email, target_email, alias_map=alias_map
                        ):
                            store.sender_capacities[(cap_org, cap_email)] = (
                                current_cap - used_units
                            ).quantize(Decimal("0.01"))
                            break

            enrollment_id_set = set(enrollment_ids)

            proposal_ids = sorted(
                proposal.proposal_id
                for proposal in store.proposals.values()
                if proposal.enrollment_id in enrollment_id_set
                and proposal.status in FUTURE_PROPOSAL_STATUSES
            )
            for proposal_id in proposal_ids:
                store.proposals[proposal_id] = replace(
                    store.proposals[proposal_id],
                    status=ProposalStatus.REJECTED,
                    rejection_reason=SUPERSEDED_PROPOSAL_REASON,
                )

            withdrawn_approval_ids = sorted(
                approval.approval_id
                for approval in store.approvals.values()
                if approval.organization_id == org
                and approval.status in {ApprovalStatus.PENDING, ApprovalStatus.FROZEN}
                and (
                    approval.enrollment_id in enrollment_id_set
                    or emails_share_identity(
                        approval.sender_email,
                        plan.departed_sender_email,
                        alias_map=alias_map,
                    )
                )
            )
            for approval_id in withdrawn_approval_ids:
                store.approvals[approval_id] = replace(
                    store.approvals[approval_id],
                    status=ApprovalStatus.WITHDRAWN,
                )

            cancelled_job_ids = sorted(
                job.job_id
                for job in store.pre_generation_jobs.values()
                if job.organization_id == org
                and job.status
                in {
                    PreGenerationJobStatus.QUEUED,
                    PreGenerationJobStatus.RUNNING,
                    PreGenerationJobStatus.FROZEN,
                }
                and (
                    job.enrollment_id in enrollment_id_set
                    or emails_share_identity(
                        job.sender_email,
                        plan.departed_sender_email,
                        alias_map=alias_map,
                    )
                )
            )
            for job_id in cancelled_job_ids:
                store.pre_generation_jobs[job_id] = replace(
                    store.pre_generation_jobs[job_id],
                    status=PreGenerationJobStatus.CANCELLED,
                )

            cancelled_dispatch_ids = sorted(
                dispatch.dispatch_id
                for dispatch in store.scheduled_dispatches.values()
                if dispatch.organization_id == org
                and dispatch.status
                in {
                    ScheduledDispatchStatus.SCHEDULED,
                    ScheduledDispatchStatus.FROZEN,
                }
                and (
                    dispatch.enrollment_id in enrollment_id_set
                    or emails_share_identity(
                        dispatch.sender_email,
                        plan.departed_sender_email,
                        alias_map=alias_map,
                    )
                )
            )
            for dispatch_id in cancelled_dispatch_ids:
                store.scheduled_dispatches[dispatch_id] = replace(
                    store.scheduled_dispatches[dispatch_id],
                    status=ScheduledDispatchStatus.CANCELLED,
                )

            rearmed_job_ids: list[str] = []
            rearm_receipt: Any = {}
            if plan.strategy is TransitionStrategy.STOP:
                for enrollment in enrollments:
                    store.enrollments[enrollment.enrollment_id] = replace(
                        enrollment,
                        status=EnrollmentStatus.STOPPED,
                        exit_reason=STOP_EXIT_REASON,
                    )
            else:
                target_by_enrollment: dict[str, str] = {}
                for enrollment in enrollments:
                    item = item_by_enrollment[enrollment.enrollment_id]
                    store.enrollments[enrollment.enrollment_id] = replace(
                        enrollment,
                        status=EnrollmentStatus.ACTIVE,
                        sender_name_override="",
                        sender_email_override=item.target_sender_email,
                        assigned_rep_email=item.target_sender_email,
                        assigned_rep_role=item.target_sender_role,
                        refill_lane_id=item.target_lane_id,
                        frozen_reason="",
                    )
                    target_by_enrollment[enrollment.enrollment_id] = (
                        item.target_sender_email
                    )
                    new_job_id = f"rearm-{plan.plan_id[:8]}-{enrollment.enrollment_id}"
                    store.pre_generation_jobs[new_job_id] = PreGenerationJobRecord(
                        job_id=new_job_id,
                        organization_id=org,
                        enrollment_id=enrollment.enrollment_id,
                        sender_email=item.target_sender_email,
                        status=PreGenerationJobStatus.REARMED,
                    )
                    rearmed_job_ids.append(new_job_id)

                if rearm_callback is not None:
                    callback_result = rearm_callback(target_by_enrollment, plan.plan_id)
                    if callback_result is None or callback_result is False:
                        raise DepartedSenderTransitionError(
                            "Replacement pre-generation did not rearm.",
                            reason_code="pre_generation_rearm_blocked",
                            status_code=409,
                        )
                    rearm_receipt = canonical_json_value(callback_result)

            item_status = (
                TransitionItemStatus.STOPPED
                if plan.strategy is TransitionStrategy.STOP
                else TransitionItemStatus.APPLIED
            )
            updated_items = tuple(
                replace(item, status=item_status) for item in plan.items
            )
            confirmed_at = datetime.now(tz=UTC).isoformat()
            result_payload = freeze_json(
                {
                    "schema_version": TRANSITION_SCHEMA_VERSION,
                    "enrollment_ids": list(enrollment_ids),
                    "proposal_ids": proposal_ids,
                    "withdrawn_approval_ids": withdrawn_approval_ids,
                    "cancelled_pre_generation_job_ids": cancelled_job_ids,
                    "cancelled_scheduled_dispatch_ids": cancelled_dispatch_ids,
                    "rearmed_pre_generation_job_ids": sorted(rearmed_job_ids),
                    "capacity_consumed": {
                        sender: str(units)
                        for sender, units in sorted(demand_by_target.items())
                    },
                    "rearm_receipt": rearm_receipt,
                }
            )
            confirmed_plan = replace(
                plan,
                status=TransitionStatus.CONFIRMED,
                confirmed_by_id=normalized_actor,
                confirmed_at=confirmed_at,
                items=updated_items,
                result_payload=result_payload,
            )
            store.transition_plans[plan.plan_id] = confirmed_plan
            return _result_dto(confirmed_plan, replayed=False)
